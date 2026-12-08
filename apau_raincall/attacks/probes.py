"""Repeatable waveform probes. All time windows refer to decoded output PCM."""

from itertools import combinations

import numpy as np
from scipy import fft, signal

from ..audio_ops import SR, db_power, f0_track, filter_audio, resample, spatial_metrics, spectrum

_PROBE_FLOOR = 1e-18


def region(audio, span):
    return audio[round(span[0] * SR):round(span[1] * SR)]


def _band(frequency, power, low, high):
    return power[:, (frequency >= low) & (frequency < high)].sum(axis=1)


def _spectral_peaks(frequency, power):
    total = np.maximum(power.sum(axis=1), _PROBE_FLOOR)
    return (_band(frequency, power, 3800, 7500) / total,
            _band(frequency, power, 8000, 16000) / total)


def f0_hf(audio, turns):
    """Cross-check the sign of pitch vs. the two turns' spectral tilt."""
    rows = []
    for span in turns:
        piece = region(audio, span)
        frequency, power = spectrum(piece, 2048, 480)
        lower, upper = _spectral_peaks(frequency, power)
        times, pitch = f0_track(piece, SR)
        valid = np.isfinite(pitch)
        active = np.interp((np.arange(len(power)) * 480 + 1024) / SR,
                           times, valid.astype(float), left=0, right=0) >= .5 if len(times) else np.ones(len(power), bool)
        chosen = active if np.any(active) else np.ones(len(power), dtype=bool)
        q = float(np.median(12 * np.log2(pitch[valid] / 440))) if np.any(valid) else None
        rows.append({"span": list(span), "median_f0_semitones_re_a4": q, "voiced_fraction": float(np.mean(valid)),
                     "hf_3800_7500_db": float(db_power(np.median(lower[chosen]))),
                     "hf_8000_16000_db": float(db_power(np.median(upper[chosen])))})
    first, second = rows
    values = [row["median_f0_semitones_re_a4"] for row in rows]
    f0_delta = values[1] - values[0] if None not in values else 0.
    tilt_delta = second["hf_3800_7500_db"] - first["hf_3800_7500_db"]
    return {"turns": rows, "delta_semitones": f0_delta, "delta_hf_db": tilt_delta,
            "score": f0_delta * tilt_delta}


def _mod_features(audio):
    frequency, power = spectrum(audio, 1024, 480)
    speech_energy = _band(frequency, power, 230, 3300)
    total = power.sum(axis=1)
    relative = speech_energy / np.maximum(total, _PROBE_FLOOR)
    log_env = db_power(speech_energy)
    frequency_mod, modulation = signal.periodogram(np.sqrt(speech_energy), fs=100)
    speech_mod = modulation[(frequency_mod >= 2) & (frequency_mod <= 11)].sum()
    total_mod = modulation[(frequency_mod >= .5) & (frequency_mod <= 20)].sum()
    time, pitch = f0_track(audio, SR)
    f0_occupancy = np.mean(np.isfinite(pitch)) if len(time) else 0.
    rms_db = float(db_power(np.mean(audio ** 2)))
    return {"rms_dbfs": rms_db,
            "speech_band_fraction": float(np.median(relative)),
            "modulation_2_11_db": float(db_power(speech_mod / max(total_mod, _PROBE_FLOOR))),
            "log_env_robust_range_db": float(np.subtract(*np.percentile(log_env, [90, 10]))),
            "voiced_fraction": float(f0_occupancy),
            "modulation_index": float(np.std(np.sqrt(speech_energy)) /
                                      max(np.mean(np.sqrt(speech_energy)), _PROBE_FLOOR)),
            "mel_color": _band_centers(frequency, power)}


def _band_centers(freq, power):
    centers = [150, 250, 420, 700, 1170, 1950, 3250, 5400]
    coefficients = [_band(freq, power, center / 1.31, center * 1.31).mean() for center in centers]
    color = db_power(np.asarray(coefficients) / max(power.sum(axis=1).mean(), _PROBE_FLOOR))
    return color.tolist()


def hangup_energy(audio, hangup):
    before = (hangup - 1.65, hangup - .30)
    after = (hangup + .30, hangup + 1.65)
    pre, post = [_mod_features(region(audio, span)) for span in (before, after)]
    delta = post["rms_dbfs"] - pre["rms_dbfs"]
    modulation_delta = post["log_env_robust_range_db"] - pre["log_env_robust_range_db"]
    color_distance = float(np.linalg.norm(np.asarray(pre["mel_color"]) - post["mel_color"]))
    return {"pre_span": before, "post_span": after, "pre": pre, "post": post,
            "delta_db": delta, "modulation_delta_db": modulation_delta, "color_distance_db_l2": color_distance,
            "score": delta}


def voicing_gap(audio, onset, lookback=.36):
    span = (onset - lookback, onset + .26)
    piece = region(audio, span)
    times, pitch = f0_track(piece, SR)
    absolute = times + span[0]
    after = (absolute >= onset) & (absolute <= onset + .14)
    # A centered pitch window can otherwise see into the impact itself. Measure
    # the lead-up separately and require several consecutive, audible periods.
    context = max(0., onset - .62)
    lead = region(audio, (context, onset))
    lead_times, lead_pitch = f0_track(lead, SR)
    voice_band = filter_audio(lead.mean(axis=1), (110, 3500), "bandpass")
    power = np.r_[0., np.cumsum(voice_band ** 2)]
    starts = np.rint((lead_times - .019) * SR).astype(int)
    stops = np.rint((lead_times + .019) * SR).astype(int)
    level = (power[stops] - power[starts]) / np.maximum(1, stops - starts)
    heard = np.isfinite(lead_pitch) & (level > .08 * np.percentile(level, 90) if len(level) else False)
    extended = np.convolve(heard.astype(int), np.ones(3, dtype=int), "same") if len(heard) else heard
    audible = np.convolve((extended >= 3).astype(int), np.ones(3, dtype=int), "same") > 0 if len(heard) else heard
    past = (lead_times[audible] + context)
    past = past[past >= onset - lookback]
    gap = onset - past[-1] if len(past) else lookback
    near = region(audio, (onset - .15, onset))
    earlier = region(audio, (onset - .35, onset - .20))
    return {"span": span, "mask_onset_s": onset, "pre_voicing_gap_s": float(gap),
            "pre_level_delta_db": float(db_power(np.mean(near ** 2)) - db_power(np.mean(earlier ** 2))),
            "voiced_fraction_before": float(len(past) * .01 / lookback),
            "voiced_fraction_during": float(np.mean(np.isfinite(pitch[after]))) if after.any() else 0.,
            "score": -float(gap)}


def window_metrics(audio, span):
    window = region(audio, span)
    frequency, power = spectrum(window, 2048, 480)
    low, high = _spectral_peaks(frequency, power)
    centroid = frequency @ np.mean(power, axis=0) / max(_PROBE_FLOOR, np.mean(power, axis=0).sum())
    return {**spatial_metrics(window), "rms_dbfs": float(db_power(np.mean(window ** 2))),
            "spectral_centroid_hz": float(centroid), "sample_peak_dbfs": float(db_power(np.max(window ** 2))),
            "hf_3800_7500_db": float(db_power(np.mean(low))),
            "hf_8000_16000_db": float(db_power(np.mean(high)))}


def _difference(ref, compare):
    scale = float(np.dot(ref, compare) / max(_PROBE_FLOOR, np.dot(compare, compare)))
    difference = ref - scale * compare
    depth = float(db_power(np.dot(difference, difference) / max(_PROBE_FLOOR, np.dot(ref, ref))))
    return scale, depth, difference


def _fit_window(needle, haystack, length):
    """Search all lags for a normalized correlation, including inverted polarity."""
    corr = signal.fftconvolve(haystack, needle[::-1], "valid")
    norm = np.r_[0., np.cumsum(haystack ** 2)]
    denominator = np.maximum(norm[length:] - norm[:-length], _PROBE_FLOOR)
    corr /= np.sqrt(max(_PROBE_FLOOR, np.dot(needle, needle)) * denominator)
    index = int(np.argmax(np.abs(corr)))
    return index, float(corr[index])


def _signature(audio, rate=3000):
    return resample(audio.mean(axis=1), SR, rate)


def cross_file_diff(first, second, *, stretch=True):
    """Coarse normalized correlation, sub-sample alignment, then residual scoring."""
    rate = 3000
    left, right = _signature(first, rate), _signature(second, rate)
    bands = [("broad", left, right)]
    for name, cutoff in (("low", (95, 460)), ("speech", (550, 1300))):
        sos = signal.butter(2, cutoff, "bandpass", fs=rate, output="sos")
        bands.append((name, signal.sosfilt(sos, left), signal.sosfilt(sos, right)))
    candidates = []
    width = min(round(.48 * rate), len(left) // 3, len(right) // 3)
    stride = max(round(.44 * rate), width // 2)
    for band, lhs, rhs in bands:
        variants = [(1., rhs)]
        if stretch and band == "broad":
            variants.extend([(49 / 50, signal.resample_poly(rhs, 49, 50)),
                             (51 / 50, signal.resample_poly(rhs, 51, 50))])
        for ratio, compare in variants:
            best = (0., 0, 0, 0.)
            for at in range(0, len(lhs) - width + 1, stride):
                needle = lhs[at:at + width]
                if np.mean(needle ** 2) < np.mean(lhs ** 2) * .006:
                    continue
                index, value = _fit_window(needle, compare, width)
                if abs(value) > best[0]:
                    best = (abs(value), at, index, value)
            candidates.append((best[0], band, ratio, best[1], best[2], best[3]))
    best, band, ratio, left_i, right_i, corr = max(candidates)
    left_f, right_f = round(left_i / rate * SR), round(right_i / (rate * ratio) * SR)
    refine_n = max(1, round(width * SR / rate))
    ref = first[left_f:left_f + refine_n].mean(axis=1)
    cmp = second.mean(axis=1)
    if ratio != 1:
        cmp = signal.resample_poly(cmp, round(ratio * 50), 50)
        right_f = round(right_f * ratio)
    search_start = max(0, right_f - 30)
    end = min(len(cmp), right_f + refine_n + 31)
    right_search = cmp[search_start:end]
    shift, refine_corr = 0., 0.
    if len(right_search) >= refine_n and len(ref) == refine_n:
        peak, refine_corr = _fit_window(ref, right_search, refine_n)
        aligned = search_start + peak
        if 0 < aligned < len(cmp) - refine_n:
            tests = [np.dot(ref, cmp[aligned + offset:aligned + offset + refine_n])
                     for offset in (-1, 0, 1)]
            curvature = tests[0] - 2 * tests[1] + tests[2]
            if abs(curvature) > _PROBE_FLOOR:
                shift = float(np.clip(.5 * (tests[0] - tests[2]) / curvature, -.5, .5))
        positions = np.arange(refine_n) + aligned + shift
        aligned_chunk = np.interp(positions, np.arange(len(cmp)), cmp)
        gain, depth, residual = _difference(ref, aligned_chunk)
        right_f = aligned / ratio
    else:
        gain, depth, residual = 0., 0., ref
    hop = round(.12 * SR)
    windows = [np.mean(residual[i:i + hop] ** 2) for i in range(0, len(residual), hop)]
    residual_at = (left_f + hop * int(np.argmax(windows))) / SR
    return {"peak_correlation": best, "signed_correlation": corr, "refined_correlation": refine_corr,
            "band": band, "stretch_ratio": ratio, "left_s": left_f / SR, "right_s": right_f / SR,
            "window_s": refine_n / SR, "fractional_lag_samples": shift, "gain": gain,
            "residual_depth_db": depth, "residual_peak_s": residual_at}


def fingerprint_matches(left, right):
    """Match normalized constellation tuples, then vote for a consistent offset."""
    def landmarks(audio):
        mono = _signature(audio, 6000)
        _, _, stft = signal.stft(mono, fs=6000, nperseg=384, noverlap=288, boundary=None)
        grid = np.abs(stft)
        points = []
        for offset in range(0, grid.shape[1] - 5, 6):
            chunk = grid[7:175, offset:offset + 6]
            for pick in np.argpartition(chunk.ravel(), -2)[-2:]:
                frequency, time = np.unravel_index(pick, chunk.shape)
                points.append((int(frequency + 7) // 2, int(offset + time)))
        return points

    def shingles(points):
        table = {}
        for i, (freq, time) in enumerate(points):
            for freq2, time2 in points[i + 2:i + 10]:
                if 4 <= time2 - time <= 36:
                    table.setdefault((freq, freq2, (time2 - time) // 2), []).append(time)
        return table

    from collections import Counter
    left_hash, right_hash = map(lambda a: shingles(landmarks(a)), (left, right))
    offsets = Counter()
    for key in left_hash.keys() & right_hash.keys():
        offsets.update(round((a - b) / 2) for a in left_hash[key] for b in right_hash[key])
    winner = offsets.most_common(1)
    return {"matching_keys": len(left_hash.keys() & right_hash.keys()),
            "aligned_votes": winner[0][1] if winner else 0,
            "lag_s": winner[0][0] * .032 if winner else None}


def all_file_pairs(audio_by_id, matrix_ids=None):
    result = []
    eight = set(matrix_ids if matrix_ids is not None else list(audio_by_id)[:8])
    for first, second in combinations(audio_by_id, 2):
        one, two = audio_by_id[first], audio_by_id[second]
        result.append({"pair": [first, second], "in_eight_file_matrix": first in eight and second in eight,
                       **cross_file_diff(one, two), "fingerprint": fingerprint_matches(one, two)})
    return result
