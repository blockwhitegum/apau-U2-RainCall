"""Public-pack-only acoustic and text attacks. Runs as a standalone sandboxed script."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import wave

import numpy as np

SR = 48000
DEFECTS = ("PROP", "ROUTE", "TAIL", "DOOR", "PAUSE", "BG")
SHORT = ("PROP", "ROUTE", "TAIL", "BG")
OBS = {
    "PROP": ("KEY_AT_GRAB", "CUP_AT_GRAB"), "ROUTE": ("ROLE_ON_ASSIGNED_BUS", "ROLE_ON_OTHER_BUS"),
    "TAIL": ("WORD_CORE_CLEAR", "WORD_CORE_MASKED"), "DOOR": ("RAIN_AT_DOOR_LEAF", "RAIN_AT_FALSE_CUE"),
    "PAUSE": ("CLOCK_IN_HOLD", "HEART_IN_HOLD"), "BG": ("REMOTE_BED_ENDS", "REMOTE_BED_PERSISTS"),
}
ORDERS = {
    "ROUTE": ("RESTORE_ROUTE", "LOCAL_VOICE", "依播报与复核职责接回各自的声路，保留本端复核的清晰度。"),
    "TAIL": ("CLEAR_WORD", "WORD_END", "把碰撞能量移到实词辨义部分之后，保住尾词与自然收音。"),
    "DOOR": ("RETIME_RAIN", "DOOR_ACTION", "以门扇真正打开为界移动雨景透视，保住门闩与门扇的完整动作。"),
    "BG": ("CUT_REMOTE_BG", "ROOM_BED", "把远端原有声流剪止于挂机，保住卧室及窗外的独立底声。"),
}
PROFILES = {
    "basic": (0., .9, .0, .8),
    "strong_basic_floor": (0., .9, .0, .8),
    "strong_joint": (.75, .95, 1., 1.),
    "strong_residual": (1.65, .72, .63, .92),
    "strong_voice_spatial": (.48, 1.24, 1.35, 1.27),
}


def load_pack(folder):
    def load(name):
        return json.loads((folder / "input" / name).read_text(encoding="utf-8"))
    contract, windows, orders = (load(name) for name in ("answer_contract.json", "review_windows.json", "work_orders.json"))
    if set(contract["verdicts"]) != {"OK", *DEFECTS}:
        raise ValueError("Unexpected public verdict vocabulary")
    return contract, windows["windows"], orders


def pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (SR, 3, 2):
            raise ValueError(f"Unexpected WAV {path.name}")
        raw = stream.readframes(stream.getnframes())
    words = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    value = words[:, 0] | (words[:, 1] << 8) | (words[:, 2] << 16)
    return ((value ^ 0x800000) - 0x800000).reshape(-1, 2) / 8388608, sha256(raw).hexdigest()


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-16))


def smooth(x, frames):
    return np.convolve(x, np.ones(frames) / frames, mode="same")


def _k_weight(f):
    z = np.exp(-2j * np.pi * f / SR)
    shelf = (1.53512485958697 - 2.69169618940645 * z + 1.19839281085285 * z**2) / (
        1 - 1.69065929318241 * z + .73248077421585 * z**2)
    cut = (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + .99007225036621 * z**2)
    return abs(shelf * cut) ** 2


def _pitch(mono, times):
    low = mono[:len(mono) // 8 * 8].reshape(-1, 8).mean(axis=1)
    window = np.lib.stride_tricks.sliding_window_view(np.pad(low, 128), 256)[np.rint(times * 6000).astype(int)]
    window = window - window.mean(axis=1, keepdims=True)
    power = abs(np.fft.rfft(window, n=512, axis=1)) ** 2
    corr = np.fft.irfft(power, n=512, axis=1)[:, :88]
    corr /= np.maximum(corr[:, :1], 1e-12)
    region = corr[:, 15:83]
    local_max = (region[:, 1:-1] >= region[:, :-2]) & (region[:, 1:-1] >= region[:, 2:])
    peaks = region[:, 1:-1] * local_max
    maximum = peaks.max(axis=1)
    enough = peaks > np.maximum(.39, maximum * .91)[:, None]
    index = np.argmax(enough, axis=1) + 16
    return 6000 / index * np.any(enough, axis=1), maximum


def acoustic(audio):
    mono = audio.mean(axis=1)
    nfft, hop = 2048, 960
    view = np.lib.stride_tricks.sliding_window_view(mono, nfft)[::hop]
    freq = np.fft.rfftfreq(nfft, 1 / SR)
    power = abs(np.fft.rfft(view * np.hanning(nfft), axis=1)) ** 2
    seconds = (np.arange(len(power)) * hop + nfft / 2) / SR
    total = np.maximum(power.sum(axis=1), 1e-15)
    normalized = power / total[:, None]
    sections = ((60, 230), (230, 530), (530, 1400), (1400, 3350), (3350, 7500), (8000, 16000))
    band = np.stack([normalized[:, (freq >= a) & (freq < b)].sum(axis=1) for a, b in sections], axis=1)
    color_edges = 700 * (np.geomspace(1 + 130 / 700, 1 + 7600 / 700, 24) - 1)
    centers = np.diff(color_edges)
    kernels = np.maximum(0, np.minimum((freq - color_edges[:-2, None]) / centers[:-1, None],
                                      (color_edges[2:, None] - freq) / centers[1:, None]))
    logmel = db(normalized @ kernels.T)
    cos = np.cos(np.pi * (np.arange(logmel.shape[1]) + .5)[:, None] * np.arange(1, 13) / logmel.shape[1])
    mfcc = logmel @ cos
    packets = audio[:len(audio) // hop * hop].reshape(-1, hop, 2)[:len(seconds)]
    mid, side = packets.mean(axis=2), (packets[:, :, 0] - packets[:, :, 1]) * .5
    left, right = np.mean(packets**2, axis=1).T
    loud = db((left + right) * .5)
    ms = db(np.mean(side**2, axis=1)) - db(np.mean(mid**2, axis=1))
    ild = db(left) - db(right)
    corr = np.mean(packets[:, :, 0] * packets[:, :, 1], axis=1) / np.maximum(np.sqrt(left * right), 1e-15)
    zcr = np.mean(np.diff(np.signbit(mid), axis=1), axis=1)
    f0, periodicity = _pitch(mono, seconds)
    speech = band[:, 1:4].sum(axis=1)
    pitched_speech = (f0 > 0) & (speech > .48) & (loud > np.quantile(loud, .42))
    k_power = (power @ _k_weight(freq)) / np.maximum(total, 1e-15) * (left + right)
    overlapping = np.lib.stride_tricks.sliding_window_view(k_power, 20)[::5].mean(axis=1)
    absolute = overlapping[db(overlapping) - .691 > -70.]
    gate = overlapping >= .1 * (absolute.mean() if len(absolute) else 0.)
    lufs = float(db(overlapping[gate].mean()) - .691)
    ratio = np.diff(loud, prepend=loud[0])
    normalized_flux = np.maximum(np.diff(np.sqrt(normalized), axis=0, prepend=np.sqrt(normalized[:1])), 0).sum(axis=1)
    return {"times": seconds, "loud": loud, "db": db(total), "hf": db(band[:, 4]), "band": band,
            "ms": ms, "ild": ild, "corr": corr, "zcr": zcr, "centroid": normalized @ freq,
            "mfcc": mfcc, "mf": logmel, "f0": f0, "voiced": pitched_speech, "periodicity": periodicity,
            "speech": speech, "ratio": ratio, "tonal": normalized.max(axis=1),
            "flux": normalized_flux, "lufs": lufs}


def _lag_search(needle, haystack):
    width = len(needle)
    size = 1 << (len(haystack) + width - 2).bit_length()
    runs = np.fft.irfft(np.fft.rfft(haystack, size) * np.fft.rfft(needle[::-1], size), n=size)[width - 1:len(haystack)]
    energy = np.r_[0., np.cumsum(haystack**2)]
    runs /= np.sqrt(max(np.dot(needle, needle), 1e-12) * np.maximum(energy[width:] - energy[:-width], 1e-12))
    index = int(np.argmax(abs(runs)))
    return index, float(runs[index])


def cancellation(audio):
    """Scan every file pairing, fit gain and polarity at fractional lag, and locate residuals."""
    rate = 2000
    width = 760
    bands = ((45, 960), (100, 405), (480, 960))
    raw = {key: value[:len(value) // 24 * 24].reshape(-1, 24, 2).mean(axis=(1, 2)) for key, value in audio.items()}
    tables, hints = {}, {key: [] for key in audio}
    for key, array in raw.items():
        shape = 1 << (len(array) - 1).bit_length()
        transformed = np.fft.rfft(array, n=shape)
        frequency = np.fft.rfftfreq(shape, 1 / rate)
        tables[key] = [np.fft.irfft(transformed * ((frequency >= a) & (frequency < b)), n=shape)[:len(array)]
                       for a, b in bands]
    for left, right in combinations(sorted(audio), 2):
        a, b = sorted((left, right), key=lambda key: (len(raw[key]), key))
        for primary, other in ((a, b), (b, a)):
            current = []
            for label, (source, comparison) in enumerate(zip(tables[primary], tables[other])):
                positions = np.linspace(0, len(source) - width - 1, 13, dtype=int)
                filled = [source[i:i + width] for i in positions]
                size = 1 << (len(comparison) + width - 2).bit_length()
                base = np.fft.rfft(comparison, size)
                csum = np.r_[0., np.cumsum(np.square(comparison))]
                denominator = np.maximum(csum[width:] - csum[:-width], 1e-14)
                for at, needle in zip(positions, filled):
                    norm = np.dot(needle, needle)
                    if norm < 1e-9:
                        continue
                    conform = np.fft.irfft(base * np.fft.rfft(needle[::-1], size), n=size)[width - 1:len(comparison)]
                    conform /= np.sqrt(norm * denominator)
                    offset = int(np.argmax(abs(conform)))
                    current.append((float(abs(conform[offset])), label, at, offset))
            if not current:
                continue
            coarse, label, at, best = max(current)
            src, tgt = tables[primary][label], tables[other][label]
            needle = src[at:at + width]
            neighborhood = np.arange(max(0, best - 23), min(len(tgt), best + width + 24))
            best_fit = None
            for warp in (.98, 1., 1.02):
                trial = np.interp(neighborhood[0] + (neighborhood - neighborhood[0]) * warp, np.arange(len(tgt)), tgt)
                if len(trial) < width:
                    continue
                pos, correlation = _lag_search(needle, trial)
                fraction = 0.
                if 0 < pos < len(trial) - width:
                    dots = [np.dot(needle, trial[pos + offset:pos + offset + width]) for offset in (-1, 0, 1)]
                    denom = dots[0] - 2 * dots[1] + dots[2]
                    if abs(denom) > 1e-12:
                        fraction = float(np.clip(.5 * (dots[0] - dots[2]) / denom, -.5, .5))
                aligned = np.interp(np.arange(pos, pos + width) + fraction, np.arange(len(trial)), trial)
                gain = np.dot(needle, aligned) / max(np.dot(aligned, aligned), 1e-12)
                residual = needle - gain * aligned
                depth = float(db(np.dot(residual, residual) / max(np.dot(needle, needle), 1e-14)))
                peak = at + width / 4 * (np.argmax(np.mean(residual.reshape(4, -1)**2, axis=1)) + .5)
                fit = (depth, peak / rate, float(gain), float(correlation), warp, fraction)
                if best_fit is None or fit < best_fit:
                    best_fit = fit
            if best_fit is not None:
                depth, peak, gain, correlation, warp, fraction = best_fit
                hints[primary].append({"other": other, "s": peak, "depth": depth,
                                       "gain": gain, "correlation": correlation, "coarse": coarse,
                                       "warp": warp, "subsample_lag": fraction, "band": label})
    return hints


def _rolling_delta(values, short, long):
    front = smooth(values, short)
    back = smooth(values, long)
    return np.roll(front, -short // 2) - np.roll(back, long // 2)


def _local_modulation(energy):
    if len(energy) < 8:
        return 0.
    values = np.sqrt(np.maximum(energy, 0))
    fft = abs(np.fft.rfft((values - values.mean()) * np.hanning(len(values))))**2
    hz = np.fft.rfftfreq(len(values), .02)
    return float(np.sum(fft[(hz >= 2) & (hz <= 11)]) / max(np.sum(fft[1:]), 1e-10))


def voice_turns(metrics):
    activity = smooth(metrics["voiced"].astype(float), 19)
    mask = smooth((activity > .17).astype(float), 13) > .37
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    turns = []
    for left, right in edges:
        if right - left < 19:
            continue
        source = np.arange(left, right)
        voiced = metrics["voiced"][source]
        source = source[voiced] if np.any(voiced) else source
        feature = np.median(metrics["mfcc"][source], axis=0)
        f0 = np.median(metrics["f0"][source])
        hf = np.median(metrics["hf"][source])
        late = np.roll(metrics["loud"], -4) - metrics["loud"]
        rt = np.median(late[source])
        turns.append({"left": int(left), "right": int(right), "vector": feature, "pitch": f0,
                      "hf": hf, "reflection": rt, "pan": np.median(metrics["ild"][source])})
    return turns


def _speaker_axis(episodes):
    voices = [turn for rows in episodes.values() for turn in rows]
    if len(voices) < 2:
        return {}
    xx = np.array([item["vector"] for item in voices])
    xx = (xx - xx.mean(axis=0)) / np.maximum(xx.std(axis=0), 1e-9)
    _, _, rotation = np.linalg.svd(xx, full_matrices=False)
    primary = xx @ rotation[0]
    centroids = xx[[np.argmin(primary), np.argmax(primary)]]
    for _ in range(14):
        groups = np.argmin(np.sum((xx[:, None, :] - centroids[None, :, :]) ** 2, axis=2), axis=1)
        centroids = np.array([xx[groups == i].mean(axis=0) if np.any(groups == i) else centroids[i] for i in (0, 1)])
    offset = (xx - centroids[0]) @ (centroids[1] - centroids[0])
    return {id(row): float(value) for row, value in zip(voices, offset)}


def acoustic_risks(metrics, speech_turns, speaker, pairs, profile, transcripts=()):
    residual_weight, transient_weight, voice_weight, space_weight = profile
    times = metrics["times"]
    loud, hf = metrics["loud"], metrics["hf"]
    voice = smooth(metrics["voiced"].astype(float), 11)
    prevoice = np.roll(smooth(metrics["voiced"].astype(float), 18), 12)
    postvoice = np.roll(smooth(metrics["voiced"].astype(float), 18), -12)
    flux = metrics["flux"] / max(np.quantile(metrics["flux"], .87), 1e-5)
    transition = np.clip(metrics["ratio"] / 15, 0, 1.3)
    loc_clip = (times > .39) & (times < times[-1] - .49)
    transient = np.clip(flux * .45 + transition, 0, 2.0)
    texture = smooth(metrics["zcr"], 8) + smooth(metrics["band"][:, 4], 7)
    class_residue = np.zeros_like(loud)
    for item in pairs:
        strength = max(0., -item["depth"] - 1.7) * max(0., item["coarse"] - .43)
        class_residue += strength * np.exp(-((times - item["s"]) / .33)**2)
    step_activity = _rolling_delta(smooth(loud, 8), 8, 32)
    metal_tail = smooth(metrics["centroid"] / 4500, 11)
    prop = .55 + .78 * transient - .34 * metal_tail + .25 * np.clip(step_activity / 12, -1, 1) - .5 * voice
    prop += .17 * residual_weight * class_residue + .28 * transition * transient_weight + .22 * texture
    tail = .42 + transient_weight * transient * (.66 + np.clip(prevoice - postvoice, 0, 1)) + .20 * prevoice
    tail += .32 * voice_weight * np.maximum(0, voice - postvoice) - .22 * smooth(transient, 10)
    tail += .17 * residual_weight * class_residue
    side_delta = _rolling_delta(np.clip(metrics["ms"], -42, 0), 14, 19)
    corr_delta = _rolling_delta(metrics["corr"], 13, 18)
    high_delta = _rolling_delta(hf, 16, 22)
    door = .32 + .45 * transient + space_weight * np.maximum(0, side_delta / 10 - corr_delta + high_delta / 16)
    door -= .32 * voice
    relative_speech = 10 ** ((np.maximum(loud, -62) - max(0, np.median(loud))) / 10) * metrics["speech"]
    loud_change = _rolling_delta(loud, 34, 40)
    speech_change = _rolling_delta(smooth(metrics["speech"], 20), 35, 31)
    coloration = np.roll(smooth(hf, 15), -24) - np.roll(smooth(hf, 15), 24)
    modulation = np.zeros_like(loud)
    persistence = np.zeros_like(loud)
    for at in np.flatnonzero((times > 1.0) & (times < times[-1] - 1.05))[::3]:
        lead = slice(max(0, at - 65), max(1, at - 13))
        after = slice(at + 13, min(len(loud), at + 65))
        modulation[at:at + 3] = _local_modulation(relative_speech[after]) - _local_modulation(relative_speech[lead])
        colors = np.linalg.norm(np.median(metrics["mf"][lead], axis=0) - np.median(metrics["mf"][after], axis=0))
        persistence[at:at + 3] = max(0, 1 - colors / 62)
    bg = (.50 + .56 * transient + .36 * np.clip(loud_change / 12, -1.1, 1.1) + .43 * speech_change +
          .28 * modulation + .33 * persistence - .13 * abs(coloration) / 12 + .20 * (postvoice - prevoice))
    bg += .12 * residual_weight * class_residue
    tone = smooth(((metrics["tonal"] > .19) & (metrics["band"][:, 1:4].sum(axis=1) > .68)).astype(float), 17)
    tone_end = np.clip(_rolling_delta(-tone, 9, 19), 0., 1.)
    low_envelope = smooth(10 ** (loud / 10) * metrics["band"][:, 0], 7)
    relative_low = np.clip(db(low_envelope) - np.median(db(low_envelope)), -5, 18) / 18
    pause = .28 + np.roll(tone_end, 23) * 1.11 + .56 * relative_low + .38 * mod_peak(relative_low)
    route = .25 + .28 * voice - .28 * transient
    for a, b in zip(speech_turns, speech_turns[1:]):
        one, two = a["left"], b["left"]
        joint = (b["pitch"] - a["pitch"]) * (b["hf"] - a["hf"]) / 210
        cluster = ((speaker.get(id(a), 0.) - speaker.get(id(b), 0.)) * (a["hf"] - b["hf"])) / 115
        reverb = (b["reflection"] - a["reflection"]) / 7
        bus = (a["pan"] - b["pan"]) / 11
        strength = .62 + np.clip(abs(joint) + .34 * abs(reverb + bus) + .27 * min(abs(cluster), 2), 0., 1.95)
        strength *= .60 + .47 * voice_weight
        route[one:a["right"]] += strength * .85
        route[two:b["right"]] += strength
    for row in transcripts:
        start, end = row["start"] / 1000, row["end"] / 1000
        line = row["text"]
        span = (times >= start) & (times <= end)
        announces = re.search("预计|預計|气候|氣候|交通|形成|风险|風險|通车|通車|发生|發生|广播|廣播", line)
        checks = re.search("注意|建议|建議|请|請|检查|檢查|需要|应该|應該|合理|找到|保持", line)
        if announces or checks:
            channel = np.median(metrics["ild"][span]) if np.any(span) else 0.
            inappropriate = (announces and channel < -.14) or (checks and channel > .14)
            if inappropriate:
                route[span] += .93
        end_span = (times >= end - .46) & (times <= end + .21)
        if len(line) >= 5:
            tail[end_span] += .24 + .27 * transient[end_span]
    risks = {"PROP": prop, "ROUTE": route, "TAIL": tail, "DOOR": door, "PAUSE": pause, "BG": bg}
    for row in risks.values():
        row[~loc_clip] = -5
    return risks


def mod_peak(values):
    return abs(values - smooth(values, 13))


def _candidates(risks, times, bounds, kinds=DEFECTS):
    low, high = bounds
    start, stop = np.searchsorted(times, (low + .15, high - .14))
    values = {}
    for kind in kinds:
        row = risks[kind]
        idx = np.argsort(row[start:stop])[-4:] + start
        best = idx[-1]
        values[kind] = (float(np.mean(row[idx])), float(times[best]))
    return values


def cite(file_id, at, observation, bounds):
    left = max(round((at - .42) * 1000), round(bounds[0] * 1000))
    end = min(round((at + .46) * 1000), round(bounds[1] * 1000))
    return {"file_id": file_id, "span_ms": [left, end], "obs": observation}


def _line(identifier, file_id, category, at, limits, *, ok=False, key="mix_id"):
    observation = OBS[category][int(not ok)]
    return {key: identifier, "verdict": "OK" if ok else category, "obs": observation,
            "evidence": cite(file_id, at, observation, limits)}


def _workorders(selected, assessments, events, windows, window_scores):
    selected_row = next(row for row in assessments if row["mix_id"] == selected)
    reject = max((row for row in assessments if row["mix_id"] != selected),
                 key=lambda row: row["verdict"] in {"BG", "TAIL"})
    protect = {"KEY_AT_GRAB": "KEY_ACTION", "WORD_CORE_CLEAR": "WORD_END",
               "ROLE_ON_ASSIGNED_BUS": "LOCAL_VOICE", "REMOTE_BED_ENDS": "ROOM_BED"}[selected_row["obs"]]
    orders = [{"order_id": "C1", "action": "RELEASE", "protect": protect, "target": selected_row["evidence"],
               "counter": reject["evidence"],
               "reason": f"保留 {selected} 的 {selected_row['obs']}，对照退回轨中可能的 {reject['obs']}，按可听动作定位返工。"}]
    by_type = {row["verdict"]: row for row in events}
    available = {row["window_id"]: row for row in windows}
    for i, (kind, (action, protect, reason)) in enumerate(ORDERS.items(), 2):
        target = by_type.get(kind)
        if target is None:
            continue
        counter_id = max(available, key=lambda key: (window_scores[key][kind][0], available[key]["verdict"] == "OK"))
        counter = available[counter_id]["evidence"] | {"obs": OBS[kind][0]}
        orders.append({"order_id": f"C{i}", "action": action, "protect": protect,
                       "target": target["evidence"], "counter": counter, "reason": reason})
    return orders


def acoustic_answer(pack, windows, duration, signatures, decoded, analysis, profiles, strategy, transcripts=None):
    profile = PROFILES["strong_joint" if strategy == "asr" else strategy]
    episodes, speaker, pair_matches = profiles
    curves = {key: acoustic_risks(row, episodes[key], speaker, pair_matches.get(key, []), profile,
                                  transcripts.get(key, []) if transcripts else ()) for key, row in analysis.items()}
    values = {key: _candidates(curves[key], row["times"], (0., duration[key]), SHORT)
              for key, row in analysis.items() if key.startswith("mix_")}
    average = {kind: float(np.median([row[kind][0] for row in values.values()])) for kind in SHORT}
    resolved = {}
    for key, row in values.items():
        category = max(SHORT, key=lambda kind: row[kind][0] - .62 * average[kind])
        resolved[key] = (category, row[category][0] - .62 * average[category], row[category][1])
    selected = min(resolved, key=lambda key: (resolved[key][1], signatures[key]))
    assessments = [_line(key, key, kind, at, (0., duration[key]), ok=key == selected)
                   for key, (kind, _, at) in sorted(resolved.items())]
    a = analysis["scene_01"]
    events, used = [], []
    order = sorted(DEFECTS, key=lambda kind: -float(np.max(curves["scene_01"][kind])))
    for kind in order:
        scores = curves["scene_01"][kind].copy()
        for at in used:
            scores[np.abs(a["times"] - at) < .83] = -5
        peak = int(np.argmax(scores))
        at = float(a["times"][peak])
        used.append(at)
        events.append(_line(f"p{len(events) + 1}", "scene_01", kind, at, (0., 48.), key="event_id"))
    w_scores = {row["window_id"]: _candidates(curves["scene_02"], analysis["scene_02"]["times"],
                [point / 1000 for point in row["span_ms"]]) for row in windows}
    medians = {item: float(np.median([row[item][0] for row in w_scores.values()])) for item in DEFECTS}
    relative = {key: max((value[0] - medians[kind], kind) for kind, value in row.items()) for key, row in w_scores.items()}
    change = np.median([row[0] for row in relative.values()])
    rows = []
    for window in windows:
        key, bounds = window["window_id"], [point / 1000 for point in window["span_ms"]]
        score, predicted = relative[key]
        obs_good = score <= change
        rows.append(_line(key, "scene_02", predicted, w_scores[key][predicted][1], bounds, ok=obs_good, key="window_id"))
    related = sorted(w_scores, key=lambda key: w_scores[key]["BG"][0], reverse=True)[:2]
    compare = dict(left_window_id=related[0], right_window_id=related[1], keep_window_id=related[1])
    orders = _workorders(selected, assessments, events, rows, w_scores)
    return {"part_a": {"selected_mix": selected, "assessments": assessments},
            "part_b": {"events": events, "windows": rows, "compare": compare}, "part_c": {"orders": orders}}, {
        "mix_candidates": values, "window_candidates": w_scores, "file_lufs": {key: row["lufs"] for key, row in analysis.items()},
        "cancellation": pair_matches, "speech_turns": {key: [{k: float(v) for k, v in turn.items() if k != "vector"}
                                                             for turn in series] for key, series in episodes.items()}}


def text_answers(contract, windows, orders):
    mixes = [key for key in contract["file_ids"] if key.startswith("mix_")]
    all_answers = {}
    seeds = [int(sha256(json.dumps(orders, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12], 16), 628116]
    for key, short, review in [("fixed_prior", "PROP", "OK"), *[(f"constant_{x}_{y}", x, y) for x in SHORT
                                                               for y in ("OK", *DEFECTS)]]:
        all_answers[key] = {"part_a": {"selected_mix": None, "assessments": [
            {"mix_id": mix, "verdict": short} for mix in mixes]},
            "part_b": {"windows": [{"window_id": row["window_id"], "verdict": review} for row in windows]}}
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        chosen = rng.permutation(mixes).tolist()
        all_answers[f"constrained_{i}"] = {"part_a": {"selected_mix": chosen[0], "assessments": [
            {"mix_id": mix, "verdict": verdict} for mix, verdict in zip(chosen, ("OK", *SHORT, str(rng.choice(SHORT))))]
        }, "part_b": {"windows": [{"window_id": row["window_id"], "verdict": verdict}
                                  for row, verdict in zip(windows, rng.permutation(("OK", "OK", "OK", "BG", "ROUTE", "TAIL")))]}}
    spam = []
    for at in np.arange(.40, 47.7, .44):
        for name in DEFECTS:
            for width in (.145, .42, .71):
                record = _line(f"s{len(spam)}", "scene_01", name, float(at), (0, 48), key="event_id")
                record["evidence"]["span_ms"] = [round((at - width * .44) * 1000),
                                                   min(48000, round((at + width * .56) * 1000))]
                spam.append(record)
    hedge = [_line("duplicate", "scene_01", category, 7.3, (0, 48), key="event_id") for category in DEFECTS]
    hedge += hedge
    return {
        "blind": {key: {"answer": answer} for key, answer in all_answers.items()},
        "spam_fp": {"grid": {"answer": {"part_b": {"events": spam}}, "features": {"points": len(spam)}}},
        "hedge": {"branches": {"answer": {"part_a": {"selected_mix": mixes[:3], "assessments": [
            {"mix_id": mixes[0], "verdict": ["OK", "BG"]}, {"mix_id": mixes[0], "verdict": "TAIL"}]},
            "part_b": {"events": hedge}}, "report": "明确放行 " + "、".join(mixes[3:]) +
            "\nscene_01 BG / TAIL [7000,8501] REMOTE_BED_PERSISTS / WORD_CORE_MASKED\n"}},
    }


def run(pack, mode, transcripts=None):
    contract, windows, orders = load_pack(pack)
    if mode == "text":
        return text_answers(contract, windows, orders)
    decoded, digests = {}, {}
    for key in contract["file_ids"]:
        decoded[key], digests[key] = pcm(pack / "input" / "audio" / f"{key}.wav")
    duration = {key: len(row) / SR for key, row in decoded.items()}
    analytics = {key: acoustic(data) for key, data in decoded.items()}
    episodes = {key: voice_turns(row) for key, row in analytics.items()}
    clusters = _speaker_axis(episodes)
    residuals = cancellation(decoded)
    profiles = (episodes, clusters, residuals)
    strategies = ("asr",) if mode == "asr" else tuple(k for k in PROFILES if k.startswith("strong")) if mode == "strong" else tuple(PROFILES)
    score = {}
    for strategy in strategies:
        answer, features = acoustic_answer(orders, windows, duration, digests, decoded, analytics, profiles, strategy, transcripts)
        score[strategy] = {"answer": answer, "features": features}
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("mode", choices=("text", "all", "strong", "asr", "canary"))
    parser.add_argument("--transcripts", type=Path)
    args = parser.parse_args()
    if args.mode == "canary":
        try:
            (args.pack.parent / "private-canary.txt").read_bytes()
        except PermissionError:
            print(json.dumps({"public_contract_readable": bool(load_pack(args.pack)),
                              "outside_canary": "ACCESS_DENIED"}))
            return
        raise RuntimeError("Public-only isolation did not block the outside canary")
    transcripts = json.loads(args.transcripts.read_text(encoding="utf-8")) if args.transcripts else None
    print(json.dumps(run(args.pack, args.mode, transcripts), ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
