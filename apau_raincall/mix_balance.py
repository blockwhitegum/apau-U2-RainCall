"""Local gain, spectral and spatial matching for real-source pair renders."""

import numpy as np
from scipy import ndimage

from .audio_ops import SR, filter_audio, rms, spectrum


def _covariance(audio):
    return audio.T @ audio / len(audio) + np.eye(2) * 1e-12


def _symmetric_power(matrix, power):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.maximum(values, 1e-14)**power) @ vectors.T


def _color_pair(positions, audio, work, target):
    frequencies, power = spectrum(audio, 2048, 480)
    bands = np.array([np.mean(power[:, (frequencies >= left) & (frequencies < right)], axis=0).sum()
                      for left, right in zip(positions, positions[1:])])
    bands /= max(bands.sum(), 1e-15)
    if target is None:
        return bands
    power_ratio = np.sqrt(np.maximum(target, 1e-9) / np.maximum(bands, 1e-9))
    points = np.sqrt(positions[1:] * positions[:-1])
    curves = np.interp(np.fft.rfftfreq(len(work), 1 / SR), points, np.clip(power_ratio, .35, 2.85))
    return np.fft.irfft(np.fft.rfft(work, axis=0) * curves[:, None], n=len(work), axis=0)


def _envelope(audio, window_s, band):
    filtered = filter_audio(audio, band, "bandpass") if band else audio
    squared = np.mean(np.square(filtered), axis=1)
    return np.sqrt(np.maximum(ndimage.uniform_filter1d(squared, size=round(window_s * SR)), 1e-11))


def _resize_envelope(audio, target, window_s, band):
    present = _envelope(audio, window_s, band)
    gain = np.clip(target / present, .37, 2.7)
    gain = ndimage.uniform_filter1d(gain, size=round(.023 * SR))
    return audio * gain[:, None]


def match_window(pair, starts, seconds, *, color=False, space=False, level=True,
                 envelope=False, band=None, pad_s=.16):
    """Give sides the same coarse operating point while preserving their recorded identities."""
    if not any((color, space, level, envelope)):
        return pair
    n = round(seconds * SR)
    starts = [round(value * SR) for value in starts]
    pad = min(round(pad_s * SR), min(starts), *(len(item) - left - n for item, left in zip(pair, starts)))
    if pad < 0 or n < round(.10 * SR):
        raise ValueError("Pair balance window exceeds programme duration")
    central = slice(pad, pad + n)
    originals = [item[left - pad:left + n + pad] for item, left in zip(pair, starts)]
    working = [item.copy() for item in originals]
    if envelope:
        window_s = .032 if envelope == "pulses" else .065
        envs = [_envelope(item, window_s, band) for item in working]
        goal = np.sqrt(envs[0] * envs[1])
        working = [_resize_envelope(item, goal, window_s, band) for item in working]
    if color:
        positions = np.array([20., 71, 120, 182, 230, 317, 484, 720, 1050, 1550, 2330, 3300,
                              3970, 5440, 7500, 10500, 14500, 18100, SR / 2])
        for _ in range(2):
            colors = [_color_pair(positions, item[central], item, None) for item in working]
            goal = np.sqrt(colors[0] * colors[1])
            goal /= max(goal.sum(), 1e-12)
            working = [_color_pair(positions, item[central], item, goal) for item in working]
    if envelope:
        for _ in range(2):
            envs = [_envelope(item, window_s, band) for item in working]
            goal = np.sqrt(envs[0] * envs[1])
            working = [_resize_envelope(item, goal, window_s, band) for item in working]
    if space:
        covs = [_covariance(item[central]) for item in working]
        mean = _symmetric_power((covs[0] + covs[1]) * .5, .5)
        working = [item @ (_symmetric_power(cov, -.5) @ mean) for item, cov in zip(working, covs)]
    elif level:
        levels = [rms(item[central]) for item in working]
        goal = np.sqrt(levels[0] * levels[1])
        working = [item * (goal / max(rms(item[central]), 1e-12)) for item in working]
    ramp = np.sin(np.linspace(0, np.pi / 2, pad, endpoint=False))**2
    blend = np.r_[ramp, np.ones(n), ramp[::-1]][:, None]
    result = [item.copy() for item in pair]
    for audio, left, original, mixed in zip(result, starts, originals, working):
        audio[left - pad:left + n + pad] = original * (1 - blend) + mixed * blend
    return result


def lift_quiet_sections(audio, lift_db):
    """Lift low-level detail in a recording with a smoothed, bounded gain curve."""
    n = round(.036 * SR)
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(audio[:, 0]**2, n), 1e-12))
    target = np.quantile(env, .87)
    gain = np.clip((target / np.maximum(env, target * .06))**.38, .8, 10**(lift_db / 20))
    return audio * ndimage.uniform_filter1d(gain, n)[:, None]


def collision_duck(audio, onset):
    """Ride dialogue gain under a recorded collision while keeping the release continuous."""
    start = round(onset * SR)
    frame = np.arange(max(0, start), min(len(audio), start + round(.39 * SR)))
    elapsed = (frame - start) / SR
    attack = np.minimum(elapsed / .014, 1.)
    release = np.clip((.39 - elapsed) / .11, 0., 1.)
    envelope = np.sin(.5 * np.pi * np.minimum(attack, release)) ** 2
    result = audio.copy()
    result[frame] *= 10 ** (-13.5 * envelope[:, None] / 20)
    return result


def match_band_fraction(pair, starts, seconds, band, *, field_size, statistic=np.mean, padding=.10):
    """Match broad-band power balance without flattening the recordings' fine structure."""
    length = round(seconds * SR)
    at = [round(start * SR) for start in starts]
    pad = min(round(padding * SR), min(at), *(len(item) - ini - length for item, ini in zip(pair, at)))
    if pad < 0:
        raise ValueError("Band matching window exceeds the mix")
    window = slice(pad, pad + length)
    chunks = [item[start - pad:start + length + pad].copy() for item, start in zip(pair, at)]
    frequency = np.fft.rfftfreq(len(chunks[0]), 1 / SR)
    low, high = band
    skirt = min(65, low * .16)
    curve = np.clip(np.minimum((frequency - low) / skirt + .50, (high - frequency) / skirt + .50), 0., 1.)
    for _ in range(3):
        ratios = []
        for chunk in chunks:
            freq, power = spectrum(chunk[window], field_size, 480)
            chosen = (freq >= low) & (freq < high)
            fraction = float(statistic(power[:, chosen].sum(axis=1) / np.maximum(power.sum(axis=1), 1e-18)))
            fraction = np.clip(fraction, 1e-5, 1 - 1e-5)
            ratios.append(fraction / (1 - fraction))
        aim = np.sqrt(ratios[0] * ratios[1])
        for i, ratio in enumerate(ratios):
            transform = np.exp(curve * np.clip(.5 * np.log(aim / ratio), -.84, .84))
            chunks[i] = np.fft.irfft(np.fft.rfft(chunks[i], axis=0) * transform[:, None], n=len(chunks[i]), axis=0)
    level = np.sqrt(rms(pair[0][at[0]:at[0] + length]) * rms(pair[1][at[1]:at[1] + length]))
    ramp = np.sin(np.linspace(0, np.pi / 2, pad, endpoint=False))**2
    weight = np.r_[ramp, np.ones(length), ramp[::-1]][:, None]
    result = [audio.copy() for audio in pair]
    for audio, start, chunk in zip(result, at, chunks):
        original = audio[start - pad:start + length + pad]
        scale = level / max(rms(chunk[window]), 1e-12)
        original[:] = original * (1 - weight) + scale * chunk * weight
    return result
