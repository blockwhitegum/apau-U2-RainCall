"""Locked, deterministic audio primitives for the author's renders."""

from functools import lru_cache
from hashlib import sha256
from math import gcd
from pathlib import Path
import json
import struct
import subprocess

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, signal
import soundfile as sf

SR = 48000
OCTAVE_CENTERS = (125, 250, 500, 1000, 2000, 4000, 8000)
_K_SHELF = ([1.53512485958697, -2.69169618940638, 1.19839281085285],
            [1, -1.69065929318241, .73248077421585])
_K_HIGHPASS = ([1, -2, 1], [1, -1.99004745483398, .99007225036621])
_EPS = 1e-30


def amplitude(db):
    return np.power(10., np.asarray(db) / 20)


def db_power(power):
    return 10 * np.log10(np.maximum(power, _EPS))


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio))))


def scale_rms(audio, level):
    return audio * (amplitude(level) / max(rms(audio), 1e-12))


def stereo(audio):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("Expected mono or stereo frames")
    return np.broadcast_to(audio, (len(audio), 2))


def decode(path):
    """Decode native-rate channels and store a lossless float64 representation."""
    try:
        audio, rate = sf.read(path, dtype="float64", always_2d=True)
    except sf.LibsndfileError:
        parts = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                "-show_entries", "stream=sample_rate,channels", "-of", "json", str(path)],
                               check=True, capture_output=True).stdout
        stream, = json.loads(parts)["streams"]
        rate, channels = int(stream["sample_rate"]), int(stream["channels"])
        decoded = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                  "-map", "0:a:0", "-f", "f64le", "-c:a", "pcm_f64le", "-"],
                                 check=True, capture_output=True).stdout
        audio = np.frombuffer(decoded, dtype="<f8").reshape(-1, channels)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Audio is empty or nonfinite: {path}")
    return audio, rate


def pcm_hash(audio):
    return sha256(np.ascontiguousarray(audio, dtype="<f8").tobytes()).hexdigest()


def inspect_file(path):
    """Measure native metadata and hash decoded samples without retaining long assets."""
    try:
        with sf.SoundFile(path) as stream:
            digest = sha256()
            if not stream.frames:
                raise ValueError(f"Audio is empty: {path}")
            for block in stream.blocks(blocksize=262144, dtype="float64", always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError(f"Audio contains nonfinite data: {path}")
                digest.update(np.ascontiguousarray(block, dtype="<f8").tobytes())
            return stream.frames, stream.samplerate, stream.channels, digest.hexdigest()
    except sf.LibsndfileError:
        audio, rate = decode(path)
        return len(audio), rate, audio.shape[1], pcm_hash(audio)


def read_excerpt(path, start, end):
    try:
        with sf.SoundFile(path) as stream:
            stream.seek(start)
            return stream.read(end - start, dtype="float64", always_2d=True)
    except sf.LibsndfileError:
        return decode(path)[0][start:end]


@lru_cache(maxsize=16)
def _resample_fir(up, down):
    """25 zero crossings on either side, Kaiser beta 9.0, 94% source Nyquist."""
    factor = max(up, down)
    return signal.firwin(50 * factor + 1, .94 / factor, window=("kaiser", 9.0))


def resample(audio, source_rate, target_rate=SR):
    if source_rate == target_rate:
        return np.asarray(audio, dtype=np.float64)
    divisor = gcd(source_rate, target_rate)
    up, down = target_rate // divisor, source_rate // divisor
    return signal.resample_poly(audio, up, down, axis=0, window=_resample_fir(up, down),
                                padtype="constant")


def filter_audio(audio, cutoff, kind, order=2, rate=SR):
    sos = signal.butter(order, cutoff, btype=kind, fs=rate, output="sos")
    return signal.sosfilt(sos, audio, axis=0)


def fade(audio, attack, release, rate=SR):
    output = np.array(audio, dtype=np.float64, copy=True)
    for seconds, at_end in ((attack, False), (release, True)):
        count = min(round(seconds * rate), len(output))
        if count:
            gain = np.sin(np.linspace(0, np.pi / 2, count)) ** 2
            if output.ndim == 2:
                gain = gain[:, None]
            if at_end:
                output[-count:] *= gain[::-1]
            else:
                output[:count] *= gain
    return output


def integrated_loudness(audio):
    """BS.1770-4, stereo L/R weighting, 400 ms blocks, 75% overlap, two gates."""
    weighted = signal.lfilter(*_K_SHELF, stereo(audio), axis=0)
    weighted = signal.lfilter(*_K_HIGHPASS, weighted, axis=0)
    if len(weighted) < 19200:
        weighted = np.pad(weighted, ((0, 19200 - len(weighted)), (0, 0)))
    summed = np.sum(weighted ** 2, axis=1)
    cumulative = np.r_[0., np.cumsum(summed)]
    starts = np.arange(0, len(weighted) - 19200 + 1, 4800)
    blocks = (cumulative[starts + 19200] - cumulative[starts]) / 19200
    absolute = blocks[-.691 + db_power(blocks) >= -70]
    if not len(absolute):
        return float("-inf")
    relative = absolute[absolute >= np.mean(absolute) / 10]
    return float(-.691 + db_power(np.mean(relative)))


@lru_cache(maxsize=4)
def _peak_fir(oversample):
    return signal.firwin(96 * oversample + 1, 1 / oversample, window=("kaiser", 10.0))


def true_peak(audio, oversample=4):
    if oversample < 4:
        raise ValueError("True peak requires at least 4x oversampling")
    up = signal.resample_poly(audio, oversample, 1, axis=0, window=_peak_fir(oversample))
    return float(db_power(max(np.max(np.abs(up)), np.max(np.abs(audio))) ** 2))


def normalize_mix(audio, loudness=-20., ceiling=-1.5):
    output = audio * amplitude(loudness - integrated_loudness(audio))
    peak = true_peak(output)
    if peak > ceiling:
        output *= amplitude(ceiling - .04 - peak)
    if not np.isfinite(output).all() or abs(integrated_loudness(output) - loudness) > .499:
        raise ValueError("Mix crest factor exceeds loudness/true-peak tolerance")
    return output


def spectrum(audio, size=4096, hop=1024):
    audio = stereo(audio)
    if len(audio) < size:
        audio = np.pad(audio, ((0, size - len(audio)), (0, 0)))
    windows = sliding_window_view(audio, size, axis=0)[::hop]
    window = signal.windows.hann(size, sym=False)
    transform = fft.rfft(windows * window, axis=-1)
    power = np.mean(np.abs(transform) ** 2, axis=1)
    power[:, 1:-1] *= 2
    return fft.rfftfreq(size, 1 / SR), power


def ltas(audio):
    frequency, spectra = spectrum(audio)
    mean = np.mean(spectra, axis=0)
    total = mean.sum()
    return {str(center): float(db_power(mean[(frequency >= center / np.sqrt(2)) &
                                             (frequency < center * np.sqrt(2))].sum() / max(total, _EPS)))
            for center in OCTAVE_CENTERS}


def spectral_shape(audio, gains, centers):
    """Apply a smooth linear-phase correction interpolated over log frequency."""
    frequencies = np.r_[0., 50., centers, 14000., SR / 2]
    levels = np.r_[gains[0], gains[0], gains, gains[-1], gains[-1]]
    grid = np.linspace(0, SR / 2, 4097)
    shape = np.interp(np.log(np.maximum(grid, 20)), np.log(np.maximum(frequencies, 20)), levels)
    impulse = signal.firwin2(1025, grid, amplitude(shape), fs=SR)
    return signal.fftconvolve(audio, impulse[:, None], mode="same", axes=0)


def spatial_metrics(audio):
    lr = stereo(audio)
    left, right = lr.T
    mid, side = (left + right) / 2, (left - right) / 2
    return {
        "side_to_mid_db": float(db_power(np.mean(side ** 2) / max(np.mean(mid ** 2), _EPS))),
        "ild_db": float(db_power(np.mean(left ** 2) / max(np.mean(right ** 2), _EPS))),
        "lr_correlation": float(np.dot(left, right) /
                                max(np.sqrt(np.dot(left, left) * np.dot(right, right)), _EPS)),
    }


def prepare_impulse(audio, rate):
    impulse = resample(audio.mean(axis=1), rate)
    direct = int(np.argmax(np.abs(impulse)))
    impulse = impulse[direct:min(len(impulse), direct + round(.36 * SR))].copy()
    impulse[:round(.0015 * SR)] = 0
    impulse = fade(impulse, 0., .04)
    return impulse / max(np.linalg.norm(impulse), 1e-12)


def voice_route(audio, impulse, bus, pan=0.0, *, equal=False, color=0.0):
    """One native speech bandwidth, mild tonal changes and real room reflections."""
    voice = audio.reshape(-1)
    voice = filter_audio(voice, 95 if equal or bus == "local" else 140, "highpass")
    if not equal:
        colored = filter_audio(voice, 2600 + color, "lowpass")
        blend = .12 if bus == "local" else .30
        voice = voice * (1 - blend) + colored * blend
    wet = signal.fftconvolve(voice, impulse)
    direct = np.pad(voice, (0, len(wet) - len(voice)))
    wet_scale = .12 if equal else (.18 if bus == "local" else .46)
    if rms(wet):
        wet *= wet_scale * rms(direct) / rms(wet)
    elif not np.isfinite(wet).all():
        raise ValueError("Room response is nonfinite")
    angle = np.pi * (pan + 1) / 4
    return direct[:, None] * np.array([np.cos(angle), np.sin(angle)]) + wet[:, None] * np.array([.70, .71])


def pan_mono(audio, pan):
    angle = np.pi * (np.asarray(pan) + 1) / 4
    return np.column_stack((audio * np.cos(angle), audio * np.sin(angle)))


def write_pcm24(path, audio):
    """Write exactly a PCM fmt chunk and a data chunk with signed 24-bit L/R."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = stereo(audio)
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) >= 1:
        raise ValueError("Cannot write clipped/non-finite WAV")
    words = np.rint(audio * 8388608).clip(-8388608, 8388607).astype("<i4").reshape(-1)
    payload = words.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload), b"WAVE", b"fmt ",
                         16, 1, 2, SR, SR * 6, 6, 24, b"data", len(payload))
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("wb") as stream:
        stream.write(header)
        stream.write(payload)
    temp.replace(path)


def f0_track(audio, rate, *, min_hz=68, max_hz=390):
    """Pitch from normalized local autocorrelation with first-peak octave control."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    mono = resample(mono, rate, 8000)
    mono = filter_audio(mono, (60, 1250), "bandpass", rate=8000)
    size, hop = 400, 80
    if len(mono) < size:
        return np.array([]), np.array([])
    frames = sliding_window_view(mono, size)[::hop]
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    energy = np.mean(frames ** 2, axis=1)
    min_lag, max_lag = int(8000 / max_hz), int(8000 / min_hz)
    transformed = fft.rfft(frames, n=1024)
    acf = fft.irfft(np.abs(transformed) ** 2, n=1024)[:, :max_lag + 2]
    cumulative = np.column_stack((np.zeros(len(frames)), np.cumsum(frames ** 2, axis=1)))
    lags = np.arange(max_lag + 2)
    norm = np.sqrt(np.maximum(cumulative[:, size - lags] *
                              (cumulative[:, -1:] - cumulative[:, lags]), _EPS))
    acf /= norm
    peaks = (acf[:, min_lag:max_lag + 1] > acf[:, min_lag - 1:max_lag]) & (
        acf[:, min_lag:max_lag + 1] >= acf[:, min_lag + 1:max_lag + 2])
    values = np.where(peaks, acf[:, min_lag:max_lag + 1], 0.)
    strongest = values.max(axis=1)
    found = values >= np.maximum(.58, .89 * strongest)[:, None]
    peak = np.argmax(found, axis=1) + min_lag
    step = np.arange(len(frames))
    before, center, after = acf[step, peak - 1], acf[step, peak], acf[step, peak + 1]
    shift = .5 * (before - after) / np.minimum(before - 2 * center + after, -1e-9)
    voiced = (strongest >= .58) & (energy >= max(1e-8, np.max(energy) * .0008))
    pitch = np.where(voiced, 8000 / (peak + np.clip(shift, -.5, .5)), np.nan)
    return (np.arange(len(frames)) * hop + size / 2) / 8000, pitch


def pitch_summary(pitches):
    voiced = np.asarray(pitches)[np.isfinite(pitches)]
    if not len(voiced):
        return {"voiced_frames": 0, "q25_hz": None, "median_hz": None, "q75_hz": None,
                "quartiles_semitones_re_a4": None}
    semitones = 12 * np.log2(voiced / 440)
    quartiles = np.percentile(semitones, [25, 50, 75])
    hz = 440 * 2 ** (quartiles / 12)
    return dict(zip(("q25_hz", "median_hz", "q75_hz"), map(float, hz)),
                voiced_frames=len(voiced), quartiles_semitones_re_a4=quartiles.tolist())
