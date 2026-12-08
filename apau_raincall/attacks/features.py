"""Signal-derived features shared by the verification and public DSP attacks."""

import numpy as np
from scipy import fft, signal

from ..audio_ops import SR, db_power, spectrum
from .probes import _mod_features, f0_hf, region


def cepstra(frequency, power):
    edges = 700 * (np.geomspace(1 + 130 / 700, 1 + 7800 / 700, 28) - 1)
    filters = np.maximum(0, np.minimum((frequency - edges[:-2, None]) / np.diff(edges)[:-1, None],
                                      (edges[2:, None] - frequency) / np.diff(edges)[1:, None]))
    return fft.dct(np.log(np.maximum(power @ filters.T, 1e-18)), axis=-1, norm="ortho")[:, 1:13]


def reflection_index(audio):
    mono = audio.mean(axis=1)
    peak = np.maximum(np.abs(mono[:-1]), 1e-10)
    attack = np.abs(np.diff(mono)) / np.maximum(np.median(peak), peak)
    picks = signal.find_peaks(attack, distance=round(.09 * SR))[0]
    valid = picks[(picks > .046 * SR) & (picks < len(audio) - .105 * SR)]
    if not len(valid):
        return 0.0
    selected = valid[np.argsort(attack[valid])[-12:]]
    ratios = []
    for onset in selected:
        short = mono[onset:onset + round(.024 * SR)]
        late = mono[onset + round(.047 * SR):onset + round(.103 * SR)]
        ratios.append(db_power(np.mean(late**2)) - db_power(np.mean(short**2)))
    return float(np.median(ratios))


def route_features(audio, turns):
    joint = f0_hf(audio, turns)
    mfcc, reflections = [], []
    for span in turns:
        excerpt = region(audio, span)
        f, p = spectrum(excerpt, 1024, 480)
        energy = p.sum(axis=1)
        choice = energy >= np.quantile(energy, .35)
        mfcc.append(np.median(cepstra(f, p)[choice], axis=0))
        reflections.append(reflection_index(excerpt))
    delta_f0 = joint["delta_semitones"]
    tilt = joint["delta_hf_db"]
    return {"F0xHF": joint["score"], "mfcc": [vector.tolist() for vector in mfcc],
            "mfcc_hf_joint": float((mfcc[1][1] - mfcc[0][1]) * tilt),
            "reflection_by_turn": reflections, "early_late_reflection_turn": reflections[1] - reflections[0],
            "f0_delta": delta_f0, "hf_delta": tilt}


def pause_features(audio, start):
    early = _mod_features(region(audio, (start + .26, start + 1.65)))
    late = _mod_features(region(audio, (start + 2.86, start + 4.25)))
    return {"pause_rms": early["rms_dbfs"], "pause_modulation": early["log_env_robust_range_db"],
            "pause_speech_power": early["speech_band_fraction"], "pause_pulse_2_11": early["modulation_2_11_db"],
            "early_late_energy": early["rms_dbfs"] - late["rms_dbfs"]}
