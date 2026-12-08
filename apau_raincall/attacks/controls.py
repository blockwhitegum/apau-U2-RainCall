"""Run balanced positive controls and apply the same probes to the private pilot."""

from collections import Counter
from pathlib import Path

import numpy as np
from scipy import signal

from .probes import cross_file_diff, f0_hf, hangup_energy, region, voicing_gap
from ..audio_ops import SR, decode, fade, f0_track, filter_audio, scale_rms, stereo, write_pcm24
from ..schemas import read_json, write_json
from ..u2_spec import ACTIONS, OBSERVATIONS

GROUPS = {"F0xHF": "ROUTE", "hangup_energy": "BG", "voicing_gap": "TAIL", "cross_file_diff": "PROP"}
TURN_WINDOWS = [(0.3, 2.38), (3.18, 5.27)]
HANGUP = 3.08
MASK = 3.66
_CONTROL_LEN = 6 * SR
_EXPOSURES = 20
_VOICING_RETEST_SEED = 634721


def _sample_block(sources, asset, rng, seconds):
    row = sources.assets[asset]
    if row["recording_kind"] == "dialogue":
        return sources.segment({"asset": asset})[0]
    high = max(0, row["frames"] / row["native_sr"] - seconds - .03)
    return sources.segment({"asset": asset, "from": rng.uniform(0, high) if high else 0.,
                            "seconds": min(seconds, row["duration_s"])})[0]


def _overlay(target, clip, seconds, gain):
    start = round(seconds * SR)
    end = min(len(target), start + len(clip))
    if end > start:
        target[start:end] += stereo(scale_rms(clip[:end-start], gain))


def _pitch_leak(out, voices, index, label):
    for role, voice in enumerate(voices):
        # Resample the native recording for the intentionally poor control.
        rate_ratio = (4, 5) if role == 0 else (5, 4)
        pitched = signal.resample_poly(voice, *rate_ratio, axis=0)[:round(1.96 * SR)]
        telephone = (role == 0) == label
        if telephone:
            pitched = filter_audio(pitched, 2300, "lowpass", order=4)
        else:
            pitched = pitched + .55 * filter_audio(pitched, 3200, "highpass")
        turn = (role + index) % 2
        _overlay(out, fade(pitched, .025, .055), TURN_WINDOWS[turn][0] + .05, -24)


def _hangup_leak(out, voice, crowd, label):
    start = .52
    segment = crowd
    if not label:
        segment = segment[:round((HANGUP - start) * SR)]
    _overlay(out, fade(filter_audio(segment, (140, 4800), "bandpass"), .06, .065), start, -23)
    _overlay(out, fade(voice[:round(.88 * SR)], .03, .045), .68, -28)


def _voicing_leak(out, voice, transient, label):
    time, pitch = f0_track(voice, SR)
    valid = time[np.isfinite(pitch)]
    if not len(valid):
        raise ValueError("Control voice has no periodic speech")
    last = float(valid[-1])
    length = min(round((last + .075) * SR), len(voice))
    start = MASK - last - (.015 if label else .31)
    if start < .35:
        keep = round((.35 - start) * SR)
        voice, length, start = voice[keep:], length - keep, .35
    _overlay(out, fade(voice[:length], .02, .025), start, -24)
    _overlay(out, fade(transient, .007, .09), MASK, -20.8)


def _cross_leak(out, voice, transient, label, rng):
    _overlay(out, fade(voice[:round(1.75 * SR)], .04, .04), .55, -27)
    reference = out.copy()
    offset = int(rng.integers(-800, 800))
    shifted = np.roll(out, offset, axis=0) * rng.uniform(.75, 1.18)
    center = (3.0 if label else 4.49) + rng.uniform(-.12, .12)
    _overlay(shifted, fade(transient, .01, .075), center, -18.5)
    return shifted, reference, center


def _probe(group, audio, reference=None, *, scene=None):
    if group == "F0xHF":
        spans = [turn["span_s"] for turn in scene["turns"]] if scene else TURN_WINDOWS
        result = f0_hf(audio, spans)
        span = list(spans[0])
    elif group == "hangup_energy":
        time = scene["hangup"] if scene else HANGUP
        result = hangup_energy(audio, time)
        span = [time + .3, time + 1.5]
    elif group == "voicing_gap":
        time = scene["mask_onset"] if scene else MASK
        result = voicing_gap(audio, time)
        span = [time - .20, time + .40]
    else:
        align = cross_file_diff(audio, reference, stretch=False)
        lag = round((align["left_s"] - align["right_s"]) * SR + align["fractional_lag_samples"])
        compare = np.roll(reference, lag, axis=0)
        ref = compare.mean(axis=1)
        difference = audio.mean(axis=1)
        k = np.dot(difference, ref) / max(np.dot(ref, ref), 1e-18)
        magnitudes = (difference - k * ref) ** 2
        frames = round(.24 * SR)
        smooth = np.convolve(magnitudes, np.ones(97) / 97, "same")
        sums = np.r_[0., np.cumsum(smooth)]
        scores = sums[frames:] - sums[:-frames]
        original = np.r_[0., np.cumsum(audio.mean(axis=1) ** 2)]
        usable = slice(round(SR * 2.65), round(SR * 5.33))
        peak = usable.start + int(np.argmax(scores[usable]))
        span = [peak / SR, (peak + frames) / SR]
        result = dict(align, residual_peak_window=span,
                      residual_local_fraction=float(scores[peak] / max(original[peak+frames]-original[peak], 1e-18)),
                      alignment_lag_samples=lag, score=3.85 - span[0])
    mid = (span[0] + span[1]) / 2
    span = [max(span[0], mid - .70), min(span[1], mid + .70)]
    result["evidence_span_ms"] = [round(point * 1000) for point in span]
    return result


def _decision_boundary(rows):
    values = np.array([row["features"]["score"] for row in rows])
    labels = np.array([row["has_fault"] for row in rows], dtype=bool)
    candidates = np.unique(values)
    thresholds = np.r_[candidates[0] - 1, (candidates[:-1] + candidates[1:]) / 2, candidates[-1] + 1]
    score, _, direction, threshold = max(
        (np.mean((sign * (values - threshold) >= 0) == labels), -abs(threshold), sign, threshold)
        for sign in (1, -1) for threshold in thresholds
    )
    return {"threshold": float(threshold), "direction": direction, "development_accuracy": float(score)}


def _answer(identifier, group, features, decision):
    category = GROUPS[group]
    obs = OBSERVATIONS[category][int(decision)]
    action, protect = ACTIONS[category]
    verdict = category if decision else "OK"
    evidence = {"file_id": identifier, "span_ms": features["evidence_span_ms"], "obs": obs}
    correct_action = action if decision else "RELEASE"
    counterpart = {"file_id": identifier, "span_ms": [350, 1100], "obs": OBSERVATIONS[category][0]}
    return {"part_a": {"selected_mix": None if decision else identifier,
                       "assessments": [{"mix_id": identifier, "verdict": verdict, "obs": obs,
                                        "evidence": evidence}]},
            "part_b": {"events": [{"event_id": "e1", "verdict": verdict, "obs": obs, "evidence": evidence}],
                       "windows": [{"window_id": "w1", "verdict": verdict, "obs": obs, "evidence": evidence}],
                       "compare": {"left_window_id": "w1", "right_window_id": None, "keep_window_id": "w1"}},
            "part_c": {"orders": [{"order_id": "c1", "action": correct_action, "protect": protect,
                                   "target": evidence, "counter": counterpart,
                                   "reason": f"{group} measured score {features['score']:.4f} at the cited interval."}]}}


def _scores(row, decision):
    correct = row["has_fault"] == decision
    evidence = row["features"]["evidence_span_ms"]
    truth = row["anchor_ms"]
    local = evidence[0] - 190 <= truth <= evidence[1] + 190
    return {"A_classification": int(correct), "B_classification_and_window": int(correct and local),
            "C_action_target_and_protect_proxy": int(correct and local)}


def _render_group(group, directory, sources, pool, seed):
    rng = np.random.default_rng(seed)
    order = [(split, bool(index % 2)) for split, count in (("fit", 8), ("held_out", _EXPOSURES))
             for index in rng.permutation(count)]
    rows = []
    for index, (split, label) in enumerate(order):
        pointer = 0 if split == "fit" else len(pool["speech"]) // 3
        donors = pool["speech"][:len(pool["speech"])//3] if split == "fit" else pool["speech"][pointer:]
        choices = rng.choice(donors, size=2, replace=False)
        voices = [_sample_block(sources, source, rng, 2.1) for source in choices]
        bed_source = pool["bed"][index % len(pool["bed"])]
        bed = _sample_block(sources, bed_source, rng, 6.)
        bed = fade(scale_rms(stereo(bed), -42 + rng.uniform(-4, 2)), .03, .06)
        out = np.zeros((_CONTROL_LEN, 2))
        _overlay(out, bed, 0., -42)
        transient_id = pool["transient"][index % len(pool["transient"])]
        transient = _sample_block(sources, transient_id, rng, .46)
        ref, anchor = None, 0.
        if group == "F0xHF":
            _pitch_leak(out, voices, index, label)
            anchor = 1.15
        elif group == "hangup_energy":
            source = pool["crowd"][index % len(pool["crowd"])]
            crowd = _sample_block(sources, source, rng, 5.45)
            _hangup_leak(out, voices[0], crowd, label)
            anchor = HANGUP + .7
        elif group == "voicing_gap":
            _voicing_leak(out, voices[0], transient, label)
            anchor = MASK
        else:
            out, ref, anchor = _cross_leak(out, voices[0], transient, label, rng)
        identifier = f"case_{rng.integers(10_000_000, 99_999_999)}"
        path = directory / group / (identifier + ".wav")
        write_pcm24(path, out * min(1., .75 / np.max(np.abs(out))))
        if ref is not None:
            ref_path = path.with_name(identifier + "_reference.wav")
            write_pcm24(ref_path, ref)
            ref = decode(ref_path)[0]
        features = _probe(group, decode(path)[0], ref)
        rows.append({"id": identifier, "split": split, "has_fault": label, "anchor_ms": round(anchor * 1000),
                     "file": f"{group}/{path.name}", "features": features, "speech_donors": list(map(str, choices))})
    fit = _decision_boundary([row for row in rows if row["split"] == "fit"])
    for row in rows:
        score = row["features"]["score"]
        row["prediction"] = bool(fit["direction"] * (score - fit["threshold"]) >= 0)
        row["answer"] = _answer(row["id"], group, row["features"], row["prediction"])
        row["scores"] = _scores(row, row["prediction"])
    tests = [row for row in rows if row["split"] == "held_out"]
    accuracy = float(np.mean([row["scores"]["A_classification"] for row in tests]))
    return {"accuracy": accuracy, "test_cases": len(tests), "fit_cases": len(rows) - len(tests),
            "test_label_counts": dict(Counter(str(row["has_fault"]).lower() for row in tests)),
            "meets_80_percent": accuracy >= .8, "boundary": fit,
            "seed": seed,
            "sections": {key: float(np.mean([row["scores"][key] for row in tests])) for key in tests[0]["scores"]},
            "cases": rows}


def _pilot_probes(pilot, controls):
    manifest = read_json(Path(pilot) / "pilot_manifest.json")
    audition = manifest["auditions"]
    group_category = {kind: group for group, kind in GROUPS.items() if group != "cross_file_diff"}
    outputs = {}
    for kind in ("PROP", "ROUTE", "TAIL", "DOOR", "PAUSE", "BG"):
        files = [row for row in audition if row["category"] == kind]
        group = group_category.get(kind)
        candidates = []
        for row in files:
            features = {"F0xHF": row["F0xHF"],
                        "hangup_energy": row["hangup_energy_mod"], "voicing_gap": row["voicing_gap"]}
            record = {"id": row["id"], "polarity": row["polarity"], "F0xHF": features["F0xHF"],
                      "hangup_energy": features["hangup_energy"], "voicing_gap": features["voicing_gap"]}
            if group:
                rule = controls[group]["boundary"]
                record["matched_probe_score"] = features[group]["score"]
                record["positive_control_threshold_prediction"] = bool(
                    rule["direction"] * (features[group]["score"] - rule["threshold"]) >= 0)
                record["risk_order"] = rule["direction"] * features[group]["score"]
            candidates.append(record)
        comparison = None
        if group:
            ranking = sorted(candidates, key=lambda row: row["risk_order"], reverse=True)
            delta = ranking[0]["risk_order"] - ranking[1]["risk_order"]
            if abs(delta) < 1e-8:
                delta = 0.
            comparison = {"probe": group, "ranked_first": ranking[0]["id"] if delta else None,
                          "rank_hits_defect": ranking[0]["polarity"] == "defect" if delta else None,
                          "rank_margin": delta}
        outputs[kind] = {"pair": candidates, "applicable_probe": comparison}
    diffs = manifest["cross_file_checks"]
    return {"pair_diagnostics": outputs, "pair_count": diffs["pair_count"],
            "maximum_coarse_correlation": diffs["maximum_coarse_correlation"],
            "most_negative_refined_residual_db": diffs["most_negative_refined_residual_db"],
            "evaluation": "Exploratory, one independent pair per category. Known review windows. "
                          "No held-out pilot AUC or release score."}


def verify_attack_controls(out, *, lock="work/source_lock.json", pilot="work/pilot"):
    from ..build_u2_task import Sources
    sources = Sources(read_json(lock))
    bank = list(sources.assets.values())
    pool = {
        "speech": sorted(asset["asset_id"] for asset in bank if asset["recording_kind"] == "dialogue"
                         and not asset.get("counterfactual_only")
                         and asset["excerpt_f0"]["voiced_frames"] > 50),
        "bed": sorted(asset["asset_id"] for asset in bank if "rain_bed" in asset["slots"]),
        "crowd": sorted(asset["asset_id"] for asset in bank if "crowd" in asset["slots"] and asset["duration_s"] > 6),
        "transient": sorted(asset["asset_id"] for asset in bank if "metal_decoy" in asset["slots"]),
    }
    out = Path(out)
    controls = {}
    for index, group in enumerate(GROUPS):
        print(f"Running {group} positive controls", flush=True)
        seed = _VOICING_RETEST_SEED if group == "voicing_gap" else 628612 + index
        controls[group] = _render_group(group, out, sources, pool, seed)
    result = {"status": "PASS" if all(group["meets_80_percent"] for group in controls.values()) else "FAIL",
              "required_accuracy": .8, "groups": controls, "pilot": _pilot_probes(pilot, controls),
              "score_type": "Milestone 1 classification and localization. A/B/C are control-specific proxies."}
    write_json(out / "attack_controls_report.json", result)
    return result
