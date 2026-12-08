"""Render independent private controls and measure shortcuts on decoded recordings."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import signal

from .attacks.features import pause_features, route_features
from .attacks.probes import (all_file_pairs, cross_file_diff, hangup_energy, region, voicing_gap, window_metrics)
from .audio_ops import SR, decode, f0_track, integrated_loudness, pcm_hash, true_peak, write_pcm24
from .build_u2_task import Sources, _add, _shape_event, _unique_mix_uses, render
from .eval_u2 import position_match
from .mix_balance import collision_duck, lift_quiet_sections, match_band_fraction, match_window
from .schemas import file_hash, read_json, write_json
from .u2_spec import CATEGORIES, COUNTERFACTUAL_AUC_LIMIT, COUNTERFACTUAL_PROBES, FILE_SECONDS

SPLITS = {"dev": 628719, "held_out": 629223}
TAIL_HOLDOUT_SEED = 630027
TAIL_HOLDOUT_GROUP = "TAIL_REVISION8_HOLDOUT"
PAIR_COUNT = 12
PAIR_SECONDS = {"dev": 8.0, "held_out": 7.5}
TAIL_SHIFTS = np.linspace(.155, .630, 48)
TAIL_RELEASE_LIFT_DB = 7.

# Native original recordings for the two sides of the development boundary.
BANKS = {
    "dev": {
        "keys": ("fsd_125385",), "cup": ("fsd_206171", "fsd_369910"), "steps": ("fsd_234855",),
        "metal_decoy": ("fsd_119844",), "latch": ("fsd_128178",), "door": ("fsd_257373",),
        "wet_steps": ("fsd_119086",), "traffic": ("fsd_128124",),
        "busy": ("fsd_328188",), "clock": ("fsd_210571",), "heart": ("commons_157415526",),
        "crowd": ("fsd_266191", "fsd_199340"), "disconnect": ("fsd_406233",),
        "clatter": ("fsd_387209", "fsd_275585"),
        "engine": ("fsd_432654",), "rir": ("rir_booth_230", "rir_office_258"), "bed": ("commons_50086751",),
    },
    "held_out": {
        "keys": ("fsd_157916", "fsd_30544"), "cup": ("fsd_35835",), "steps": ("fsd_26010",),
        "metal_decoy": ("fsd_157150", "fsd_331965"), "latch": ("fsd_422262",), "door": ("fsd_69387", "fsd_62601"),
        "wet_steps": ("fsd_236293",), "traffic": ("fsd_26792", "fsd_17926"),
        "busy": ("fsd_188693",), "clock": ("fsd_31939", "fsd_46722"), "heart": ("commons_148521488", "commons_148521893"),
        "crowd": ("fsd_185058", "fsd_69307"), "disconnect": ("fsd_406240",),
        "clatter": ("fsd_275580", "fsd_142594"),
        "engine": ("fsd_126036",), "rir": ("rir_booth_234", "rir_office_262"),
        "bed": ("commons_45013715", "commons_63985757", "commons_109624713", "commons_192340766"),
        "tail_bed": tuple(f"fs_preview_{i}" for i in (236292, 188681, 380153, 427549, 363252, 398741, 328995, 200972)),
    },
}
ACTUAL_SOURCE_ANCHORS = {
    "fsd_125385": (.97, 2.01, 2.88, 3.26), "fsd_157916": (1.35, 3.61, 4.01, 6.03, 8.18, 10.50),
    "fsd_30544": (.37, 1.57, 2.85, 4.03, 5.23, 6.34, 7.66), "fsd_206171": (.07, .46, 1.34),
    "fsd_369910": (.04,), "fsd_35835": (.28, .42, 1.12),
    "fsd_128178": (1.33, 3.98), "fsd_422262": (.97, 4.43, 8.72, 10.3),
    "fsd_257373": (.82, 2.04, 2.43), "fsd_69387": (.70, 1.63, 2.52), "fsd_62601": (.71, 1.40, 3.55),
    "fsd_406233": (2.63,), "fsd_406240": (.22,), "fsd_387209": (4.19, 5.7, 8.23, 9.86, 12.07),
    "fsd_275585": (.49,), "fsd_275580": (.84,), "fsd_142594": (.23,),
}
TAIL_CONTACTS = {
    "dev": {
        "strike": (("387209", 4.19), ("387209", 5.7), ("387209", 6.84), ("387209", 8.23),
                   ("387209", 9.86), ("387209", 12.07), ("387209", 13.29), ("387209", 14.27),
                   ("387209", 16.43), ("275585", .49), ("125385", .97), ("125385", 2.01)),
        "follow": (("119844", .79), ("119844", 2.13), ("119844", 3.89), ("119844", 4.55),
                   ("119844", 5.65), ("206171", .07), ("206171", 1.34), ("353105", .24),
                   ("353105", 1.21), ("125385", 2.88), ("387209", 3.39), ("387209", 18.6)),
        "decoy": (("234855", 1.04), ("234855", 5.09), ("234855", 12.27), ("234855", 17.02),
                  ("234855", 19.30), ("234855", 21.15), ("234855", 25.18), ("257373", .82),
                  ("257373", 2.04), ("257373", 2.70), ("369910", .04), ("331646", .04)),
    },
    "held_out": {
        "strike": (("275580", .84), ("142594", .23), ("331965", .33), ("331965", 1.02),
                   ("331965", 1.77), ("331965", 2.64), ("331965", 3.82), ("331965", 4.91),
                   ("331965", 6.28), ("331965", 6.98), ("35835", .42), ("35835", 1.12)),
        "follow": tuple(("157916", value) for value in
                        (.9, 2.95, 3.61, 5.16, 6.03, 6.64, 7.78, 8.62, 9.51, 10.50, 11.66, 12.69)),
        "decoy": tuple(("30544", value) for value in
                       (.37, .98, 1.57, 2.25, 2.85, 3.45, 4.03, 4.62, 5.23, 5.85, 6.74, 7.66)),
    },
}


def _speech_banks(assets):
    text_groups = defaultdict(list)
    for row in assets.values():
        if row["corpus"] == "FLEURS" and not row.get("counterfactual_only"):
            text_groups[row["sentence_id"]].append(row)
    split = dict.fromkeys(SPLITS)
    keys = sorted(text_groups)
    rng = np.random.default_rng(91004)
    rng.shuffle(keys)
    for i, name in enumerate(SPLITS):
        split[name] = [row for sentence in keys[i::2] for row in text_groups[sentence]]
    return split


def _bed_ranges(sources, bank, seconds):
    ranges = []
    for key in bank["bed"]:
        if key not in sources.assets:
            continue
        asset = sources.assets[key]
        rate = asset["native_sr"]
        start = int(.15 * rate)
        last = asset["frames"] - round(seconds * rate)
        ranges.extend((key, at / rate) for at in range(start, last, round((seconds + .10) * rate)))
    if len(ranges) < PAIR_COUNT:
        # Use 50 ms bed-handoff handles in disjoint intervals while keeping frame-exact 8 s outputs.
        for key in bank["bed"]:
            if key not in sources.assets:
                continue
            asset = sources.assets[key]
            rate = asset["native_sr"]
            if asset["frames"] // rate >= 48 and all(row[0] != key or row[1] != 0 for row in ranges):
                ranges = [(identifier, start) for identifier, start in ranges if identifier != key]
                length = round(seconds * rate)
                ranges.extend((key, start / rate) for start in range(0, asset["frames"] - length + 1, length))
                if len(ranges) >= PAIR_COUNT:
                    break
    if len(ranges) < PAIR_COUNT:
        raise ValueError("Counterfactual bank lacks 12 disjoint native rain excerpts")
    return ranges


def _pick(rng, items):
    return items[int(rng.integers(len(items)))]


def _tail_voice_times(sources, asset_id):
    audio, _ = sources.segment({"asset": asset_id})
    times, pitch = f0_track(lift_quiet_sections(audio, TAIL_RELEASE_LIFT_DB), SR)
    return times[np.isfinite(pitch)]


def _tail_holdout_dialogue(sources):
    eligible = []
    for asset in sorted(sources.assets.values(), key=lambda row: row["asset_id"]):
        if asset.get("counterfactual_only") != TAIL_HOLDOUT_GROUP:
            continue
        times = _tail_voice_times(sources, asset["asset_id"])
        if not len(times):
            continue
        starts = times[-1] - TAIL_SHIFTS
        # Eligibility uses the unchanged dry take and a single conservative collision duration.
        overlap = np.count_nonzero((times >= starts[:, None]) & (times < starts[:, None] + .40), axis=1)
        if max(overlap) >= 15:
            eligible.append(asset)
    if len({asset["sentence_id"] for asset in eligible}) < PAIR_COUNT:
        raise ValueError("TAIL requires 12 fresh text originals with sufficient dry voiced core")
    order = np.random.default_rng(TAIL_HOLDOUT_SEED + 404).permutation(len(eligible))
    return [eligible[i] for i in order]


def _render_pair(sources, split, category, idx, bed, voices):
    base = TAIL_HOLDOUT_SEED if split == "held_out" and category == "TAIL" else SPLITS[split]
    seed = base + 101 * CATEGORIES.index(category) + idx
    rng = np.random.default_rng(seed)
    bank = BANKS[split]
    anchor = 3.35 + float(rng.uniform(-.29, .29))
    primary = voices[idx % len(voices)]
    other = next(voices[(idx + offset) % len(voices)] for offset in range(1, len(voices))
                 if voices[(idx + offset) % len(voices)]["sentence_id"] != primary["sentence_id"])

    def event(slot, at, duration, level, *, style="foley", role=None, point=False, start=None, **options):
        key = _pick(rng, [item for item in bank[slot] if item in sources.assets])
        maximum = sources.assets[key]["duration_s"]
        if point:
            start = max(0., _pick(rng, ACTUAL_SOURCE_ANCHORS[key]) - .10)
        if start is None:
            start = float(rng.uniform(0., max(0., min(maximum - duration - .02, 20))))
        return {"asset": key, "role": role or slot, "from": start, "seconds": min(duration, maximum - start - .005),
                "at": at, "level": level, "style": style, **options}

    def turn(row, at, role, bus, index):
        return {"asset": row["asset_id"], "at": at, "role": role, "bus": bus, "level": -24.8,
                "pan": -.13 if bus == "remote" else .12, "rir": bank["rir"][index],
                "color_hz": float(rng.uniform(-155, 155))}

    def duration(row):
        return np.diff(row["excerpt_native_samples"])[0] / row["native_sr"]

    common = {"id": f"{split}_{category}_{idx:02d}", "seconds": PAIR_SECONDS[split], "seed": seed,
              "bed": {"asset": bed[0], "from": bed[1], "role": "rain_bed", "bus": "environment",
                      "level": -35.0 + float(rng.uniform(-3, 3))}}
    one = common | {"events": [], "turns": []}
    two = common | {"events": [], "turns": []}
    marks = {}
    if category == "ROUTE":
        if duration(primary) + duration(other) > PAIR_SECONDS[split] - 1.05:
            other = min((row for row in voices if row["sentence_id"] != primary["sentence_id"]), key=duration)
        ordered = (primary, other) if idx % 2 else (other, primary)
        elapsed = .34 + duration(ordered[0]) + .34
        first_role, second_role = ("留言者", "接听者") if idx % 4 < 2 else ("接听者", "留言者")
        marks["turns"] = [[.34, .34 + duration(ordered[0])], [elapsed, elapsed + duration(ordered[1])]]
        for plan, flipped in ((one, False), (two, True)):
            first_bus, second_bus = ("remote", "local") if (first_role == "留言者") != flipped else ("local", "remote")
            plan["turns"] = [turn(ordered[0], .34, first_role, first_bus, idx % 2),
                             turn(ordered[1], elapsed, second_role, second_bus, 1 - idx % 2)]
        anchor = elapsed
    elif category == "BG":
        if duration(primary) > 3.33:
            primary = min(voices, key=duration)
        anchor = 4.02 + float(rng.uniform(-.21, .21))
        marks["hangup"] = anchor
        voice = turn(primary, max(.28, anchor - duration(primary) - .30), "留言者", "remote", idx % 2)
        remote_at = anchor - 2.50
        end = anchor + 2.42
        remote = event("crowd", remote_at, end - remote_at, -29.1, style="remote_crowd", fade_out=.16)
        click = event("disconnect", anchor - .08, .24, -24.6, point=True, fade_in=.007, fade_out=.04)
        traffic = event("traffic", anchor - .36, 3.45, -32.7, style="driveby",
                        highpass=158, lowpass=3450, width=.21, fade_in=.18, fade_out=.30)
        room = event("steps", anchor + .18, 1.84, -34.8, lowpass=2750)
        engine = []
        if any(item in sources.assets for item in bank["engine"]):
            engine_start = float(rng.uniform(5.17, 5.92)) if split == "dev" else float(rng.uniform(3.94, 5.09))
            engine.append(event("engine", anchor + .04, 2.17, -30.5, start=engine_start, style="driveby",
                                highpass=82, lowpass=2700, width=.18, fade_in=.15, fade_out=.22, balance_gain=True))
        one["turns"] = two["turns"] = [voice]
        one["events"] = [remote | {"ends_at": anchor}, click, traffic, room, *engine]
        two["events"] = [remote, click, traffic | {"level": -35}, room | {"level": -36.5},
                         *(edge | {"level": -36.0} for edge in engine)]
    elif category == "PAUSE":
        tone_profile = bank["busy"][0] == "fsd_328188"
        tone_at = 1.55 + float(rng.uniform(-.16, .15))
        busy = event("busy", tone_at, 1.58 if tone_profile else 1.19, -28.4,
                     start=(idx % 7) + .018 if tone_profile else .035, fade_out=.016, highpass=180, lowpass=3500)
        end = tone_at + (1.51 if tone_profile else 1.14)
        marks["busy_end"] = end
        early, late = end + .24, end + 2.99
        clock = event("clock", early, 1.48, -32.5, style="clock", fade_in=.08, fade_out=.14)
        heart = event("heart", late, 1.48, -32.5, style="heart", fade_in=.08, fade_out=.14)
        one["events"] = [busy, clock, heart]
        two["events"] = [busy, clock | {"at": late}, heart | {"at": early}]
        anchor = early
    elif category == "DOOR":
        latch_at = anchor - .7
        leaf_at = anchor + .75
        shared = [event("latch", latch_at, .53, -27.2, point=True),
                  event("door", leaf_at, 1.05, -27.8, point=True),
                  event("wet_steps", leaf_at + 1.16, 1.82, -32),
                  event("traffic", 1.04, 2.0, -33.4, style="driveby", width=.31)]
        # Change the weather scene at two independently shaped Foley times.
        one["rain_opens_at"] = leaf_at + .08
        two["rain_opens_at"] = latch_at + .08
        one["events"] = two["events"] = shared
        marks["declared_change_s"] = [one["rain_opens_at"], two["rain_opens_at"]]
    elif category == "TAIL":
        source = primary
        start_at = 1.25 + float(rng.uniform(-.14, .15))
        voice = turn(source, start_at, "接听者", "local", idx % 2)
        voice["release_lift_db"] = TAIL_RELEASE_LIFT_DB
        dry_times = _tail_voice_times(sources, source["asset_id"]) + start_at
        end = float(dry_times[-1])
        ambient = render(sources, common | {"turns": [], "events": []}, diagnostics=False)["audio"]
        speech = render(sources, common | {"turns": [voice], "events": []}, diagnostics=False)["audio"] - ambient
        pass_onsets = [end - shift for shift in (.012, .020, .028, .037)]
        bank_index = (idx * 5 + 2) % PAIR_COUNT

        def contact(slot, width, level, lead, name, **options):
            key, source_at = TAIL_CONTACTS[split][slot][bank_index]
            key = "fsd_" + key
            start = max(0., source_at - lead)
            length = min(width, sources.assets[key]["duration_s"] - start - .004)
            return {"asset": key, "role": name, "from": start, "seconds": length, "at": 0., "level": level,
                    "fade_in": .006, **options}

        lead = .032
        impact = contact("strike", .61, -9.5, lead, "collision_strike", sustain_db=11., peak_db=-2.8)
        raw_impact, _ = sources.segment(impact)
        strike = _shape_event(raw_impact, impact)
        follow = contact("follow", .50, -11.5, .035, "collision_followthrough", sustain_db=11.,
                         fade_out=.10, peak_db=-4.5)
        raw_follow, _ = sources.segment(follow)
        clatter = _shape_event(raw_follow, follow)
        follow_at = -.009
        effective_length = max(len(strike) / SR - lead, follow_at + len(clatter) / SR)

        def overlaps(onset):
            return int(np.count_nonzero((dry_times >= onset) & (dry_times < onset + effective_length)))

        defect_onsets = [end - shift for shift in TAIL_SHIFTS if 15 <= overlaps(end - shift) <= 25]
        if not defect_onsets:
            raise ValueError(f"TAIL source lacks 150–250 ms voiced core before the final release: {voice['asset']}")

        def measure_at(onset):
            draft = ambient + collision_duck(speech, onset)
            _add(draft, strike, onset - lead)
            _add(draft, clatter, onset + follow_at)
            return voicing_gap(draft, onset)

        good = [measure_at(value) for value in pass_onsets]
        bad = [measure_at(value) for value in defect_onsets]
        def similarity(left, right):
            return (abs(left["pre_voicing_gap_s"] - right["pre_voicing_gap_s"]) +
                    .25 * abs(left["voiced_fraction_before"] - right["voiced_fraction_before"]) +
                    .006 * abs(right["pre_level_delta_db"] - left["pre_level_delta_db"]) +
                    .55 * abs(right["voiced_fraction_during"] - left["voiced_fraction_during"]))
        i, j = min(((i, j) for i in range(len(good)) for j in range(len(bad))),
                   key=lambda pair: similarity(good[pair[0]], bad[pair[1]]))
        pass_hit, fail_hit = pass_onsets[i], defect_onsets[j]
        impact["at"] = pass_hit - lead
        decoy = contact("decoy", .46, -22.4, .04, "legal_contact") | {"at": .56}
        one["turns"] = [voice | {"collision_duck_at_s": pass_hit}]
        two["turns"] = [voice | {"collision_duck_at_s": fail_hit}]
        one["events"] = [impact, follow | {"at": pass_hit + follow_at}, decoy]
        two["events"] = [impact | {"at": fail_hit - lead}, follow | {"at": fail_hit + follow_at}, decoy]
        marks["mask_onsets"] = [pass_hit, fail_hit]
        marks["dry_voiced_overlap_s"] = [overlaps(onset) / 100 for onset in (pass_hit, fail_hit)]
        anchor = end
    else:
        step_at = anchor - .93
        second_at = anchor + 1.61
        key = event("keys", anchor, .51, -23., point=True)
        cup = event("cup", second_at, .51, -23.1, point=True)
        common_events = [event("steps", step_at, .92, -32), event("metal_decoy", 1.19, .46, -28)]
        one["events"] = [*common_events, key, cup]
        two["events"] = [*common_events, key | {"at": second_at}, cup | {"at": anchor}]
    marks["anchor"] = anchor
    return one, two, marks


def _features(category, audio, marks, polarity):
    if category == "ROUTE":
        return route_features(audio, marks["turns"])
    if category == "BG":
        row = hangup_energy(audio, marks["hangup"])
        return {"hangup_energy": row["delta_db"], "hangup_modulation": row["modulation_delta_db"],
                "hangup_2_11_hz": row["post"]["modulation_2_11_db"] - row["pre"]["modulation_2_11_db"],
                "speech_band_power": row["post"]["speech_band_fraction"], "mel_color": row["color_distance_db_l2"],
                "voiced_fraction": row["post"]["voiced_fraction"], "post_rms": row["post"]["rms_dbfs"]}
    if category == "PAUSE":
        return pause_features(audio, marks["busy_end"])
    if category == "TAIL":
        row = voicing_gap(audio, marks["mask_onsets"][polarity])
        return {key: row[key] for key in ("pre_voicing_gap_s", "pre_level_delta_db",
                                         "voiced_fraction_before", "voiced_fraction_during")}
    anchor = marks["declared_change_s"][polarity] if category == "DOOR" else marks["anchor"]
    before = window_metrics(audio, (anchor - .67, anchor - .08))
    after = window_metrics(audio, (anchor + .12, anchor + .72))
    return {name + "_shift": after[key] - before[key] for name, key in (
        ("spatial_ms", "side_to_mid_db"), ("spatial_corr", "lr_correlation"), ("spatial_ild", "ild_db"),
        ("hf", "hf_3800_7500_db"), ("rms", "rms_dbfs"), ("centroid", "spectral_centroid_hz"))}


def _balance_pair(drafts, category, marks):
    audio = [draft["audio"] for draft in drafts]
    if category in {"PROP", "DOOR"}:
        at = marks.get("declared_change_s", [marks["anchor"]] * 2)
        # Cover both the local cue and the following acoustic consequence.
        audio = match_window(audio, [time - .67 for time in at], .59, color=True, space=True)
        audio = match_window(audio, [time + .12 for time in at], .60, color=True, space=True)
        for offset, width in ((-.67, .59), (.12, .60)):
            audio = match_band_fraction(audio, [time + offset for time in at], width, (3800, 7500), field_size=2048)
    elif category == "BG":
        at = marks["hangup"]
        if all("engine" in draft["balance_layers"] for draft in drafts):
            candidates = []
            for draft in drafts:
                (left, end), engine = draft["balance_layers"]["engine"]
                proposals = []
                for steps in (0., -1.5, 1.5, -3., 3., 4.5):
                    proposal = draft["audio"].copy()
                    proposal[left:end] += engine * (10**(steps / 20) - 1)
                    t, track = f0_track(region(proposal, (at + .30, at + 1.65)), SR)
                    voiced = float(np.mean(np.isfinite(track)))
                    proposals.append((proposal, voiced, steps))
                candidates.append(proposals)
            _, i, j = min((abs(a[1] - b[1]) + .004 * (abs(a[2]) + abs(b[2])), i, j)
                          for i, a in enumerate(candidates[0]) for j, b in enumerate(candidates[1]))
            audio = [candidates[0][i][0], candidates[1][j][0]]
        audio = match_window(audio, [at + .30] * 2, 1.35, color=True, envelope=True, band=(230, 3300))
        audio = match_band_fraction(audio, [at + .30] * 2, 1.35, (230, 3300), field_size=1024, statistic=np.median)
        audio = match_window(audio, [at - 1.65] * 2, 1.35, level=True)
    elif category == "PAUSE":
        busy = marks["busy_end"]
        for onset in (.26, 2.86):
            audio = match_window(audio, [busy + onset] * 2, 1.39, color=True, envelope="pulses", band=(230, 3300))
            audio = match_band_fraction(audio, [busy + onset] * 2, 1.39, (230, 3300),
                                        field_size=1024, statistic=np.median)
    elif category == "TAIL":
        offsets = marks["mask_onsets"]
        audio = match_window(audio, [time - .35 for time in offsets], .15, pad_s=.018)
        audio = match_window(audio, [time - .15 for time in offsets], .15, pad_s=.015)
    common_gain = min(-22. - float(np.mean([integrated_loudness(item) for item in audio])),
                      -1.6 - max(true_peak(item) for item in audio))
    return [item * 10**(common_gain / 20) for item in audio]


def _paired_metrics(pairs, name):
    values = np.array([[case["pass"][name], case["defect"][name]] for case in pairs])
    pos, neg = values[:, 1], values[:, 0]
    ranks = ((pos[:, None] > neg).astype(float) + .5 * (pos[:, None] == neg))
    auc, delta = float(ranks.mean()), pos - neg
    rng = np.random.default_rng(7191)
    index = rng.integers(len(values), size=(1200, len(values)))
    replicates = ranks[index[:, :, None], index[:, None, :]].mean(axis=(1, 2))
    absolute = np.maximum(replicates, 1 - replicates)
    return {"pairs": len(pairs), "n": 2 * len(pairs), "auc": auc, "auc_direction_free": max(auc, 1 - auc),
            "auc_direction_free_95_paired_bootstrap": np.quantile(absolute, [.025, .975]).tolist(),
            "mean_defect_minus_pass": float(np.mean(delta)), "median_defect_minus_pass": float(np.median(delta)),
            "delta_95_paired_bootstrap": np.quantile(delta[index].mean(axis=1), [.025, .975]).tolist(),
            "paired_deltas": delta.tolist()}


def _fit_mfcc(rows):
    features = np.array([voice["mfcc"] for pair in rows for voice in (pair["pass"], pair["defect"])]).reshape(-1, 12)
    normalized = (features - features.mean(axis=0)) / np.maximum(features.std(axis=0), 1e-12)
    _, _, principal = np.linalg.svd(normalized, full_matrices=False)
    mean, std = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-12)
    start = normalized @ principal[0]
    centroids = normalized[[np.argmin(start), np.argmax(start)]]
    for _ in range(15):
        membership = np.argmin(np.sum((normalized[:, None] - centroids) ** 2, axis=2), axis=1)
        centroids = np.array([normalized[membership == key].mean(axis=0) if np.any(membership == key) else centroids[key]
                              for key in (0, 1)])
    direction = centroids[1] - centroids[0]
    return mean, std, direction


def _add_mfcc(rows, fit):
    mean, std, direction = fit
    for pair in rows:
        for key in ("pass", "defect"):
            item = pair[key]
            scores = ((np.array(item["mfcc"]) - mean) / std) @ direction
            item["mfcc_speaker_cluster_bus"] = float(np.diff(scores)[0] * item["hf_delta"])


def _residual_signature(first, second, fit):
    start = round(fit["left_s"] * SR)
    length = round(fit["window_s"] * SR)
    reference = first[start:start + length].mean(axis=1)
    other = second.mean(axis=1)
    ratio = fit["stretch_ratio"]
    if ratio != 1.:
        other = signal.resample_poly(other, round(ratio * 50), 50)
    offset = round(fit["right_s"] * SR * ratio) + fit["fractional_lag_samples"]
    aligned = np.interp(offset + np.arange(len(reference)), np.arange(len(other)), other)
    residual = reference - fit["gain"] * aligned
    freq, power = signal.welch(residual, fs=SR, nperseg=2048)
    total = max(float(power.sum()), 1e-15)
    band_edges = (0, 170, 475, 1250, 3400, 7500, 16000, SR // 2 + 1)
    bands = [10 * np.log10(max(float(power[(freq >= low) & (freq < high)].sum()) / total, 1e-12))
             for low, high in zip(band_edges, band_edges[1:])]
    _, pitch = f0_track(residual, SR)
    return [*bands, float(np.mean(np.isfinite(pitch))), fit["residual_depth_db"]]


def _corpus(sources, out, held_out):
    out = Path(out)
    speeches = _speech_banks(sources.assets)
    groups = {split: defaultdict(list) for split in SPLITS if held_out or split == "dev"}
    split_keys = defaultdict(set)
    for split, categories in groups.items():
        bed_bank = _bed_ranges(sources, BANKS[split], PAIR_SECONDS[split])
        subsets = sorted((row for row in speeches[split] if .75 <= np.diff(row["excerpt_native_samples"])[0] /
                          row["native_sr"] <= 4.65), key=lambda row: row["asset_id"])
        if len(subsets) < PAIR_COUNT:
            raise ValueError(f"Insufficient curated original speech recordings in {split}")
        for category in CATEGORIES:
            print(f"Running {split} {category}, {PAIR_COUNT} pairs", flush=True)
            weather, dialogue = bed_bank, subsets
            preseed = SPLITS[split] + CATEGORIES.index(category)
            if split == "held_out" and category == "TAIL":
                weather = _bed_ranges(sources, {"bed": BANKS[split]["tail_bed"]}, PAIR_SECONDS[split])
                dialogue = _tail_holdout_dialogue(sources)
                preseed = TAIL_HOLDOUT_SEED
            order = np.random.default_rng(preseed).permutation(len(weather))
            decoded = []
            for i in range(PAIR_COUNT):
                plans = _render_pair(sources, split, category, i, weather[order[i]], dialogue)
                marks = plans[-1]
                row = {"id": plans[0]["id"], "anchors": marks, "members": {}}
                samples = {}
                drafts = [render(sources, plan, diagnostics=False) for plan in plans[:2]]
                mixed = _balance_pair(drafts, category, marks)
                for polarity, (draft, rendered) in enumerate(zip(drafts, mixed)):
                    kind = ("pass", "defect")[polarity]
                    target = out / split / category / f"{i:02d}_{kind}.wav"
                    write_pcm24(target, rendered)
                    final = decode(target)[0]
                    row[kind] = _features(category, final, marks, polarity)
                    row["members"][kind] = {"path": target.relative_to(out).as_posix(), "sha256": file_hash(target),
                                            "pcm_sha256": pcm_hash(final), "uses": draft["uses"]}
                    samples[kind] = final
                    for use in draft["uses"]:
                        asset = sources.assets[use["asset_id"]]
                        split_keys[split].add(("original", asset["original_sha256"]))
                        if "sentence_id" in asset:
                            split_keys[split].add(("text", asset["sentence_id"]))
                        if use["rir_id"]:
                            split_keys[split].add(("rir", sources.assets[use["rir_id"]]["original_sha256"]))
                decoded.append(samples)
                categories[category].append(row)
            # Compare each polarity against the same two independently rendered, non-mate references.
            if category == "TAIL":
                _unique_mix_uses([use for row in categories[category] for side in row["members"].values()
                                  for use in side["uses"]], sources.assets)
            for i, row in enumerate(categories[category]):
                refs = decoded[(i + 5) % PAIR_COUNT]
                for polarity in ("pass", "defect"):
                    audio = decoded[i][polarity]
                    probes = [cross_file_diff(audio, ref, stretch=False) for ref in refs.values()]
                    row[polarity]["cancellation_residual"] = min(item["residual_depth_db"] for item in probes)
                    row[polarity]["cancellation_similarity"] = max(item["peak_correlation"] for item in probes)
                    if split == "dev" and polarity == "defect":
                        fit, reference = min(zip(probes, refs.values()), key=lambda pair: pair[0]["residual_depth_db"])
                        row["residual_training_signature"] = _residual_signature(audio, reference, fit)
    for left, right in combinations(groups, 2):
        if split_keys[left] & split_keys[right]:
            raise ValueError("An original recording, room response or transcript appears in both splits")
    mfcc_fit = _fit_mfcc(groups["dev"]["ROUTE"])
    for bank in groups.values():
        _add_mfcc(bank["ROUTE"], mfcc_fit)
    return groups


def _residual_predict(pairs, truth, audio, dev):
    training = np.array([[row["residual_training_signature"] for row in dev[category]] for category in CATEGORIES])
    scales = np.maximum(training.std(axis=(0, 1)), 1e-9)
    centroids = training.mean(axis=1) / scales
    facts = {k: [fact for row in [truth["mixes"][k]] for fact in row["facts"] if fact["verdict"] != "OK"]
             for k in truth["mixes"]}
    facts["scene_01"] = truth["events"]
    facts["scene_02"] = [fact for row in truth["windows"].values() for fact in row["facts"] if fact["verdict"] != "OK"]
    loc_hits, class_hits, joint_hits, trials = 0, 0, 0, 0
    for adapter in pairs:
        first, second = adapter["pair"]
        at = adapter["residual_peak_s"]
        if not facts[first]:
            continue
        features = np.array(_residual_signature(audio[first], audio[second], adapter)) / scales
        prediction = CATEGORIES[int(np.argmin(np.sum((centroids - features) ** 2, axis=1)))]
        guess = {"file_id": first, "span_ms": [max(0, round((at - .23) * 1000)), round((at + .27) * 1000)]}
        located = [fact for fact in facts[first] if position_match(guess, fact)]
        trials += 1
        loc_hits += bool(located)
        class_hits += any(fact["category"] == prediction for fact in facts[first])
        joint_hits += any(fact["category"] == prediction for fact in located)
        adapter["residual_predicted_category"] = prediction
        adapter["residual_matches_any_fault_anchor"] = bool(located)
    return {"method": "Top residual peak plus nearest category centroid on residual spectrum, voicing and depth. "
                      "Centroids fitted only on development defect residuals. Final labels used only for scoring.",
            "location_hits": loc_hits, "location_trials": trials, "class_hits": class_hits, "class_trials": trials,
            "joint_hits": joint_hits, "joint_trials": trials}


def verify_counterfactuals(task_dir, out, *, all_pairs, held_out):
    task = Path(task_dir)
    stage0 = read_json(task / "private/stage0.json")
    truth = read_json(task / "private/ground_truth.json")
    sources = Sources(read_json(task / "private/source_lock.json"))
    if all_pairs:
        print("Auditing the 28 final WAV combinations", flush=True)
        audio = {key: decode(task / "input/audio" / f"{key}.wav")[0] for key in FILE_SECONDS}
        pairs = all_file_pairs(audio)
    else:
        pairs = []
    corpus = _corpus(sources, Path(out).parent / "counterfactual_audio", held_out)
    residual = _residual_predict(pairs, truth, audio, corpus["dev"]) if pairs else {}
    statistics = {split: {category: {name: _paired_metrics(rows, name) for name in COUNTERFACTUAL_PROBES[category]}
                          for category, rows in categories.items()} for split, categories in corpus.items()}
    failures = [{"category": category, "probe": name, "auc_direction_free": row["auc_direction_free"]}
                for category, probes in statistics.get("held_out", {}).items() for name, row in probes.items()
                if row["auc_direction_free"] > COUNTERFACTUAL_AUC_LIMIT]
    result = {"schema_version": 1, "task_sha256": stage0["task_sha256"], "pair_count": len(pairs),
              "public_max_similarity": max((row["peak_correlation"] for row in pairs), default=None),
              "public_deepest_refined_residual_db": min((row["residual_depth_db"] for row in pairs), default=None),
              "cross_file_residual_prediction": residual, "pairs": pairs, "sets": corpus,
              "probe_limit": COUNTERFACTUAL_AUC_LIMIT,
              "split_rule": "No original recording hash, FLEURS sentence ID or RIR recording crosses the split.",
              "balance": {"method": "pair-level shared target gain, bounded EQ and envelope shaping on real sources",
                          "recipe_revision": 8, "preregistered_seeds": SPLITS | {"tail_held_out": TAIL_HOLDOUT_SEED}},
              "probes": statistics, "failures": failures,
              "status": "FAIL" if failures else "PASS" if all_pairs and held_out else "INCOMPLETE"}
    write_json(out, result)
    write_json(task / "private/reports/verify_counterfactuals.json", result)
    return result
