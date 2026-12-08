"""Build private, independent RainCall audition pairs and their evidence."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf

from .attacks.features import pause_features
from .attacks.probes import all_file_pairs, f0_hf, hangup_energy, region, voicing_gap, window_metrics
from .audio_ops import (
    SR, OCTAVE_CENTERS, db_power, decode, fade, f0_track, filter_audio, integrated_loudness,
    inspect_file, ltas, normalize_mix, pan_mono, pcm_hash, prepare_impulse, read_excerpt, resample, rms, scale_rms, spectral_shape,
    stereo, true_peak, voice_route, write_pcm24,
)
from .schemas import atomic_bytes, file_hash, read_json, validate_uses, write_json
from .u2_spec import (
    CATEGORIES, LUFS_TARGET, LUFS_TOLERANCE, MAX_DBTP, MAX_OCTAVE_DELTA_DB, PACKAGE_ROOT,
    PILOT_FRAMES, PILOT_SECONDS,
)

RECIPE = Path(__file__).with_name("pilot_recipe.json")
_BLIND = {
    "PROP": "接听者复听留言后到门边取随身物品。判断取走的是钥匙还是桌上的杯子，另找一次合法的杯碰。",
    "ROUTE": "留言者负责播报天气或道路状况，接听者按留言复核行动。先判断两句话的职责，再指出声路透视是否接反。",
    "TAIL": "先在终混中盲写最后一个辨义词，再比较撞响和词尾的时序。",
    "DOOR": "判断雨街透视随门扇开启还是随门闩、室内步等其它动作提前发生。",
    "PAUSE": "听出电话提示结束后的留白，再辨别钟表与心跳各自先出现在哪里。",
    "BG": "远端留言背后有公共场所的播报或人群声。卧室里没有这股声源。挂断后可有室内走动和窗外雨街车声。判断挂断后仍在的是哪条声流。",
}


def _bed_allotments(assets, uses):
    free = []
    for asset in assets.values():
        if "rain_bed" not in asset["slots"]:
            continue
        identifier = asset["asset_id"]
        rate = asset["native_sr"]
        padding = round(.35 * rate)
        used = sorted(use["source_sample_range"] for use in uses if use["asset_id"] == identifier)
        start = padding
        for left, right in [*used, (asset["frames"], asset["frames"])]:
            if left - start > padding:
                free.append([identifier, rate, start, left - padding])
            start = max(start, right + padding)
    allotments = []
    for seconds in [48, 48, 12, 12, 12, 12, 12, 12]:
        fitting = [span for span in free if span[3] - span[2] >= span[1] * seconds]
        if not fitting:
            continue
        identifier, rate, start, stop = min(fitting, key=lambda span: (span[3] - span[2]) / span[1])
        end = start + seconds * rate
        slot = [identifier, rate, start, stop]
        free.remove(slot)
        if stop > end:
            free.append([identifier, rate, end + round(.35 * rate), stop])
        allotments.append({"asset_id": identifier, "native_sr": rate,
                           "source_sample_range": [start, end], "duration_s": seconds})
    return {"allocated_seconds": sum(slot["duration_s"] for slot in allotments),
            "slots": allotments, "all_eight_reserved": len(allotments) == 8}


def reserve_beds(assets, uses):
    """Prefer intervals unused in listening drafts; always keep the eight slots disjoint."""
    fresh = _bed_allotments(assets, uses)
    if fresh["all_eight_reserved"]:
        return dict(fresh, excludes_pilot_ranges=True)
    available = _bed_allotments(assets, [])
    return dict(available, excludes_pilot_ranges=False,
                unused_after_pilot_seconds=fresh["allocated_seconds"])


class Sources:
    def __init__(self, lock):
        from .schemas import resolve_inside
        self.root = resolve_inside(PACKAGE_ROOT, lock["source_root"])
        self.assets = {row["asset_id"]: row for row in lock["assets"]}
        self.cache = {}
        self.impulses = {}
        self.verified = set()

    def audio(self, identifier):
        if identifier not in self.cache:
            asset = self.assets[identifier]
            if (cached := asset.get("decoded_cache")):
                from .schemas import resolve_inside
                file = resolve_inside(self.root, cached["path"])
                data, rate = np.load(file, mmap_mode="r", allow_pickle=False), asset["native_sr"]
            else:
                data, rate = decode(self.root / asset["original_path"])
            if pcm_hash(data) != asset["decoded_pcm_sha256"]:
                raise ValueError(f"Locked PCM changed: {identifier}")
            self.cache[identifier] = data, rate
        return self.cache[identifier]

    def impulse(self, identifier):
        if identifier not in self.impulses:
            data, rate = self.audio(identifier)
            self.impulses[identifier] = prepare_impulse(data, rate)
        return self.impulses[identifier]

    def segment(self, spec, duration=None):
        identifier = spec["asset"]
        asset = self.assets[identifier]
        rate, count = asset["native_sr"], asset["frames"]
        if "samples" in spec:
            start, end = spec["samples"]
        elif self.assets[identifier]["recording_kind"] == "dialogue":
            start, end = self.assets[identifier]["excerpt_native_samples"]
        else:
            start = round(spec.get("from", 0.) * rate)
            end = start + round((duration or spec["seconds"]) * rate)
        if not 0 <= start < end <= count:
            raise ValueError(f"Source range outside {identifier}: {start}:{end} of {count}")
        if count <= 90 * rate or asset.get("decoded_cache"):
            native = self.audio(identifier)[0][start:end]
        else:
            path = self.root / asset["original_path"]
            if identifier not in self.verified:
                if inspect_file(path)[-1] != asset["decoded_pcm_sha256"]:
                    raise ValueError(f"Locked PCM changed: {identifier}")
                self.verified.add(identifier)
            native = read_excerpt(path, start, end)
        wave = resample(native, rate)
        if duration:
            wave = wave[:round(duration * SR)]
        return wave, [start, end]


def frames(time):
    return round(time * SR)


def _transition(start, duration, length=PILOT_FRAMES):
    phase = np.clip((np.arange(length) - frames(start)) / max(1, frames(duration)), 0., 1.)
    return (np.sin(np.pi * phase / 2) ** 2)[:, None]


def _center_width(audio, side_gain):
    mid = audio.mean(axis=1)
    side = (audio[:, 0] - audio[:, 1]) * .5 * side_gain
    return np.column_stack((mid + side, mid - side))


def _match_bed_width(audio, side_to_mid):
    mid = audio.mean(axis=1)
    side = (audio[:, 0] - audio[:, 1]) * .5
    width = np.clip(rms(mid) * 10 ** (side_to_mid / 20) / max(rms(side), 1e-12), .035, 1.25)
    return _center_width(audio, width)


def _shape_bed(audio, opened_at, *, inside_db=-37.7, closes_at=None):
    outside = filter_audio(stereo(audio), 55, "highpass")
    outside = scale_rms(_match_bed_width(outside, -12), -34)
    inside = filter_audio(outside, 1500, "lowpass")
    inside = scale_rms(_match_bed_width(inside, -20), inside_db)
    if opened_at is None:
        return inside
    change = _transition(opened_at, .50, len(outside))
    if closes_at is not None:
        change = change * (1 - _transition(closes_at, .58, len(outside)))
    return inside * (1 - change) + outside * change


def _shape_event(audio, event):
    fx = event.get("style", "foley")
    if fx in ("remote_crowd", "local_crowd"):
        audio = filter_audio(stereo(audio), (320, 3650) if fx == "remote_crowd" else (150, 4050), "bandpass")
        width = .20 if fx == "remote_crowd" else .48
        audio = _center_width(audio, width)
        if audio.shape[1] == 2 and np.array_equal(audio[:, 0], audio[:, 1]):
            angle = event.get("pan", -.14 if fx == "remote_crowd" else .18)
            audio = pan_mono(audio[:, 0], angle)
    elif fx == "driveby":
        audio = filter_audio(audio, (event.get("highpass", 65), 6300), "bandpass")
        extent = event.get("width", .55)
        audio = pan_mono(audio.mean(axis=1), np.linspace(-extent, extent, len(audio)))
    elif fx in ("clock", "heart"):
        audio = filter_audio(audio, (58, 1800), "bandpass")
        audio = pan_mono(audio.mean(axis=1), event.get("pan", 0.))
    elif fx == "recorded_music":
        audio = filter_audio(stereo(audio), event.get("highpass", 95), "highpass")
    else:
        audio = filter_audio(audio, event.get("highpass", 45), "highpass")
        audio = pan_mono(audio.mean(axis=1), event.get("pan", 0.))
    if "lowpass" in event:
        audio = filter_audio(audio, event["lowpass"], "lowpass")
    if event.get("sustain_db"):
        from .mix_balance import lift_quiet_sections
        audio = lift_quiet_sections(audio, event["sustain_db"])
    audio = fade(scale_rms(audio, event["level"]), event.get("fade_in", .018), event.get("fade_out", .09))
    if "peak_db" in event:
        threshold = float(10 ** (event["peak_db"] / 20))
        audio = threshold * np.tanh(audio / threshold)
    return audio


def _add(track, layer, at):
    begin = frames(at)
    end = begin + len(layer)
    if not 0 <= begin < end <= len(track):
        raise ValueError(f"Layer exceeds final mix at {at:.3f}: {end / SR:.3f}s")
    track[begin:end] += stereo(layer)
    return [begin, end]


def _use(spec, src, out, scene, recipe, rir=None):
    return {"asset_id": spec["asset"], "source_sample_range": src,
            "output_id": scene["id"], "output_sample_range_48k": out,
            "role": spec.get("role"), "bus": spec.get("bus", spec.get("style")), "rir_id": rir,
            "processing_recipe_id": recipe, "seed": scene["seed"],
            "evidence_ids": [f"{scene['id']}:{spec.get('role', recipe)}"]}


def render(sources, scene, *, diagnostics=True):
    seconds = scene.get("seconds", PILOT_SECONDS)
    audio = np.zeros((frames(seconds), 2))
    equal = np.zeros_like(audio) if diagnostics and scene.get("category") == "ROUTE" else None
    dry = np.zeros_like(audio) if diagnostics and scene.get("category") == "TAIL" else None
    uses, turns, events, balance_layers = [], [], [], {}
    bed = scene["bed"]
    data, excerpt = sources.segment(bed, seconds)
    room = _shape_bed(data, scene.get("rain_opens_at"), inside_db=bed.get("level", -37.7),
                      closes_at=scene.get("rain_closes_at"))
    bed_span = _add(audio, fade(room, .06, .1), 0.)
    uses.append(_use(bed, excerpt, bed_span, scene, "rain_perspective_v1"))
    if equal is not None:
        equal[:] = audio
    stem_ranges = {}
    for order, turn in enumerate(scene["turns"], 1):
        voice, excerpt = sources.segment(turn)
        if turn.get("release_lift_db"):
            from .mix_balance import lift_quiet_sections
            voice = lift_quiet_sections(voice, turn["release_lift_db"])
        voice = fade(voice, .012, .028)
        impulse = sources.impulse(turn["rir"])
        output = voice_route(voice, impulse, turn["bus"], turn.get("pan", 0.),
                             color=turn.get("color_hz", 0.))
        output = scale_rms(output, turn.get("level", -25.5))
        if rms(output) > 0:
            # A broad, gentle peak curve keeps plosives from setting the entire render gain.
            output = .32 * np.tanh(output / .32)
        duck_at = turn.get("collision_duck_at_s")
        if duck_at is not None:
            from .mix_balance import collision_duck
            output = collision_duck(output, duck_at - turn["at"])
        begin, end = _add(audio, output, turn["at"])
        source = sources.assets[turn["asset"]]
        active_end = begin + len(voice)
        output_window = [begin / SR, active_end / SR]
        if excerpt != source["excerpt_native_samples"]:
            raise ValueError(f"Dialogue cut must match its locked transcript: {turn['asset']}")
        turns.append({"asset_id": turn["asset"], "voice": source["voice_group"], "role": turn["role"],
                      "turn_order": order, "bus": turn["bus"], "selected_text": source["selected_text"],
                      "span_s": output_window, "room_response": turn["rir"],
                      **({"release_lift_db": turn["release_lift_db"]} if turn.get("release_lift_db") else {})})
        recipe = "voice_route_collision_duck_v1" if duck_at is not None else "voice_route_v1"
        uses.append(_use(turn, excerpt, [begin, end], scene, recipe, turn["rir"]))
        if equal is not None:
            fir = sources.impulse(scene["equal_bandwidth_rir"])
            neutral = voice_route(voice, fir, "local", equal=True)
            _add(equal, scale_rms(neutral, turn.get("level", -25.5)), turn["at"])
        if dry is not None:
            _add(dry, scale_rms(voice, turn.get("level", -25.5)), turn["at"])
        stem_ranges[turn["role"]] = (turn["at"], voice)
    for event in scene["events"]:
        sound, src = sources.segment(event)
        shaped = _shape_event(sound, event)
        if "ends_at" in event:
            shaped = fade(shaped[:frames(event["ends_at"] - event["at"])], 0., .031)
        out = _add(audio, shaped, event["at"])
        style = event.get("style", "foley")
        recipe = f"{style}_sustain_v1" if event.get("sustain_db") else f"{style}_v1"
        uses.append(_use(event, src, out, scene, recipe))
        events.append({"asset_id": event["asset"], "role": event["role"], "span_s": [i / SR for i in out],
                       "metrics_before_mix": window_metrics(shaped, (0., len(shaped) / SR))})
        if event.get("balance_gain"):
            balance_layers[event["role"]] = out, shaped
    return {"audio": fade(audio, .023, .12), "equal": equal, "dry": dry, "uses": uses,
            "turns": turns, "events": events, "stems": stem_ranges, "balance_layers": balance_layers}


def _polished(audio):
    try:
        return normalize_mix(audio, LUFS_TARGET, MAX_DBTP)
    except ValueError:
        adjusted = audio * 10 ** ((LUFS_TARGET - integrated_loudness(audio)) / 20)
        for knee in (.45, .35, .28):
            smoothed = knee * np.tanh(adjusted / knee)
            try:
                return normalize_mix(smoothed, LUFS_TARGET, MAX_DBTP)
            except ValueError:
                continue
        raise ValueError("Peak and loudness targets cannot be met with the approved programme gain")


def _balance_ltas(drafts):
    originals = [np.array(list(ltas(draft).values())) for draft in drafts]
    target = np.median(originals, axis=0)
    result, corrections = [], []
    for draft, start in zip(drafts, originals):
        adjustment = np.zeros(len(OCTAVE_CENTERS))
        current = start
        output = draft
        for _ in range(9):
            error = target - current
            if np.max(np.abs(error)) <= .83:
                break
            adjustment = np.clip(adjustment + error * .80, -15., 15.)
            output = spectral_shape(draft, adjustment, OCTAVE_CENTERS)
            current = np.array(list(ltas(output).values()))
        result.append(_polished(output))
        corrections.append(adjustment.tolist())
    return result, corrections


def _unique_mix_uses(uses, index):
    by_asset = defaultdict(list)
    for row in uses:
        by_asset[index[row["asset_id"]]["decoded_pcm_sha256"]].append(row)
    for rows in by_asset.values():
        for first, second in combinations(rows, 2):
            a, b = first["source_sample_range"]
            c, d = second["source_sample_range"]
            if first["output_id"] != second["output_id"] and max(a, c) < min(b, d):
                raise ValueError(f"Overlapping source PCM in {first['output_id']} and {second['output_id']}, "
                                 f"asset {first['asset_id']}")


def _format(path):
    audio, rate = decode(path)
    info = sf.info(path)
    with Path(path).open("rb") as stream:
        header = stream.read(44)
    if (rate, info.subtype, audio.shape, header[12:16], header[36:40], Path(path).stat().st_size) != (
            SR, "PCM_24", (PILOT_FRAMES, 2), b"fmt ", b"data", 44 + 6 * PILOT_FRAMES):
        raise ValueError(f"Output does not match the frozen PCM WAV contract: {path}")
    return audio


def _measure(path, audio, scene, draft, eq_db):
    spans = dict(scene["windows"])
    turn_spans = [turn["span_s"] for turn in draft["turns"]]
    f0_joint = f0_hf(audio, turn_spans) if len(turn_spans) == 2 else None
    masked = voicing_gap(audio, scene["mask_onset"]) if "mask_onset" in scene else None
    if masked and "mask_role" in scene:
        at, dry = draft["stems"][scene["mask_role"]]
        time, pitch = f0_track(dry, SR)
        voice_times = time[np.isfinite(pitch)] + at
        masked["dry_last_voiced_s"] = float(voice_times[-1]) if len(voice_times) else None
        masked["dry_voiced_overlap_s"] = .01 * int(np.count_nonzero(
            (voice_times >= scene["mask_onset"]) & (voice_times < scene["mask_onset"] + .26)))
    return {"file": path.name, "id": scene["id"], "category": scene["category"], "polarity": scene["polarity"],
            "duration_s": len(audio) / SR, "lufs_i": integrated_loudness(audio), "dbtp_4x": true_peak(audio),
            "sha256": file_hash(path), "decoded_pcm_sha256": pcm_hash(audio),
            "ltas_relative_total_db": ltas(audio), "eq_octave_gain_db": dict(zip(map(str, OCTAVE_CENTERS), eq_db)),
            "whole_mix": window_metrics(audio, (0., PILOT_SECONDS)),
            "windows": {key: {"span_s": span, **window_metrics(audio, span)} for key, span in spans.items()},
            "F0xHF": f0_joint, "voicing_gap": masked,
            "hangup_energy_mod": hangup_energy(audio, scene["hangup"]) if "hangup" in scene else None,
            "pause_features": pause_features(audio, scene["anchor"]["effective_busy_end_s"])
            if scene["category"] == "PAUSE" and "effective_busy_end_s" in scene["anchor"] else None,
            "events": draft["events"], "turns": draft["turns"], "anchor": scene["anchor"]}


def _write_audition(out, scene, draft, audio):
    directory = out / "diagnostics"
    identifier, category = scene["id"], scene["category"]
    window = scene.get("diagnostic_span")
    if category == "ROUTE":
        name = directory / f"{identifier}_equal_bandwidth.wav"
        write_pcm24(name, _polished(draft["equal"]))
        return {name.name: {"source_file": f"{identifier}.wav", "span_s": [0, PILOT_SECONDS],
                            "same_eq_same_room_same_pan": True}}
    if category == "TAIL":
        dry = directory / f"{identifier}_dry_dialogue.wav"
        final = directory / f"{identifier}_final_tail.wav"
        write_pcm24(dry, _polished(draft["dry"]))
        write_pcm24(final, region(audio, window))
        return {dry.name: {"source_file": f"{identifier}.wav", "span_s": [0, PILOT_SECONDS]},
                final.name: {"source_file": f"{identifier}.wav", "span_s": window}}
    if category == "BG":
        excerpt = directory / f"{identifier}_continuous_across_hangup.wav"
        write_pcm24(excerpt, region(audio, window))
        return {excerpt.name: {"source_file": f"{identifier}.wav", "span_s": window,
                               "hangup_file_s": scene["hangup"]}}
    return {}


def _pairs(rows):
    medians = np.median([list(row["ltas_relative_total_db"].values()) for row in rows], axis=0)
    output = {}
    for category in CATEGORIES:
        pair = [row for row in rows if row["category"] == category]
        difference = list(pair[0]["ltas_relative_total_db"].values())
        difference = np.abs(np.array(difference) - list(pair[1]["ltas_relative_total_db"].values()))
        output[category] = {
            "files": [row["file"] for row in pair],
            "lufs_i_delta": abs(pair[0]["lufs_i"] - pair[1]["lufs_i"]),
            "true_peak_delta_db": abs(pair[0]["dbtp_4x"] - pair[1]["dbtp_4x"]),
            "ltas_pair_abs_delta_db": dict(zip(map(str, OCTAVE_CENTERS), difference.tolist())),
            "max_ltas_pair_delta_db": float(max(difference)),
            "target_rms_delta_db": abs(pair[0]["windows"]["target"]["rms_dbfs"] -
                                       pair[1]["windows"]["target"]["rms_dbfs"]),
            "target_side_to_mid_delta_db": abs(pair[0]["windows"]["target"]["side_to_mid_db"] -
                                               pair[1]["windows"]["target"]["side_to_mid_db"]),
        }
    deviations = {row["id"]: float(max(np.abs(np.asarray(list(row["ltas_relative_total_db"].values())) - medians)))
                  for row in rows}
    return output, deviations


def _write_scripts(out, rows, voices):
    blind = ["# RainCall 六类盲试听审", "", "每一类的 A/B 都是独立的 12 秒试听。试听时只看本页并记录选择、听到的动作和时间。", ""]
    for index, category in enumerate(CATEGORIES, 1):
        files = [row["file"] for row in rows if row["category"] == category]
        blind.extend([f"## {index} · {category}", "", _BLIND[category], "",
                      " · ".join(f"[{path}]({path})" for path in files), ""])
    blind.extend(["ROUTE 等带宽、TAIL 裸对白与尾词片段、BG 连续试听均在 diagnostics/。先交盲听表，再打开这些证据。", ""])
    atomic_bytes(out / "listen_blind.md", "\n".join(blind).encode("utf-8"))
    lines = ["# 台词取证表", "", "试听后再核对。本表标注工程声线分组，FLEURS 未提供稳定 speaker ID。", "",
             "| 文件 | 角色／声路 | 声线 | 字幕 | 素材 |", "|---|---|---|---|---|"]
    for row in rows:
        for item in row["turns"]:
            lines.append(f"| {row['file']} | {item['role']}／{item['bus']} | {item['voice']} | "
                         f"{item['selected_text']} | {item['asset_id']} |")
    lines += ["", "## 合并后的干声有声帧 F0", ""]
    for voice, stats in voices["groups"].items():
        lines.append(f"- {voice}，{stats['takes']} 条，Q25 / 中位 / Q75 为 "
                     f"{stats['q25_hz']:.2f} / {stats['median_hz']:.2f} / {stats['q75_hz']:.2f} Hz。")
    atomic_bytes(out / "selected_dialogues.md", ("\n".join(lines) + "\n").encode("utf-8"))


def build_pilot(lock_path, out, *, seconds=12, all_six=True, recipe=RECIPE):
    if seconds != PILOT_SECONDS or not all_six:
        raise ValueError("Milestone 1 requires --seconds 12 --all-six")
    lock_path, out = Path(lock_path), Path(out)
    lock = read_json(lock_path)
    sources = Sources(lock)
    plan = read_json(recipe)
    scenes = plan["scenes"]
    for intent in CATEGORIES:
        if sorted(row["polarity"] for row in scenes if row["category"] == intent) != ["defect", "pass"]:
            raise ValueError(f"Expected one independent pass/defect pair for {intent}")
    if len(scenes) != 12 or len({row["id"] for row in scenes}) != len(scenes):
        raise ValueError("Pilot recipe requires 12 unique output IDs")
    drafts = []
    for scene in scenes:
        print(f"Rendering {scene['id']}", flush=True)
        drafts.append(render(sources, scene))
    uses = [use for draft in drafts for use in draft["uses"]]
    validate_uses(lock["assets"], uses)
    _unique_mix_uses(uses, sources.assets)
    balanced, equalization = _balance_ltas([draft["audio"] for draft in drafts])
    from .mix_balance import match_window
    for category in ("BG", "PAUSE", "TAIL"):
        indices = [i for i, scene in enumerate(scenes) if scene["category"] == category]
        clips = [balanced[i] for i in indices]
        group = [scenes[i] for i in indices]
        if category == "BG":
            at = [item["hangup"] for item in group]
            clips = match_window(clips, [x - 1.65 for x in at], 1.35)
            clips = match_window(clips, [x + .30 for x in at], 1.35, color=True, envelope=True, band=(230, 3300))
        elif category == "PAUSE" and all("effective_busy_end_s" in item["anchor"] for item in group):
            at = [item["anchor"]["effective_busy_end_s"] for item in group]
            for offset in (.26, 2.86):
                clips = match_window(clips, [x + offset for x in at], 1.39, color=True,
                                     envelope="pulses", band=(230, 3300))
        elif category == "TAIL":
            at = [item["mask_onset"] for item in group]
            clips = match_window(clips, [x - .35 for x in at], .15, pad_s=.018)
            clips = match_window(clips, [x - .15 for x in at], .15, pad_s=.015)
        for idx, audio in zip(indices, clips):
            balanced[idx] = _polished(audio)
    metrics, decoded, diagnostics = [], {}, {}
    for scene, draft, audio, eq_db in zip(scenes, drafts, balanced, equalization):
        identifier = scene["id"]
        path = out / (identifier + ".wav")
        write_pcm24(path, audio)
        final = _format(path)
        metrics.append(_measure(path, final, scene, draft, eq_db))
        decoded[identifier] = final
        diagnostics.update(_write_audition(out, scene, draft, final))
    pairs, deviations = _pairs(metrics)
    for row in metrics:
        row["ltas_max_distance_to_group_median_db"] = deviations[row["id"]]
        row["format_and_balance_pass"] = (abs(row["lufs_i"] - LUFS_TARGET) <= LUFS_TOLERANCE and
                                          row["dbtp_4x"] <= MAX_DBTP and
                                          deviations[row["id"]] <= MAX_OCTAVE_DELTA_DB)
    print("Auditing all 66 file pairs", flush=True)
    matrix_ids = [row["id"] for row in metrics if row["id"].endswith("_A") or row["category"] in {"ROUTE", "BG"}]
    cancellation = all_file_pairs(decoded, matrix_ids)
    future_beds = reserve_beds(sources.assets, uses)
    manifest = {
        "schema_version": 1, "frames": PILOT_FRAMES, "rate": SR, "channels": 2, "subtype": "PCM_24",
        "status": "READY_FOR_LISTENING" if all(row["format_and_balance_pass"] for row in metrics) else
                  "ACOUSTIC_BALANCE_REVIEW",
        "source_acceptance_status": "INCOMPLETE" if (lock["missing_slots"] or
                                                     not future_beds["all_eight_reserved"]) else "PASS",
        "listening_status": "PENDING", "auditions": metrics, "pairs": pairs, "diagnostics": diagnostics,
        "cross_file_checks": {"pair_count": len(cancellation), "eight_file_submatrix_count": 28,
                              "eight_file_submatrix_ids": matrix_ids,
                              "maximum_coarse_correlation": max(row["peak_correlation"] for row in cancellation),
                              "most_negative_refined_residual_db": min(row["residual_depth_db"] for row in cancellation),
                              "pairs": cancellation},
        "source_window_overlap_count": 0, "recipe_sha256": file_hash(recipe),
        "inventory_missing_slots": lock["missing_slots"], "voice_groups": lock["voice_groups"],
        "future_rain_bed_reservations": future_beds,
    }
    existing = [use for use in lock["uses"] if use["output_id"] not in decoded]
    lock["uses"] = existing + uses
    lock["future_rain_bed_reservations"] = future_beds
    write_json(lock_path, lock)
    manifest["source_lock_sha256"] = file_hash(lock_path)
    write_json(out / "pilot_manifest.json", manifest)
    _write_scripts(out, metrics, lock["voice_groups"])
    return manifest


def check_pilot(pilot, listening_results):
    manifest = read_json(Path(pilot) / "pilot_manifest.json")
    if not Path(listening_results).is_file():
        return {"status": "PENDING", "failures": [],
                "source_acceptance_status": manifest["source_acceptance_status"]}
    reviews = read_json(listening_results)["reviews"]
    expected = {row["category"]: row for row in manifest["auditions"] if row["polarity"] == "pass"}
    failures = []
    if len({review["reviewer_id"] for review in reviews}) < 2:
        failures.append("Two independent reviewer IDs are required.")
    for review in reviews:
        for category, row in expected.items():
            item = review["pairs"].get(category, {})
            span = item.get("evidence_span_s")
            valid_span = (isinstance(span, list) and len(span) == 2 and
                          all(isinstance(point, (int, float)) for point in span) and
                          0 <= span[0] < span[1] <= PILOT_SECONDS and .12 <= span[1] - span[0] <= 1.50)
            if item.get("pass_id") != row["id"] or not item.get("reason") or not valid_span:
                failures.append(f"{review['reviewer_id']}: {category} needs correct pass ID and local evidence")
        for criterion in ("route_equal_bandwidth_voice_and_role", "tail_blind_word", "bg_post_hangup_source"):
            if not review.get(criterion):
                failures.append(f"{review['reviewer_id']}: missing {criterion}")
        accepted = expected["TAIL"]["anchor"]["accepted_words"]
        if review.get("tail_blind_word") not in accepted:
            failures.append(f"{review['reviewer_id']}: TAIL blind transcription differs from locked key")
    return {"status": "PASS" if not failures else "REVIEW_REQUIRED", "failures": failures,
            "source_acceptance_status": manifest["source_acceptance_status"]}
