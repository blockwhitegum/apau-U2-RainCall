"""Compile the continuous scenes, freeze private facts, and verify decoded media."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
import shutil
import struct

import numpy as np
import scipy
import soundfile as sf

from .attacks.probes import hangup_energy, voicing_gap, window_metrics
from .audio_ops import SR, _resample_fir, decode, f0_track, fade, integrated_loudness, ltas, pcm_hash, true_peak, write_pcm24
from .build_u2_task import Sources, _balance_ltas, _polished, _unique_mix_uses, render
from .eval_u2 import lock_stage0, valid_evidence
from .fetch_assets import verify_licenses
from .mix_balance import lift_quiet_sections
from .schemas import atomic_bytes, file_hash, read_json, validate_uses, write_json
from .u2_spec import (ACTIONS, CATEGORIES, FILE_SECONDS, LEGAL_BYTES, LUFS_TARGET, LUFS_TOLERANCE, MAX_DBTP, MIX_IDS,
                      OBSERVATIONS, ORDER_IDS, PACKAGE_ROOT, SCENE_IDS, WINDOW_IDS, WINDOW_MS)
from .u2_task_text import JUDGE_CONFIG, rubric, write_public_text

TASK_RECIPE = Path(__file__).with_name("task_recipe.json")
LEGAL_TEXTS = {name: expected for name, (_, expected) in LEGAL_BYTES.items()}
SLR_DOCS = ("AIR_LICENSE.txt", "README.txt", "REAL_RIR_LIST.txt", "RELEASE.html")
LICENSE_FILES = {*LEGAL_TEXTS, *SLR_DOCS}
REASONS = {
    "PROP": "在取随身物品的脚步停下处换用真正的钥匙串，杯碰保留在独立动作上，保住取钥匙的动作点。",
    "ROUTE": "按播报和复核的句义拆分两次发声，把留言者接回远端，把接听者接回卧室本端，保留本端复核的清晰度。",
    "TAIL": "将碰撞的主要能量移到尾词吐清后的释放段，保住目标实词的辨义核心以及连贯的衰减。",
    "DOOR": "用门扇真正开启的声音对齐雨街透视扩张，将雨景切换从错误的前导动作上移开，保留门扇动作本身。",
    "PAUSE": "从线路提示的有效声结束计时，在可闻钟表的留白结束后接入心跳，保留完整的早期钟表节奏。",
    "BG": "在挂机动作处断开同一股远端公共场所声流，保留卧室动作和窗外雨街车声的连续性。",
}


def _fact(file_id, description):
    category = description["category"]
    defect = description["defect"]
    span = description["span_ms"]
    result = {"file_id": file_id, "verdict": category if defect else "OK",
              "category": category, "obs": OBSERVATIONS[category][int(defect)], "span_ms": span,
              "anchor_ms": description.get("anchor_ms", sum(span) // 2),
              **{key: value for key, value in description.items()
                 if key not in {"category", "defect", "span_ms", "anchor_ms"}}}
    if not valid_evidence(result) or not span[0] <= result["anchor_ms"] < span[1]:
        raise ValueError(f"Invalid authored evidence in {file_id}: {description}")
    return result


def _citation(fact):
    return {key: fact[key] for key in ("file_id", "span_ms", "obs")}


def _truth(plan):
    scenes = {scene["id"]: scene for scene in plan["scenes"]}
    if set(scenes) != set(FILE_SECONDS) or len(plan["scenes"]) != len(FILE_SECONDS):
        raise ValueError("The recipe must contain exactly six mixes and two independent scenes")
    mixes = {}
    for mix in MIX_IDS:
        scene = scenes[mix]
        facts = [_fact(mix, item) for item in scene["facts"]]
        verdict = scene["verdict"]
        if not facts or any(row["verdict"] != verdict for row in facts):
            raise ValueError(f"Expected one primary verdict and matching evidence in {mix}")
        mixes[mix] = {"verdict": verdict, "facts": facts}
    ok = [key for key, row in mixes.items() if row["verdict"] == "OK"]
    present = {row["verdict"] for row in mixes.values()}
    if len(ok) != 1 or not {"TAIL", "BG"}.issubset(present) or not present <= {"OK", "PROP", "ROUTE", "TAIL", "BG"}:
        raise ValueError("Unique short-mix release plus TAIL/BG Gate coverage required")
    events = [_fact("scene_01", {**item, "id": f"e{i}"})
              for i, item in enumerate(scenes["scene_01"]["facts"], 1)]
    if len(events) != 6 or {row["verdict"] for row in events} != set(CATEGORIES):
        raise ValueError("Scene 01 must contain six distinct scored defects")
    optional = [_fact("scene_01", {**item, "id": f"d{i}"})
                for i, item in enumerate(scenes["scene_01"]["optional_events"], 1)]
    if not optional or any(row["verdict"] != "OK" for row in optional):
        raise ValueError("Scene 01 requires legitimate optional events")
    windows = {}
    for key, case, public in zip(WINDOW_IDS, scenes["scene_02"]["facts"], WINDOW_MS, strict=True):
        fact = _fact("scene_02", case)
        if not public[0] <= fact["span_ms"][0] < fact["span_ms"][1] <= public[1]:
            raise ValueError(f"Review evidence outside {key}")
        windows[key] = {"verdict": fact["verdict"], "facts": [fact], "public_span_ms": list(public)}
    comparison = [key for key, item in windows.items() if item["facts"][0]["category"] == "BG"]
    keep = [key for key in comparison if windows[key]["verdict"] == "OK"]
    if len(comparison) != 2 or len(keep) != 1:
        raise ValueError("B3 needs the unique comparable background-source pair")
    compare = dict(left_window_id=comparison[0], right_window_id=comparison[1], keep_window_id=keep[0])
    accepted = []
    for identifier, row in mixes.items():
        if identifier in ok:
            continue
        for target in mixes[ok[0]]["facts"]:
            category = target["category"]
            protect = ACTIONS[category][1]
            accepted.append({"action": "RELEASE", "protect": protect, "target": target, "counter": row["facts"][0]})
    orders = {"C1": {"accepted": accepted}}
    for key, category in zip(ORDER_IDS[1:], ("ROUTE", "TAIL", "DOOR", "BG")):
        target, = [row for row in events if row["category"] == category]
        window_id, = [window_id for window_id, row in windows.items()
                       if row["facts"][0]["category"] == category and row["verdict"] == "OK"]
        action, protect = ACTIONS[category]
        orders[key] = {"event_id": target["id"], "window_id": window_id,
                       "accepted": [{"action": action, "protect": protect, "target": target,
                                     "counter": windows[window_id]["facts"][0]}]}
    for key, item in orders.items():
        first = item["accepted"][0]
        category = first["target"]["category"]
        pass_reason = REASONS[category] if key != "C1" else (
            "以两轨的真实局部差异解释为何保留放行轨，并点名需要保护的声音或动作。")
        references = []
        for case in item["accepted"]:
            for part in ("target", "counter"):
                fact = case[part]
                row = {"file_id": fact["file_id"], "window_s": [i / 1000 for i in fact["span_ms"]]}
                if row not in references:
                    references.append(row)
        item["judge"] = {
            "gt": item["accepted"], "pass": pass_reason,
            "fail": "只报动作、只报正反、时间引用未对应声源、抹掉要保护的声音，或返工因果与实际声音矛盾。",
            "window_s": references, "listen": "在最终双声道 WAV 中对照目标与反例，允许具体而合理的等义解释。",
        }
    return {"schema_version": 1, "selected_mix": ok[0], "mixes": mixes, "events": events,
            "optional_events": optional, "windows": windows, "compare": compare, "orders": orders}


def _gt_answer(truth):
    def assess(key, value, identifier):
        fact = value["facts"][0]
        return {identifier: key, "verdict": value["verdict"], "obs": fact["obs"], "evidence": _citation(fact)}

    orders = []
    for key, item in truth["orders"].items():
        case = item["accepted"][0]
        target, counter = case["target"], case["counter"]
        reason = REASONS[target["category"]]
        if key == "C1":
            reason = (f"放行 {target['file_id']}。该处的{target['note']}。"
                      f"{counter['file_id']} 应退回，该处的{counter['note']}。"
                      f"退回轨按以下方式处理并保留正确的动作和声音。{REASONS[counter['category']]}")
        orders.append({"order_id": key, "action": case["action"], "protect": case["protect"],
                       "target": _citation(target), "counter": _citation(counter), "reason": reason})
    return {"part_a": {"selected_mix": truth["selected_mix"],
                       "assessments": [assess(k, row, "mix_id") for k, row in truth["mixes"].items()]},
            "part_b": {"events": [{"event_id": fact["id"], "verdict": fact["verdict"],
                                   "obs": fact["obs"], "evidence": _citation(fact)} for fact in truth["events"]],
                       "windows": [assess(k, row, "window_id") for k, row in truth["windows"].items()],
                       "compare": truth["compare"]},
            "part_c": {"orders": orders}}


def _write_credits(directory, source_root, assets, selected):
    licenses = directory / "licenses"
    licenses.mkdir()
    lines = ["# RainCall source licenses and credits", "",
             "Changes include sample-accurate excerpts and fades, EQ, spatial placement, measured room "
             "convolution, dynamics and 48 kHz resampling.", "",
             "## Mandarin readings", "",
             "Google FLEURS contributors and anonymous cmn_hans_cn readers. Google FLEURS Mandarin "
             "development and test recordings are provided under CC BY 4.0.", ""]
    dialogue, other = [], []
    for key in sorted(selected):
        asset = assets[key]
        if asset["corpus"] == "FLEURS":
            dialogue.append(asset)
        else:
            other.append(asset)
    if dialogue:
        lines.extend([f"[Pinned FLEURS release]({dialogue[0]['source_page_url']})", ""])
    lines.extend(["## Sound recordings and measured room responses", ""])
    for asset in other:
        lines.append(f"- {asset['title']} — {asset['creator']}. "
                     f"[Source]({asset['source_page_url']}) · [{asset['license_spdx']}]({asset['license_url']})")
        if asset.get("recording_and_composition_rights"):
            lines.append(f"  {asset['recording_and_composition_rights']}")
    lines.extend(["", "## License texts", ""])
    for documents in read_json(source_root / "slr28/archive_evidence.json")["documents"].values():
        source = source_root / documents["path"]
        if source.name in SLR_DOCS:
            if file_hash(source) != documents["sha256"]:
                raise ValueError(f"Measured RIR archive document changed: {source.name}")
            shutil.copyfile(source, licenses / source.name)
    if not set(SLR_DOCS) <= {item.name for item in licenses.iterdir()}:
        raise ValueError("Missing measured RIR archive attribution")
    for name, expected in LEGAL_TEXTS.items():
        source = source_root / "evidence" / "license_texts" / name
        if file_hash(source) != expected:
            raise ValueError(f"Pinned license text differs from its source: {name}")
        shutil.copyfile(source, licenses / name)
        lines.append(f"- [{name[:-4]}](licenses/{name})")
    lines.extend(["", "Aachen AIR authors and attribution are documented in the upstream archive.", "",
                  "[OpenSLR README](licenses/README.txt) · [Measured records](licenses/REAL_RIR_LIST.txt) · "
                  "[OpenSLR release](licenses/RELEASE.html) · [Aachen AIR license](licenses/AIR_LICENSE.txt)", ""])
    atomic_bytes(directory / "LICENSE_AND_CREDITS.md", "\n".join(lines).encode("utf-8"))


def replace_directory(source, target):
    """Publish a complete generated directory, restoring the previous path if publication fails."""
    target = Path(target).absolute()
    if target.is_symlink() or target.resolve().parent != target.parent.resolve():
        raise ValueError(f"Refusing to replace a redirected path: {target}")
    if target.exists() and not target.is_dir():
        raise ValueError(f"Expected an output directory: {target}")
    with TemporaryDirectory(prefix=".previous-", dir=target.parent) as backup:
        previous = Path(backup) / target.name
        had_previous = target.exists()
        if had_previous:
            target.replace(previous)
        try:
            Path(source).replace(target)
        except OSError:
            if had_previous:
                previous.replace(target)
            raise


def runtime_descriptor():
    import platform
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__,
            "fir_16_to_48_sha256": sha256(_resample_fir(3, 1).astype("<f8").tobytes()).hexdigest()}


def _drafts(plan, source):
    by_file = {}
    for scene in plan["scenes"]:
        identifier = scene["id"]
        if scene["seconds"] != FILE_SECONDS[identifier]:
            raise ValueError(f"Incorrect authored duration for {identifier}")
        continuity = defaultdict(set)
        for turn in scene["turns"]:
            continuity[turn["role"]].add(source.assets[turn["asset"]]["voice_group"])
        if (set(continuity) != {"留言者", "接听者"} or any(len(groups) != 1 for groups in continuity.values()) or
                len(set.union(*continuity.values())) != 2):
            raise ValueError(f"Voice group assignment is ambiguous across roles in {identifier}")
        print(f"Rendering {identifier}", flush=True)
        by_file[identifier] = render(source, scene, diagnostics=False)
    return by_file


def _tail_placements(scene, source):
    onsets = scene.get("timeline_notes", {}).get("mask_onsets_s", [])
    facts = [fact for fact in scene["facts"] if fact["category"] == "TAIL"]
    placements = []
    for onset, fact in zip(onsets, facts, strict=True):
        candidates = []
        for turn in scene["turns"]:
            asset = source.assets[turn["asset"]]
            left, right = asset["excerpt_native_samples"]
            if not turn["at"] <= onset < turn["at"] + (right - left) / asset["native_sr"]:
                continue
            voice, _ = source.segment(turn)
            if turn.get("release_lift_db"):
                voice = lift_quiet_sections(voice, turn["release_lift_db"])
            times, pitch = f0_track(fade(voice, .012, .028), SR)
            times = times[np.isfinite(pitch)] + turn["at"]
            count = np.count_nonzero((times >= onset) & (times < onset + .46))
            candidates.append({"asset_id": turn["asset"], "mask_onset_s": onset, "sample_interval_s": .46,
                               "dry_voiced_overlap_ms": 10 * int(count), "defect": fact["defect"]})
        if len(candidates) != 1:
            raise ValueError(f"Expected one dialogue reference over the TAIL collision for {scene['id']}")
        placements.extend(candidates)
    return placements


def build_task(lock_path, task_dir, *, recipe=TASK_RECIPE, verified=None):
    lock_path, task_dir = Path(lock_path), Path(task_dir)
    lock, plan = read_json(lock_path), read_json(recipe)
    accepted = verified if verified is not None else verify_licenses(lock_path)
    if accepted["status"] != "PASS" or accepted["coverage_status"] != "PASS":
        raise ValueError("The full pack requires a verified source lock with complete slots")
    truth = _truth(plan)
    source = Sources(lock)
    draft = _drafts(plan, source)
    uses = [item for row in draft.values() for item in row["uses"]]
    validate_uses(lock["assets"], uses, {key: time * SR for key, time in FILE_SECONDS.items()})
    _unique_mix_uses(uses, source.assets)
    groups = (MIX_IDS, SCENE_IDS)
    balanced, eq = {}, {}
    for group in groups:
        audio, adjustments = _balance_ltas([draft[key]["audio"] for key in group])
        balanced.update(zip(group, audio))
        eq.update(zip(group, adjustments))
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".raincall-", dir=task_dir.parent) as staging:
        result = Path(staging) / task_dir.name
        private = result / "private"
        listening = private / "listening"
        files = {}
        for scene in plan["scenes"]:
            key = scene["id"]
            path = result / "input" / "audio" / f"{key}.wav"
            write_pcm24(path, balanced[key])
            dry_turns = []
            for index, turn in enumerate(scene["turns"], 1):
                fragment, native = source.segment(turn)
                relative = f"dry_dialogue/{key}_turn{index:02d}.wav"
                write_pcm24(listening / relative, _polished(fragment))
                dry_turns.append({"dry_reference": relative, "source_native_frames": native})
            files[key] = {"frames": len(balanced[key]), "ltas_eq_gains_db": eq[key],
                          "turns": [{**item, **ref} for item, ref in zip(draft[key]["turns"], dry_turns)],
                          "events": draft[key]["events"], "timeline_notes": scene.get("timeline_notes", {}),
                          "tail_placements": _tail_placements(scene, source),
                          "target_and_decoy_spans_ms": [item["span_ms"] for item in scene["facts"]] +
                          [item["span_ms"] for item in scene.get("optional_events", [])]}
        role_assignments = {scene["id"]: scene["role_assignments"] for scene in plan["scenes"]}
        write_public_text(result / "input", role_assignments)
        selected = {use["asset_id"] for use in uses} | {use["rir_id"] for use in uses if use["rir_id"]}
        _write_credits(result, source.root, source.assets, selected)
        write_json(private / "source_lock.json", {**lock, "uses": uses})
        write_json(private / "ground_truth.json", truth)
        write_json(private / "event_windows.json", {key: truth[key] for key in ("events", "optional_events", "windows")})
        write_json(private / "gt_answer.json", _gt_answer(truth))
        write_json(private / "rubric.json", rubric(truth))
        write_json(private / "judge_config.json", JUDGE_CONFIG)
        write_json(private / "render_manifest.json", {
            "schema_version": 1, "recipe_sha256": file_hash(recipe), "lock_sha256": file_hash(lock_path),
            "source_window_overlap_count": 0, "total_frames": sum(FILE_SECONDS.values()) * SR,
            "runtime": runtime_descriptor(), "files": files, "roles": role_assignments,
        })
        locked = lock_stage0(result)
        from .listening import write_listening_kit
        write_listening_kit(listening, locked)
        write_json(private / "reports/license_verification.json", accepted)
        checked = check_audio(result)
        replace_directory(result, task_dir)
    return {"status": checked["status"], "task_sha256": locked["task_sha256"],
            "files": len(files), "frames": checked["total_frames"], "task_dir": str(task_dir.resolve())}


def _check_wav(path, seconds):
    frames = seconds * SR
    with path.open("rb") as stream:
        header = stream.read(44)
    expected = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + frames * 6, b"WAVE", b"fmt ",
                           16, 1, 2, SR, SR * 6, 6, 24, b"data", frames * 6)
    if header != expected or path.stat().st_size != 44 + frames * 6:
        raise ValueError(f"{path.name} lacks the exact 48 kHz little-endian two-chunk PCM24 format")
    audio, rate = decode(path)
    if rate != SR or audio.shape != (frames, 2):
        raise ValueError(f"{path.name} decoded frame count differs from the header")
    return audio


def _block_signatures(audio):
    for offset in range(0, len(audio) - 4800 + 1, 2400):
        block = audio[offset:offset + 4800]
        if np.max(np.abs(block)) > .0001:
            yield pcm_hash(block)


def check_audio(task_dir, *, output=None):
    task = Path(task_dir)
    manifest = read_json(task / "private/render_manifest.json")
    locked = read_json(task / "private/stage0.json")
    rows, errors, signatures = {}, [], {}
    if {item.name for item in (task / "input/audio").glob("*.wav")} != {f"{key}.wav" for key in FILE_SECONDS}:
        errors.append("Audio file whitelist differs")
    for key, seconds in FILE_SECONDS.items():
        path = task / "input/audio" / f"{key}.wav"
        try:
            audio = _check_wav(path, seconds)
            digest = {"wav_sha256": file_hash(path), "pcm_sha256": pcm_hash(audio)}
            if digest != locked["audio"][key]:
                errors.append(f"{key} SHA-256 differs from Stage 0")
            for signature in set(_block_signatures(audio)):
                if signatures.setdefault(signature, key) != key:
                    errors.append(f"Identical active 100 ms PCM across {key} and {signatures[signature]}")
            overall = {"lufs_i": integrated_loudness(audio), "dbtp_4x": true_peak(audio)}
            if abs(overall["lufs_i"] - LUFS_TARGET) > LUFS_TOLERANCE or overall["dbtp_4x"] > MAX_DBTP:
                errors.append(f"{key} loudness or true peak is out of tolerance")
            spans = manifest["files"][key]["target_and_decoy_spans_ms"]
            local = []
            for start, end in spans:
                target = (start / 1000, end / 1000)
                width = target[1] - target[0]
                flank = (max(0, target[0] - width - .12), max(0, target[0] - .12))
                if flank[1] - flank[0] < .09:
                    flank = (min(seconds - .12, target[1] + .12), min(seconds, target[1] + .12 + width))
                local.append({"target_s": list(target), "target": window_metrics(audio, target),
                              "adjacent_s": list(flank), "adjacent": window_metrics(audio, flank)})
            timeline = manifest["files"][key]["timeline_notes"]
            for entry in timeline.get("hangups_s", []):
                local.append({"hangup_s": entry, "features": hangup_energy(audio, entry)})
            for entry in timeline.get("mask_onsets_s", []):
                local.append({"mask_onset_s": entry, "features": voicing_gap(audio, entry)})
            placements = manifest["files"][key]["tail_placements"]
            if [row["mask_onset_s"] for row in placements] != timeline.get("mask_onsets_s", []):
                errors.append(f"{key} has incomplete TAIL overlap measurements")
            for placement in placements:
                overlap = placement["dry_voiced_overlap_ms"]
                allowed = 150 <= overlap <= 250 if placement["defect"] else 0 < overlap <= 40
                if not allowed:
                    errors.append(f"{key} has a TAIL collision outside its voiced-overlap limit: {overlap} ms")
            rows[key] = {"frames": len(audio), **digest, **overall, "ltas_db": ltas(audio),
                         "local_windows": local, "tail_placements": placements}
        except (OSError, ValueError, KeyError) as error:
            errors.append(str(error))
    if len(rows) == len(FILE_SECONDS):
        ltas_by_file = {key: np.array(list(row["ltas_db"].values())) for key, row in rows.items()}
        median = np.median([ltas_by_file[key] for key in MIX_IDS], axis=0)
        for key in MIX_IDS:
            distance = float(np.max(np.abs(ltas_by_file[key] - median)))
            rows[key]["ltas_max_delta_db"] = distance
            if distance > 2:
                errors.append(f"{key} LTAS >2 dB from short-mix median")
        delta = float(np.max(np.abs(ltas_by_file[SCENE_IDS[0]] - ltas_by_file[SCENE_IDS[1]])))
        for key in SCENE_IDS:
            rows[key]["ltas_max_delta_db"] = delta
        if delta > 3:
            errors.append("Scene LTAS differs by more than 3 dB")
    try:
        lock = read_json(task / "private/source_lock.json")
        validate_uses(lock["assets"], lock["uses"], {key: time * SR for key, time in FILE_SECONDS.items()})
        _unique_mix_uses(lock["uses"], {asset["asset_id"]: asset for asset in lock["assets"]})
    except (ValueError, KeyError) as error:
        errors.append(str(error))
    final_end = manifest["files"]["scene_02"]["timeline_notes"]["last_dialogue_end_s"]
    last_span = manifest["files"]["scene_02"]["turns"][-1]["span_s"]
    if not 6 <= 48 - final_end <= 8 or abs(last_span[1] - final_end) > .05:
        errors.append("Scene 02 has an invalid post-dialogue resolution")
    result = {"status": "PASS" if not errors else "FAIL", "task_sha256": locked["task_sha256"],
              "total_frames": sum(row["frames"] for row in rows.values()), "files": rows, "failures": errors}
    write_json(output or task / "private/reports/check_audio.json", result)
    return result


def verify_rebuild(lock, source_root, runs, out, *, offline):
    if not offline or runs < 2:
        raise ValueError("At least two independent --offline runs are required")
    plan = read_json(lock)
    if (PACKAGE_ROOT / plan["source_root"]).resolve() != Path(source_root).resolve():
        raise ValueError("Offline source root does not agree with the lock")
    checked = verify_licenses(lock)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifests = []
    with TemporaryDirectory(prefix=".fresh-", dir=out) as staging:
        scratch = Path(staging)
        for number in range(1, runs + 1):
            task = scratch / f"run_{number:02d}"
            result = build_task(lock, task, verified=checked)
            manifests.append(read_json(task / "private/stage0.json"))
            if result["status"] != "PASS":
                raise ValueError(f"Offline run {number} did not pass check-audio")
        for task in sorted(scratch.iterdir()):
            replace_directory(task, out / task.name)
    updates = [{"run": index, "task_sha256": record["task_sha256"], "audio": record["audio"],
                "locked_files": record["locked_files"]} for index, record in enumerate(manifests, 1)]
    passed = all(item == manifests[0] for item in manifests)
    result = {"status": "PASS" if passed else "FAIL", "offline": True,
              "task_sha256": manifests[0]["task_sha256"], "runtime": runtime_descriptor(),
              "runs": updates, "identical_wav_and_pcm_and_task": passed}
    write_json(out / "verify_rebuild.json", result)
    return result
