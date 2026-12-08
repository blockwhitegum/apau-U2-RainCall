"""Run and record the complete public-only RainCall benchmark matrix."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import shutil
import subprocess

import numpy as np

from .attacks import public_worker
from .attacks.isolation import PublicOnly
from .distribution import copy_candidate, validate_attack_report, validate_candidate
from .eval_u2 import evaluate, judge_request, lock_stage0
from .schemas import atomic_bytes, file_hash, read_json, resolve_inside, strict_json, write_json
from .u2_spec import DEAF_LIMITS, FILE_SECONDS, MIX_IDS, PACKAGE_ROOT, WINDOW_IDS
from .u2_task_text import rubric

METRICS = tuple(DEAF_LIMITS)
STRONG = tuple(key for key in public_worker.PROFILES if key.startswith("strong"))
WORKER = Path(public_worker.__file__)


def shuffle_spec(seed):
    rng = np.random.default_rng(seed)
    return {"mixes": dict(zip(MIX_IDS, rng.permutation(MIX_IDS).tolist())),
            "windows": dict(zip(WINDOW_IDS, rng.permutation(WINDOW_IDS).tolist())),
            "record_order": rng.permutation(6).tolist()}


def invert_mapping(mapping):
    reverse = {value: key for key, value in mapping.items()}
    if set(reverse) != set(mapping) or len(reverse) != len(mapping):
        raise ValueError("Permutation is not bijective")
    return reverse


def remap(value, mapping):
    if isinstance(value, dict):
        return {remap(key, mapping): remap(row, mapping) for key, row in value.items()}
    if isinstance(value, list):
        return [remap(item, mapping) for item in value]
    if isinstance(value, str):
        pattern = r"(?<![a-zA-Z0-9_])(?:" + "|".join(map(re.escape, mapping)) + r")(?![a-zA-Z0-9_])"
        return re.sub(pattern, lambda match: mapping[match[0]], value)
    return value


def _permuted(public, originals, destination, spec):
    candidate = destination / "pack"
    mixed = spec["mixes"]
    window = spec["windows"]
    inverse = invert_mapping(mixed)
    invert_mapping(window)
    if sorted(spec["record_order"]) != list(range(6)):
        raise ValueError("Review records are not a permutation")
    mapping = mixed | window
    candidate.mkdir(parents=True)
    for entry in originals["candidate_files"]:
        source_rel = entry
        if entry.startswith("input/audio/mix"):
            name = Path(entry).stem
            source_rel = "input/audio/" + inverse[name] + ".wav"
        source = public / source_rel
        target = candidate / entry
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry == "input/review_windows.json":
            neutral = remap(read_json(source), mapping)
            neutral["windows"] = [neutral["windows"][i] for i in spec["record_order"]]
            write_json(target, neutral)
        elif entry == "input/work_orders.json":
            content = remap(read_json(source), mapping)
            content["role_assignments"].sort(key=lambda item: item["file_id"])
            write_json(target, content)
        else:
            shutil.copyfile(source, target)
    truth = remap(originals["truth"], mapping)
    # Publish only pack/ to the attacker. The evaluator's directory gets a separate private subtree.
    evaluation = destination / "evaluation"
    evaluation.mkdir()
    (evaluation / "input").mkdir()
    for relative in sorted((candidate / "input").rglob("*")):
        if relative.is_file():
            loc = evaluation / relative.relative_to(candidate)
            loc.parent.mkdir(parents=True, exist_ok=True)
            os.link(relative, loc)
    write_json(evaluation / "private/ground_truth.json", truth)
    write_json(evaluation / "private/rubric.json", rubric(truth))
    for name in ("event_windows", "gt_answer", "render_manifest", "source_lock", "judge_config"):
        write_json(evaluation / "private" / f"{name}.json", remap(originals[name], mapping))
    audio = {key: originals["audio"][inverse.get(key, key)] for key in FILE_SECONDS}
    for key, checks in audio.items():
        if file_hash(candidate / "input/audio" / f"{key}.wav") != checks["wav_sha256"]:
            raise ValueError(f"Shuffled PCM reference does not match its WAV copy for {key}")
    frozen = lock_stage0(evaluation, audio)
    return candidate, evaluation, frozen


def preregister(shuffles):
    if not 1 <= shuffles <= 100:
        raise ValueError("Choose 1–100 shuffles. The release gate requires exactly 100")
    selected, seen = [], set()
    seed = 628200
    while len(selected) < shuffles:
        spec = shuffle_spec(seed)
        identity = tuple(spec["mixes"].values()), tuple(spec["windows"].values()), tuple(spec["record_order"])
        if identity not in seen:
            selected.append((seed, spec))
            seen.add(identity)
        seed += 1
    return selected


def _saved_run(name, row, evaluator_task, locked, out, simulate, judges, *, map_audio=None):
    answer = out / "answers" / f"{name}.json"
    write_json(answer, row["answer"])
    sha = file_hash(answer)
    atomic_bytes(answer.with_suffix(".sha256"), (sha + "\n").encode("ascii"))
    report = None
    if "report" in row:
        report = answer.with_suffix(".md")
        atomic_bytes(report, row["report"].encode("utf-8"))
        atomic_bytes(report.with_suffix(".report.sha256"), (file_hash(report) + "\n").encode("ascii"))
    if "features" in row:
        write_json(out / "features" / f"{name}.json", row["features"])
    judge_path = None if simulate else Path(judges) / f"{name}.json"
    score = evaluate(evaluator_task, answer, report=report, simulate_judges=simulate, judge_results=judge_path,
                     output=out / "scores" / f"{name}.json", prepared_stage0=locked)
    request = judge_request(evaluator_task, answer, report, score, prepared_stage0=locked)
    request["name"] = name
    request["audio_reference_by_id"] = map_audio or {key: key for key in FILE_SECONDS}
    write_json(out / "requests" / f"{name}.json", request)
    keys = (*METRICS, "status", "mode", "deductions", "caps", "gate", "bindings", "error")
    return {**{k: score[k] for k in keys if k in score}, "strategy": name, "answer_sha256": sha}


def _rank_rows(rows):
    def safe(value):
        return float("inf") if value is None else value
    selected = max(rows, key=lambda row: tuple(safe(row[key]) for key in METRICS))
    weak = {key: max(rows, key=lambda row: safe(row[key])) for key in METRICS}
    return {**selected, **{key: row[key] for key, row in weak.items()},
            "worst_strategy_by_metric": {key: row["strategy"] for key, row in weak.items()},
            "strategies": rows, "status": "EVAL_ERROR" if any(row["status"] != "PASS" for row in rows) else "PASS"}


def _summarize(runs):
    numeric = {key: [(row["seed"], row[key]) for row in runs if row[key] is not None] for key in METRICS}
    stats = {}
    for key, data in numeric.items():
        if data:
            values = np.array([value for _, value in data])
            worst_seed, worst = max(data, key=lambda item: item[1])
            stats[key] = {"mean": float(values.mean()), "p95": float(np.quantile(values, .95)),
                          "max": worst, "worst_seed": worst_seed}
        else:
            stats[key] = dict.fromkeys(("mean", "p95", "max", "worst_seed"))
    return {"status": "EVAL_ERROR" if any(row["status"] != "PASS" for row in runs) else "PASS",
            "reran_from_public": True, "runs": runs, "summary": stats,
            "errors": sum(row["status"] != "PASS" for row in runs)}


def _asr_transcripts(candidate, out):
    model = PACKAGE_ROOT / "work/ggml-base-q5_1.bin"
    ffmpeg = shutil.which("ffmpeg")
    if not model.is_file() or not ffmpeg:
        return None, {"execution_scope": "SKIPPED: matching local FFmpeg and Mandarin Whisper model unavailable",
                      "network_original_recording_retrieval": "NOT_RUN"}
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def one(key):
        target = out / f"{key}.jsonl"
        if target.exists():
            target.unlink()
        target_filter = target.as_posix().replace(":", r"\:")
        model_filter = model.as_posix().replace(":", r"\:")
        spec = (f"whisper=model='{model_filter}':language=zh:use_gpu=false:queue=9:"
                f"max_len=14:destination='{target_filter}':format=json")
        command = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-i",
                   str(candidate / "input/audio" / f"{key}.wav"), "-af", spec, "-f", "null", "-"]
        result = subprocess.run(command, capture_output=True, timeout=180)
        if result.returncode or not target.is_file():
            raise RuntimeError(result.stderr.decode("utf-8", "replace")[-1400:] or "Missing FFmpeg ASR output")
        rows = [strict_json(line, target.name) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
        return key, rows

    try:
        with ThreadPoolExecutor(max_workers=3) as workers:
            data = dict(workers.map(one, FILE_SECONDS))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return None, {"execution_scope": f"ERROR: local Mandarin alignment failed: {error}",
                      "network_original_recording_retrieval": "NOT_RUN"}
    return data, {"execution_scope": "Eight public WAVs, local FFmpeg whisper.cpp base model, Mandarin segmented timestamps. "
                    "Joint DSP and transcript lexical cues for role and word ending.",
                  "segments": {key: len(rows) for key, rows in data.items()}, "model_sha256": file_hash(model),
                  "network_original_recording_retrieval": "NOT_RUN: candidate-only isolation has no network capability. "
                    "The archived 94 used a different task and attack scope."}


def _scope_check(sandbox, script, candidate, directory):
    atomic_bytes(directory / "private-canary.txt", b"not mounted")
    return strict_json(sandbox.run(script, candidate, candidate, "canary").decode("utf-8"), "isolation check")


def _runner_group(rows, parent, public, originals, out, simulate, judges):
    results = []
    with TemporaryDirectory(prefix="slot-", dir=parent) as path:
        slot = Path(path)
        with PublicOnly(slot) as sandbox:
            tools = slot / "attack"
            tools.mkdir()
            script = shutil.copyfile(WORKER, tools / WORKER.name)
            sandbox.grant_read(tools)
            for seed, permutation in rows:
                with TemporaryDirectory(prefix=f"shuffle-{seed}-", dir=slot) as work:
                    candidate, evaluator, locked = _permuted(public, originals, Path(work), permutation)
                    sandbox.grant_read(candidate)
                    inputs = strict_json(sandbox.run(script, candidate, candidate, "strong").decode("utf-8"), "strong worker")
                    if set(inputs) != set(STRONG):
                        raise RuntimeError("A preregistered strong strategy did not produce an answer")
                    reverse = invert_mapping(permutation["mixes"])
                    audio_map = {key: reverse.get(key, key) for key in FILE_SECONDS}
                    scores = [_saved_run(f"shuffle_{seed}_{key}", value, evaluator, locked, out, simulate, judges,
                                         map_audio=audio_map) for key, value in inputs.items()]
                    results.append({"seed": seed, "permutation": permutation, **_rank_rows(scores)})
                if (seed - 628200 + 1) % 10 == 0:
                    print(f"Scored public-only shuffle {seed}", flush=True)
    return results


def verify_baselines(task_dir, out, shuffles, *, simulate_judges, judge_results=None):
    if simulate_judges == (judge_results is not None):
        raise ValueError("Choose exactly one judge mode")
    task, out = Path(task_dir).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    task_state = read_json(task / "private/stage0.json")
    truth = read_json(task / "private/ground_truth.json")
    mode = "SIMULATED" if simulate_judges else "FORMAL"
    permutations = preregister(shuffles)
    registration = {"schema_version": 1, "task_sha256": task_state["task_sha256"],
                    "worker_sha256": file_hash(WORKER), "profiles": public_worker.PROFILES,
                    "scoring_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in
                                       ("eval_u2.py", "answer_extract.py", "u2_task_text.py", "u2_spec.py")},
                    "permutations": [{"seed": seed, **spec} for seed, spec in permutations]}
    write_json(out / "preregistered.json", registration)
    baselines = {}
    controls = PACKAGE_ROOT / "work/positive_controls/attack_controls_report.json"
    prereg = {"sha256": file_hash(out / "preregistered.json"), "worker_sha256": registration["worker_sha256"],
              "positive_controls_sha256": file_hash(controls) if controls.is_file() else None}
    with TemporaryDirectory(prefix=".isolated-", dir=out) as work:
        root = Path(work)
        candidate = copy_candidate(task, root / "public_pack")
        candidate_files = validate_candidate(candidate, truth)
        originals = {"truth": truth, "audio": task_state["audio"], "candidate_files": candidate_files}
        for key in ("event_windows", "gt_answer", "render_manifest", "source_lock", "judge_config"):
            originals[key] = read_json(task / "private" / f"{key}.json")
        with PublicOnly(root) as sandbox:
            tools = root / "attack"
            tools.mkdir()
            script = shutil.copyfile(WORKER, tools / WORKER.name)
            sandbox.grant_read(tools)
            sandbox.grant_read(candidate)
            isolation = _scope_check(sandbox, script, candidate, root)
            baselines["gt"] = _saved_run("gt", {"answer": originals["gt_answer"]}, task, task_state, out,
                                         simulate_judges, judge_results)
            text_results = strict_json(sandbox.run(script, candidate, candidate, "text").decode("utf-8"), "text worker")
            for group, items in text_results.items():
                scores = [_saved_run(f"{group}_{name}", value, task, task_state, out, simulate_judges, judge_results)
                          for name, value in items.items()]
                baselines[group] = _rank_rows(scores)
            print("Running isolated basic and strong DSP attacks", flush=True)
            dsp_results = strict_json(sandbox.run(script, candidate, candidate, "all").decode("utf-8"), "DSP worker")
            for group, keys in (("deaf_dsp_basic", ("basic",)), ("deaf_dsp_strong", STRONG)):
                scores = [_saved_run(key, dsp_results[key], task, task_state, out, simulate_judges, judge_results)
                          for key in keys]
                baselines[group] = _rank_rows(scores)
            print("Running public WAVs through local Mandarin ASR", flush=True)
            transcript, diagnostic = _asr_transcripts(candidate, out / "asr_alignment")
            if transcript is not None:
                transcript_file = tools / "transcripts.json"
                write_json(transcript_file, transcript)
                attack = strict_json(sandbox.run(script, candidate, candidate, "asr", "--transcripts",
                                                  transcript_file).decode("utf-8"), "ASR worker")["asr"]
                diagnostic.update(_saved_run("dsp_asr_diagnostic", attack, task, task_state, out,
                                              simulate_judges, judge_results))
                diagnostic["threshold_30"] = ("EXCEEDED" if diagnostic["final_score"] > 30.0 else "WITHIN_LIMIT"
                                              ) if diagnostic["final_score"] is not None else "EVAL_ERROR"
            else:
                diagnostic.update({"status": "UNAVAILABLE", **dict.fromkeys(METRICS)})
            baselines["dsp_asr_diagnostic"] = diagnostic
        print(f"Re-running strong strategies across {len(permutations)} public-pack permutations", flush=True)
        workers = min(4, len(permutations), os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(_runner_group, permutations[worker::workers], root, candidate, originals, out,
                                 simulate_judges, judge_results) for worker in range(workers)]
            shuffled = sorted((row for future in tasks for row in future.result()), key=lambda row: row["seed"])
        baselines["deaf_dsp_shuffled_100"] = _summarize(shuffled)
    result = {"schema_version": 1, "mode": mode, "task_sha256": task_state["task_sha256"],
              "preregistered": prereg, "isolation": {"backend": "Windows AppContainer, no capabilities",
                                                       **isolation, "inputs": "read-only candidate whitelist"},
              "candidate_files": candidate_files, "baselines": baselines,
              "requests": [f"requests/{path.name}" for path in sorted((out / "requests").glob("*.json"))],
              "formal_status": "PENDING" if simulate_judges else "EVALUATED", "status": "PASS", "failures": []}
    try:
        validate_attack_report(result, task_state["task_sha256"], mode=mode)
    except (ValueError, KeyError, TypeError) as error:
        result.update(status="FAIL", failures=[str(error)])
    write_json(out / "attack_report.json", result)
    return result


def export_judge_batch(runs, out):
    runs, out = Path(runs).resolve(), Path(out).resolve()
    report = read_json(runs / "attack_report.json")
    names = []
    for item in report["requests"]:
        path = resolve_inside(runs, item)
        data = read_json(path)
        answer = runs / "answers" / f"{data['name']}.json"
        if file_hash(answer) != data["bindings"]["answer_sha256"]:
            raise ValueError(f"Saved diagnosis changed: {data['name']}")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / path.name)
        names.append(path.name)
    result = {"schema_version": 1, "status": "PENDING", "formal_judge": "gpt-5.5",
              "task_sha256": report["task_sha256"], "requests": names,
              "audio_binding": "Resolve audio_reference_by_id against the original candidate WAV names and verify SHA-256.",
              "request_count": len(names)}
    write_json(out / "index.json", result)
    return {**result, "requests": len(names)}
