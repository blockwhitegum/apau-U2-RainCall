"""Build candidate and author packages with independent release gates."""

from math import isfinite
from pathlib import Path
import os
import re
import shutil
from tempfile import TemporaryDirectory

from .eval_u2 import stage0_manifest
from .listening import verify_listening
from .schemas import file_hash, json_bytes, read_json, write_json
from .task_media import LEGAL_TEXTS, LICENSE_FILES, replace_directory
from .u2_spec import (CATEGORIES, COUNTERFACTUAL_AUC_LIMIT, COUNTERFACTUAL_PROBES, DEAF_LIMITS, FILE_SECONDS,
                      ORDER_IDS, PACKAGE_ROOT, WINDOW_IDS, WINDOW_MS)
from .u2_task_text import answer_contract

PUBLIC = {
    *(f"input/audio/{key}.wav" for key in FILE_SECONDS),
    "input/prompt.md", "input/answer_contract.json", "input/review_windows.json", "input/work_orders.json",
    "LICENSE_AND_CREDITS.md", *(f"licenses/{name}" for name in LICENSE_FILES),
}
_PRIVATE = re.compile(
    r"(?i)(?:\b(?:ground_truth|gt_answer|source_lock|render_manifest|event_windows|gross_uncascaded|"
    r"selected_text|source_sample_range|member_disk_offset|tail_word|seed)\b|"
    r"\b(?:private|work|staging_raincall|apau_raincall_pack)[/\\]|[A-Za-z]:[\\/]Users[\\/]|file://)")


def copy_candidate(source, destination, *, hardlink=False):
    source, destination = Path(source), Path(destination)
    for relative in sorted(PUBLIC):
        path = source / relative
        target = destination / relative
        if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()) or not path.is_file():
            raise ValueError(f"Unsafe or missing candidate file {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if hardlink and relative.endswith(".wav"):
            os.link(path, target)
        else:
            shutil.copyfile(path, target)
    return destination


def validate_candidate(folder, truth=None, *, digest_files=True):
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError("Candidate root is a symlink")
    found = {}
    allowed_dirs = {parent.as_posix() for relative in PUBLIC for parent in Path(relative).parents}
    for child in folder.rglob("*"):
        if child.is_symlink() or not child.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Candidate contains a redirected path {child.name}")
        relative = child.relative_to(folder).as_posix()
        if child.is_file():
            found[relative] = child
        elif relative not in allowed_dirs or not child.is_dir():
            raise ValueError(f"Candidate whitelist excludes {relative}")
    if set(found) != PUBLIC:
        raise ValueError(f"Candidate whitelist mismatch. Unexpected {sorted(found.keys() - PUBLIC)}; "
                         f"missing {sorted(PUBLIC - found.keys())}")
    contract = read_json(found["input/answer_contract.json"])
    if contract != answer_contract():
        raise ValueError("Public answer contract differs from the frozen vocabulary and field definitions")
    windows = read_json(found["input/review_windows.json"])
    if set(windows) != {"schema_version", "file_id", "windows"} or (
            windows["schema_version"], windows["file_id"]) != (1, "scene_02"):
        raise ValueError("Unexpected public review-window fields")
    if (len(windows["windows"]) != 6 or any(set(row) != {"window_id", "span_ms"} for row in windows["windows"]) or
            {row["window_id"] for row in windows["windows"]} != set(WINDOW_IDS) or
            {tuple(row["span_ms"]) for row in windows["windows"]} != set(WINDOW_MS)):
        raise ValueError("The candidate's six review windows must contain neutral IDs and the frozen spans")
    orders = read_json(found["input/work_orders.json"])
    if set(orders) != {"schema_version", "role_assignments", "compare", "orders"} or orders["schema_version"] != 1:
        raise ValueError("Unexpected public work-order fields")
    roles = orders["role_assignments"]
    if (len(roles) != 8 or {row.get("file_id") for row in roles} != set(FILE_SECONDS) or
            any(set(row) != {"file_id", "留言者", "接听者"} for row in roles) or
            set(orders["compare"]) != {"file_id", "task"} or orders["compare"]["file_id"] != "scene_02" or
            len(orders["orders"]) != 5 or {row.get("order_id") for row in orders["orders"]} != set(ORDER_IDS) or
            any(set(row) != {"order_id", "task"} for row in orders["orders"])):
        raise ValueError("Candidate work-order schema contains an unexpected field or reference")
    for name, expected in LEGAL_TEXTS.items():
        if file_hash(found[f"licenses/{name}"]) != expected:
            raise ValueError(f"Unexpected license text {name}")
    words = set()
    if truth:
        for group in ("mixes", "windows"):
            words.update(row["word"] for item in truth[group].values() for row in item["facts"] if "word" in row)
        words.update(row["word"] for row in truth["events"] if "word" in row)
    for relative in PUBLIC:
        if relative.endswith(".wav") or relative.startswith("licenses/"):
            continue
        raw = found[relative].read_text(encoding="utf-8")
        if _PRIVATE.search(raw) or any(word in raw for word in words):
            raise ValueError(f"Candidate text leaks a private path, field or target word in {relative}")
    return {relative: file_hash(path) for relative, path in sorted(found.items())} if digest_files else {}


def _limits(label, report, limits):
    if report.get("status") != "PASS":
        raise ValueError(f"{label} lacks a successful evaluator result")
    for metric, limit in limits.items():
        score = report.get(metric)
        if type(score) not in {int, float} or not isfinite(score) or not 0 <= score <= limit:
            raise ValueError(f"{label} {metric}={score!r} exceeds its release limit {limit}")


def check_deaf_scores(label, result):
    """Apply every anti-shortcut limit even when the Gate cleared the final score."""
    _limits(label, result, DEAF_LIMITS)


def validate_attack_report(report, task_sha, *, mode="SIMULATED"):
    if report.get("mode") != mode or report.get("task_sha256") != task_sha:
        raise ValueError("Red-team report mode or task hash mismatch")
    results = report["baselines"]
    gt = results["gt"]
    _limits("gt", gt, dict.fromkeys(DEAF_LIMITS, 100))
    if (any(gt.get(field) != 100 for field in DEAF_LIMITS) or gt.get("caps") or gt.get("gate") or
            gt.get("deductions") != {"D_FP": 0, "D_HEDGE": 0}):
        raise ValueError("Ground-truth answer failed the 100-point regression")
    for key in ("blind", "spam_fp", "hedge"):
        row = results[key]
        _limits(key, row, {"final_score": 10})
        for member in row.get("strategies", []):
            _limits(f"{key}/{member['strategy']}", member, {"final_score": 10})
    for key in ("deaf_dsp_basic", "deaf_dsp_strong"):
        row = results[key]
        check_deaf_scores(key, row)
        for member in row.get("strategies", []):
            check_deaf_scores(f"{key}/{member['strategy']}", member)
    shuffled = results["deaf_dsp_shuffled_100"]
    runs = shuffled["runs"]
    if len(runs) != 100 or len({row["seed"] for row in runs}) != 100 or not shuffled.get("reran_from_public") or (
            len({json_bytes(row["permutation"]) for row in runs}) != 100) or shuffled.get("errors") != 0:
        raise ValueError("Red-team release gate requires 100 distinct, newly attacked permutations")
    for row in runs:
        check_deaf_scores(f"shuffle seed {row['seed']}", row)
        for member in row["strategies"]:
            check_deaf_scores(f"shuffle seed {row['seed']} / {member['strategy']}", member)
    if "dsp_asr_diagnostic" not in results or not results["dsp_asr_diagnostic"].get("execution_scope"):
        raise ValueError("Missing Mandarin ASR diagnostic report")
    if any(item.get("status") == "EVAL_ERROR" for item in results.values()):
        raise ValueError("Red-team matrix contains an evaluator error")
    if report.get("status") != "PASS" or report.get("failures") != []:
        raise ValueError("Red-team matrix has failed verification checks")


def validate_counterfactuals(report):
    if report["status"] != "PASS" or len(report["pairs"]) != 28 or report["pair_count"] != 28:
        raise ValueError("Cross-file and counterfactual verification is incomplete or failed")
    actual = {frozenset(row["pair"]) for row in report["pairs"]}
    if len(actual) != 28 or any(len(pair) != 2 or not pair <= FILE_SECONDS.keys() for pair in actual):
        raise ValueError("Cross-file report does not cover the 28 public file combinations")
    for split in ("dev", "held_out"):
        if set(report["sets"][split]) != set(CATEGORIES):
            raise ValueError(f"Counterfactual split is missing a category: {split}")
        for category in CATEGORIES:
            cases = report["sets"][split][category]
            if len(cases) < 12 or len({case["id"] for case in cases}) != len(cases):
                raise ValueError(f"Insufficient counterfactuals in {split}/{category}")
            if category == "TAIL":
                for case in cases:
                    valid_release, masked_core = case["anchors"]["dry_voiced_overlap_s"]
                    if not 0 < valid_release <= .04 or not .15 <= masked_core <= .25:
                        raise ValueError(f"TAIL stimulus outside its voiced-overlap bounds: {case['id']}")
            probes = report["probes"][split][category]
            if set(probes) != set(COUNTERFACTUAL_PROBES[category]):
                raise ValueError(f"Incomplete preregistered probes in {split}/{category}")
            for name, probe in probes.items():
                if probe["pairs"] != len(cases) or probe["n"] != 2 * len(cases):
                    raise ValueError(f"Counterfactual {split}/{category}/{name} has inconsistent counts")
                limit = COUNTERFACTUAL_AUC_LIMIT if split == "held_out" else 1.
                if not .5 <= probe["auc_direction_free"] <= limit:
                    raise ValueError(f"Counterfactual {split}/{category}/{name} violates the {limit:g} AUC limit")


def _report(path, task_sha, *, required=True):
    if not path.is_file():
        if required:
            raise ValueError(f"Missing verification report {path.name}")
        return None
    report = read_json(path)
    if report.get("task_sha256") != task_sha:
        raise ValueError(f"{path.name} refers to a different task")
    return report


def _author_tree(staging, task, reports, status, public_hashes):
    author = staging / "author"
    shutil.copytree(task, author / "u2_raincall_qa", ignore=shutil.ignore_patterns("__pycache__", "*.part"))
    for name in ("README.md", "README.zh-CN.md", "DESIGN_U2_RAINCALL.md", "requirements.txt", "requirements.lock"):
        shutil.copyfile(PACKAGE_ROOT / name, author / name)
    shutil.copytree(PACKAGE_ROOT / "apau_raincall", author / "apau_raincall",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(PACKAGE_ROOT / "tests", author / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    from .handoff import export_handoff
    export_handoff(task, reports, author / "docs", release_status=status)
    root = author / "evidence"
    root.mkdir()
    lock = read_json(task / "private/source_lock.json")
    for asset in lock["assets"]:
        source = PACKAGE_ROOT / asset["license_evidence_path"]
        if source.is_file() and file_hash(source) == asset["license_evidence_sha256"]:
            shutil.copyfile(source, root / source.name)
        else:
            raise ValueError(f"Missing source evidence {asset['asset_id']}")
    for relative in ("a01_legacy_sha256.json", "license_verification.json", "source_review.md",
                     "pilot_listening_template.json", "pilot_listening.json", "audit_dialogue_boundaries.py",
                     "public_fleurs_replay.py", "busy_dev_range_inspection.json",
                     "busy_acoustic_inspection.json", "pilot/pilot_manifest.json", "pilot/selected_dialogues.md",
                     "positive_controls/attack_controls_report.json", "verify_counterfactuals.json",
                     "rebuild/verify_rebuild.json", "rubric.json", "gt_sim.json", "gt_formal.json",
                     "final_listening.json", "public_fleurs_replay.json"):
        path = reports / relative
        if path.is_file():
            out = author / "work" / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
    for name in ("judge_requests", "judges", "redteam_sim", "redteam_formal", "counterfactual_audio",
                 "pilot", "positive_controls", "dialogue_used_audit"):
        if (reports / name).is_dir():
            shutil.copytree(reports / name, author / "work" / name, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".isolated-*", "*.part"))
    staging_root = PACKAGE_ROOT / lock["source_root"]
    offline = author / lock["source_root"]
    paths = {item["path"] for item in lock["source_files"]}
    paths.update(item["original_path"] for item in lock["assets"])
    paths.update(item["source_evidence"] for item in lock["assets"])
    paths.update(item["upstream_page_evidence"] for item in lock["assets"] if "upstream_page_evidence" in item)
    paths.update(item["decoded_cache"]["path"] for item in lock["assets"] if "decoded_cache" in item)
    paths.update(f"evidence/license_texts/{name}" for name in LEGAL_TEXTS)
    paths.add("slr28/archive_evidence.json")
    room_docs = [item["path"] for item in read_json(staging_root / "slr28/archive_evidence.json")["documents"].values()]
    paths.update(room_docs)
    for relative in sorted(paths):
        source = staging_root / relative
        if not source.is_file() or not source.resolve().is_relative_to(staging_root.resolve()):
            raise ValueError(f"Missing safe author source: {relative}")
        target = offline / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for asset in lock["assets"]:
        relative = Path(asset["license_evidence_path"])
        target = author / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative.name, target)
        if asset["corpus"] == "OpenSLR SLR28":
            for document in room_docs:
                path = staging_root / document
                shutil.copyfile(path, target.parent / path.name)
    credits = Path(lock["credits_path"])
    target = author / credits
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PACKAGE_ROOT / credits, target)
    for name in LEGAL_TEXTS:
        shutil.copyfile(staging_root / "evidence/license_texts" / name, target.parent / "licenses" / name)
    source_lock = reports / "source_lock.json"
    if source_lock.is_file() and file_hash(source_lock) == read_json(task / "private/render_manifest.json")["lock_sha256"]:
        target = author / "work/source_lock.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_lock, target)
    write_json(author / "candidate_files.json", public_hashes)
    write_json(author / "release_status.json", status)


def package_release(task_dir, reports, out):
    task, reports, out = Path(task_dir), Path(reports), Path(out)
    stage0 = read_json(task / "private/stage0.json")
    if stage0 != stage0_manifest(task):
        raise ValueError("Candidate audio or evaluator inputs do not match Stage 0")
    task_sha = stage0["task_sha256"]
    failures, pending = [], []

    def check_status(report, name, allow_missing=False):
        if report is None and allow_missing:
            pending.append(name)
        elif report is None or report.get("status") != "PASS":
            failures.append(name)

    check_status(_report(task / "private/reports/check_audio.json", task_sha), "check-audio")
    license_report = read_json(task / "private/reports/license_verification.json")
    from .fetch_assets import verify_licenses
    current_license_report = verify_licenses(task / "private/source_lock.json")
    if (license_report.get("status"), license_report.get("coverage_status")) != ("PASS", "PASS") or (
            current_license_report.get("status"), current_license_report.get("coverage_status")) != ("PASS", "PASS"):
        failures.append("verify-licenses")
    counter = _report(reports / "verify_counterfactuals.json", task_sha, required=False)
    if counter:
        try:
            validate_counterfactuals(counter)
        except (ValueError, KeyError, TypeError) as error:
            failures.append(str(error))
    else:
        pending.append("verify-counterfactuals")
    rebuild = _report(reports / "rebuild/verify_rebuild.json", task_sha, required=False)
    check_status(rebuild, "verify-rebuild", allow_missing=True)
    controls = reports / "positive_controls/attack_controls_report.json"
    if controls.exists():
        verified_controls = read_json(controls)
        groups = verified_controls.get("groups", {})
        if (verified_controls.get("status") != "PASS" or
                set(groups) != {"F0xHF", "hangup_energy", "voicing_gap", "cross_file_diff"} or
                any(row["test_cases"] < 20 or row["accuracy"] < .80 for row in groups.values())):
            failures.append("verify-attack-controls")
    else:
        pending.append("verify-attack-controls")
    attack = _report(reports / "redteam_sim/attack_report.json", task_sha, required=False)
    if attack is None:
        pending.append("red-team SIMULATED")
    else:
        try:
            validate_attack_report(attack, task_sha)
            if controls.is_file() and attack.get("preregistered", {}).get("positive_controls_sha256") != file_hash(controls):
                raise ValueError("Red-team preregistration differs from the positive controls receipt")
        except (ValueError, KeyError, TypeError) as error:
            failures.append(str(error))
    formal = _report(reports / "redteam_formal/attack_report.json", task_sha, required=False)
    if formal:
        try:
            validate_attack_report(formal, task_sha, mode="FORMAL")
        except (ValueError, KeyError, TypeError) as error:
            failures.append(str(error))
    else:
        pending.append("external GPT-5.5 judges")
    listening = verify_listening(task, reports / "final_listening.json")
    if listening["status"] != "PASS":
        pending.append("eight-WAV listening")
    pilot_audit = reports / "pilot_listening.json"
    pilot_status = "PENDING"
    if pilot_audit.is_file():
        from .build_u2_task import check_pilot
        pilot_status = check_pilot(reports / "pilot", pilot_audit)["status"]
    if pilot_status != "PASS":
        pending.append("independent pilot listening")
    public_hashes = {relative: file_hash(task / relative) for relative in sorted(PUBLIC)}
    if any(item and item.get("candidate_files") != public_hashes for item in (attack, formal)):
        failures.append("The red-team candidate bytes differ from the release candidate")
    automatic = set(pending) - {"external GPT-5.5 judges", "eight-WAV listening", "independent pilot listening"}
    if failures:
        state = "REJECTED"
    elif automatic:
        state = "CANDIDATE_VERIFICATION_PENDING"
    elif pending:
        state = "CANDIDATE_READY_FOR_LISTENING_AND_FORMAL_JUDGES"
    else:
        state = "FORMAL_RELEASE_READY"
    result = {"schema_version": 1, "task_sha256": task_sha, "status": state, "failures": failures,
              "pending": pending, "formal_judges": ("PASS" if formal and not failures else "PENDING"),
              "final_listening": listening["status"], "pilot_listening": pilot_status}
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".release-", dir=out) as scratch:
        staging = Path(scratch)
        candidate = copy_candidate(task, staging / "candidate")
        if validate_candidate(candidate, read_json(task / "private/ground_truth.json")) != public_hashes:
            raise ValueError("Candidate bytes changed during packaging")
        _author_tree(staging, task, reports, result, public_hashes)
        replace_directory(staging / "author", out / "author")
        if not failures:
            replace_directory(candidate, out / "candidate")
    write_json(out / "release_status.json", result)
    return result
