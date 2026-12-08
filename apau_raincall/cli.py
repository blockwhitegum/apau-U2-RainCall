"""Build, evaluate and validate the RainCall audio benchmark."""

import argparse
import json
from pathlib import Path
import sys

from .u2_spec import CURATION


def _print(result):
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-assets", help="Acquire sources and preserve per-asset evidence")
    fetch.add_argument("--source-root", default="staging_raincall", type=Path)
    fetch.add_argument("--curation", default=CURATION, type=Path)
    lock = commands.add_parser("lock-assets", help="Lock source files, excerpts, and attribution")
    lock.add_argument("--source-root", default="staging_raincall", type=Path)
    lock.add_argument("--out", default="work/source_lock.json", type=Path)
    verify = commands.add_parser("verify-licenses", help="Recheck all files and licenses against the lock")
    verify.add_argument("--lock", required=True, type=Path)
    verify.add_argument("--out", type=Path)
    build = commands.add_parser("build-pilot", help="Render the six private 12-second audition pairs")
    build.add_argument("--lock", required=True, type=Path)
    build.add_argument("--seconds", required=True, type=int)
    build.add_argument("--all-six", action="store_true")
    build.add_argument("--out", required=True, type=Path)
    build.add_argument("--recipe", type=Path)
    check = commands.add_parser("check-pilot", help="Verify independent listening reports")
    check.add_argument("--pilot", required=True, type=Path)
    check.add_argument("--listen-results", required=True, type=Path)
    controls = commands.add_parser("verify-attack-controls", help="Run positive controls and the pilot probes")
    controls.add_argument("--out", required=True, type=Path)
    controls.add_argument("--lock", default="work/source_lock.json", type=Path)
    controls.add_argument("--pilot", default="work/pilot", type=Path)
    task = commands.add_parser("build-task", help="Render the eight-file benchmark")
    task.add_argument("--lock", required=True, type=Path)
    task.add_argument("--task-dir", required=True, type=Path)
    audio = commands.add_parser("check-audio", help="Verify the decoded public WAVs")
    audio.add_argument("task_dir", type=Path)
    audio.add_argument("--out", type=Path)
    counter = commands.add_parser("verify-counterfactuals", help="Run cross-file and held-out acoustic checks")
    counter.add_argument("--task-dir", required=True, type=Path)
    counter.add_argument("--all-file-pairs", action="store_true")
    counter.add_argument("--held-out", action="store_true")
    counter.add_argument("--out", default="work/verify_counterfactuals.json", type=Path)
    dump = commands.add_parser("dump-rubric", help="Export the frozen MU rubric")
    dump.add_argument("--output", required=True, type=Path)
    dump.add_argument("--task-dir", default="u2_raincall_qa", type=Path)
    evaluation = commands.add_parser("eval-u2", help="Evaluate one diagnosis")
    evaluation.add_argument("--task-dir", required=True, type=Path)
    evaluation.add_argument("--answer", required=True, type=Path)
    evaluation.add_argument("--report", type=Path)
    evaluation.add_argument("--output", type=Path)
    baselines = commands.add_parser("verify-baselines", help="Run isolated public-only attacks and score saved answers")
    baselines.add_argument("--task-dir", required=True, type=Path)
    baselines.add_argument("--shuffles", required=True, type=int)
    baselines.add_argument("--out", required=True, type=Path)
    for command in (evaluation, baselines):
        mode = command.add_mutually_exclusive_group(required=True)
        mode.add_argument("--simulate-judges", action="store_true")
        mode.add_argument("--judge-results", type=Path)
    rebuild = commands.add_parser("verify-rebuild", help="Render independent fresh copies from checked local sources")
    rebuild.add_argument("--offline", action="store_true")
    rebuild.add_argument("--lock", required=True, type=Path)
    rebuild.add_argument("--source-root", required=True, type=Path)
    rebuild.add_argument("--runs", required=True, type=int)
    rebuild.add_argument("--out", required=True, type=Path)
    export = commands.add_parser("export-judge-batch", help="Export external judge requests for immutable answers")
    export.add_argument("--runs", required=True, type=Path)
    export.add_argument("--out", required=True, type=Path)
    listening = commands.add_parser("verify-listening", help="Verify human reviews bound to the eight WAV hashes")
    listening.add_argument("--task-dir", required=True, type=Path)
    listening.add_argument("--results", required=True, type=Path)
    listening.add_argument("--require-all-eight", action="store_true")
    for name, description in (("export-handoff", "Write author handoff documents"),
                              ("package-release", "Build and validate candidate and author trees")):
        command = commands.add_parser(name, help=description)
        command.add_argument("--task-dir", required=True, type=Path)
        command.add_argument("--reports", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"RainCall: {error}", file=sys.stderr)
        return 1


def _dispatch(args):
    command = args.command
    if command == "fetch-assets":
        from .fetch_assets import fetch_assets
        result = fetch_assets(args.source_root, args.curation)
        _print(result)
        return int(bool(result["missing_slots"] or result["failures"]))
    if command == "lock-assets":
        from .fetch_assets import lock_assets
        result = lock_assets(args.source_root, args.out)
        _print({"path": str(args.out.resolve()), "assets": len(result["assets"]),
                "voice_groups": result["voice_groups"],
                "missing_slots": result["missing_slots"]})
        return 0
    if command == "verify-licenses":
        from .fetch_assets import verify_licenses
        from .schemas import write_json
        result = verify_licenses(args.lock)
        if args.out:
            write_json(args.out, result)
        _print(result)
        return int(result["status"] != "PASS" or result["coverage_status"] != "PASS")
    if command == "build-pilot":
        from .build_u2_task import RECIPE, build_pilot
        result = build_pilot(args.lock, args.out, seconds=args.seconds, all_six=args.all_six,
                             recipe=args.recipe or RECIPE)
        _print({"status": result["status"], "manifest": str((args.out / "pilot_manifest.json").resolve()),
                "audition_wavs": len(result["auditions"]), "diagnostics": len(result["diagnostics"]),
                "listening_status": result["listening_status"],
                "source_acceptance_status": result["source_acceptance_status"]})
        return int(result["status"] != "READY_FOR_LISTENING")
    if command == "check-pilot":
        from .build_u2_task import check_pilot
        result = check_pilot(args.pilot, args.listen_results)
        _print(result)
        return int(result["status"] != "PASS")
    if command == "verify-attack-controls":
        from .attacks.controls import verify_attack_controls
        result = verify_attack_controls(args.out, lock=args.lock, pilot=args.pilot)
        _print({"status": result["status"], "groups": {key: {"accuracy": row["accuracy"],
                "test_cases": row["test_cases"]} for key, row in result["groups"].items()},
                "report": str((args.out / "attack_controls_report.json").resolve())})
        return int(result["status"] != "PASS")
    if command == "build-task":
        from .task_media import build_task
        result = build_task(args.lock, args.task_dir)
        _print(result)
        return int(result["status"] != "PASS")
    if command == "check-audio":
        from .task_media import check_audio
        result = check_audio(args.task_dir, output=args.out)
        _print({**result, "files": {key: {field: value for field, value in row.items() if field != "local_windows"}
                                   for key, row in result["files"].items()}})
        return int(result["status"] != "PASS")
    if command == "verify-counterfactuals":
        from .counterfactuals import verify_counterfactuals
        result = verify_counterfactuals(args.task_dir, args.out, all_pairs=args.all_file_pairs, held_out=args.held_out)
        _print({key: value for key, value in result.items() if key not in {"pairs", "sets", "probes"}} |
               {"held_out_auc": {kind: {name: row["auc_direction_free"] for name, row in probes.items()}
                                 for kind, probes in result["probes"].get("held_out", {}).items()}})
        return int(result["status"] != "PASS")
    if command == "dump-rubric":
        from .schemas import read_json, write_json
        from .u2_task_text import rubric
        path = args.task_dir / "private/ground_truth.json"
        result = rubric(read_json(path) if path.exists() else None)
        write_json(args.output, result)
        _print({"status": "PASS", "weights": result["weights"], "output": str(args.output)})
        return 0
    if command == "eval-u2":
        from .eval_u2 import evaluate
        result = evaluate(args.task_dir, args.answer, simulate_judges=args.simulate_judges,
                          judge_results=args.judge_results, report=args.report, output=args.output)
        _print({key: value for key, value in result.items() if key not in {"stage1_raw", "atoms", "fp_claims"}})
        return int(result["status"] == "EVAL_ERROR")
    if command == "verify-baselines":
        from .baselines import verify_baselines
        result = verify_baselines(args.task_dir, args.out, args.shuffles,
                                  simulate_judges=args.simulate_judges, judge_results=args.judge_results)
        _print({key: value for key, value in result.items() if key not in {"baselines", "requests", "candidate_files"}} |
               {"report": str(args.out / "attack_report.json")})
        return int(result["status"] != "PASS")
    if command == "export-judge-batch":
        from .baselines import export_judge_batch
        _print(export_judge_batch(args.runs, args.out))
        return 0
    if command == "verify-rebuild":
        from .task_media import verify_rebuild
        result = verify_rebuild(args.lock, args.source_root, args.runs, args.out, offline=args.offline)
        _print({**result, "runs": len(result["runs"])})
        return int(result["status"] != "PASS")
    if command == "verify-listening":
        from .listening import verify_listening
        result = verify_listening(args.task_dir, args.results, require_all_eight=args.require_all_eight)
        _print(result)
        return int(result["status"] != "PASS")
    if command == "export-handoff":
        from .handoff import export_handoff
        _print(export_handoff(args.task_dir, args.reports, args.out))
        return 0
    if command == "package-release":
        from .distribution import package_release
        result = package_release(args.task_dir, args.reports, args.out)
        _print(result)
        return int(result["status"] == "REJECTED")
    raise ValueError(f"Unknown command {command}")
