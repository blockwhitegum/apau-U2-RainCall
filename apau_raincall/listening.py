"""Verify human eight-file listening results bound to the delivered WAV hashes."""

from pathlib import Path

from .eval_u2 import position_match, stage0_manifest, valid_evidence
from .schemas import read_json, write_json
from .u2_spec import CATEGORIES, EVIDENCE_MAX_MS, EVIDENCE_MIN_MS, FILE_SECONDS


def listening_schema():
    text = {"type": "string", "minLength": 1}
    checksum = {"type": "string", "pattern": "^[0-9a-f]{64}$"}

    def object_of(properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    finding = object_of({
        "kind": {"enum": ["defect", "expected", "decoy"]}, "category": {"enum": list(CATEGORIES)},
        "span_ms": {"type": "array", "minItems": 2, "maxItems": 2,
                    "items": {"type": "integer", "minimum": 0},
                    "description": f"File-relative half-open interval of {EVIDENCE_MIN_MS}–{EVIDENCE_MAX_MS} ms."},
        "note": text,
    })
    recording = object_of({
        "file_id": {"enum": list(FILE_SECONDS)}, "wav_sha256": checksum, "listened": {"const": True},
        "verdict": {"enum": ["PASS", "REVIEW_REQUIRED"]}, "dialogue_intelligibility": text,
        "findings": {"type": "array", "minItems": 1, "items": finding}, "distortion": text, "ambiguity": text,
    })
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            **object_of({"schema_version": {"const": 1}, "reviewer_id": text, "task_sha256": checksum,
                         "files": {"type": "array", "minItems": 8, "maxItems": 8, "items": recording}})}


def write_listening_kit(directory, locked):
    write_json(directory / "final_listening.schema.json", listening_schema())
    write_json(directory / "final_listening_template.json", {
        "schema_version": 1, "reviewer_id": "", "task_sha256": locked["task_sha256"],
        "files": [{"file_id": key, "wav_sha256": locked["audio"][key]["wav_sha256"], "listened": False,
                   "verdict": "REVIEW_REQUIRED", "dialogue_intelligibility": "", "findings": [],
                   "distortion": "", "ambiguity": ""} for key in FILE_SECONDS],
    })


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _expected(truth):
    expected = {}
    for key, row in truth["mixes"].items():
        expected[key] = [("expected" if row["verdict"] == "OK" else "defect", row["facts"][0])]
    expected["scene_01"] = [("defect", fact) for fact in truth["events"]]
    expected["scene_01"].extend(("decoy", fact) for fact in truth["optional_events"])
    expected["scene_02"] = [("expected" if row["verdict"] == "OK" else "defect", row["facts"][0])
                            for row in truth["windows"].values()]
    return expected


def verify_listening(task_dir, results, *, require_all_eight=True):
    task = Path(task_dir)
    locked = read_json(task / "private/stage0.json")
    result = {"schema_version": 1, "task_sha256": locked["task_sha256"],
              "status": "PENDING", "recordings_reviewed": 0, "failures": []}
    if not Path(results).is_file():
        return result
    try:
        audit = read_json(results)
        if (set(audit) != {"schema_version", "reviewer_id", "task_sha256", "files"} or
                audit["task_sha256"] != locked["task_sha256"] or type(audit["schema_version"]) is not int or
                audit["schema_version"] != 1 or not _text(audit["reviewer_id"]) or not isinstance(audit["files"], list)):
            raise ValueError("Listening report has invalid identifying fields or a different task hash")
        if locked != stage0_manifest(task):
            raise ValueError("The current task files or WAV hashes differ from Stage 0")
        expected = _expected(read_json(task / "private/ground_truth.json"))
        reviewed, errors, seen = [], [], set()
        for row in audit["files"]:
            key = row["file_id"]
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected or duplicate listening file ID {key}")
            seen.add(key)
            if (set(row) != {"file_id", "wav_sha256", "listened", "verdict", "dialogue_intelligibility",
                             "findings", "distortion", "ambiguity"} or row["listened"] is not True or
                    row["wav_sha256"] != locked["audio"][key]["wav_sha256"] or
                    not all(_text(row[field]) for field in ("dialogue_intelligibility", "distortion", "ambiguity"))):
                errors.append(f"{key} is missing listening evidence or has a different WAV hash")
                continue
            reviewed.append(key)
            if row["verdict"] != "PASS":
                errors.append(f"{key} requires further listening review")
            if not isinstance(row["findings"], list):
                raise ValueError(f"{key} findings must be an array")
            observed = []
            for finding in row["findings"]:
                if (set(finding) != {"kind", "category", "span_ms", "note"} or
                        finding["kind"] not in {"expected", "defect", "decoy"} or finding["category"] not in CATEGORIES or
                        not _text(finding["note"]) or not valid_evidence({**finding, "file_id": key})):
                    raise ValueError(f"{key} has a malformed listening finding")
                observed.append({**finding, "file_id": key})
            for kind, fact in expected[key]:
                if not any(row["kind"] == kind and row["category"] == fact["category"] and position_match(row, fact)
                           for row in observed):
                    errors.append(f"{key} needs a local {kind} finding for {fact['category']} at its audible anchor")
        if require_all_eight and set(reviewed) != set(FILE_SECONDS):
            errors.append("All eight final WAVs require hash-bound listening sign-off")
        result.update(recordings_reviewed=len(reviewed), reviewer_id=audit["reviewer_id"],
                      status="REVIEW_REQUIRED" if errors else "PASS", failures=errors)
    except (KeyError, OSError, TypeError, ValueError) as error:
        result.update(status="REVIEW_REQUIRED", failures=[str(error)])
    return result
