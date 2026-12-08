"""RainCall's four-stage MU 2.6 evaluator."""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from .answer_extract import extract, recut
from .audio_ops import inspect_file
from .schemas import file_hash, json_bytes, read_json, write_json
from .u2_spec import (ANCHOR_TOLERANCE_MS, EVIDENCE_MAX_MS, EVIDENCE_MIN_MS, FILE_SECONDS,
                      MIX_IDS, OBSERVATIONS, ORDER_IDS, VERDICTS, WINDOW_IDS)
from .u2_task_text import JUDGE_CONFIG, answer_contract, rubric

LOCKED = ("input/answer_contract.json", "input/prompt.md", "input/review_windows.json",
          "input/work_orders.json", "private/rubric.json", "private/ground_truth.json",
          "private/event_windows.json", "private/render_manifest.json", "private/source_lock.json",
          "private/gt_answer.json", "private/judge_config.json")
OBS_NAMES = {item for pair in OBSERVATIONS.values() for item in pair}


def digest(value):
    return sha256(json_bytes(value)).hexdigest()


@lru_cache(maxsize=64)
def _media_digest(identity, name):
    return {"wav_sha256": file_hash(name), "pcm_sha256": inspect_file(name)[-1]}


def _media_hash(path):
    stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return _media_digest(identity, path)


def stage0_manifest(task, inherited_media=None):
    task = Path(task)
    media = inherited_media or {key: _media_hash(task / "input" / "audio" / f"{key}.wav") for key in FILE_SECONDS}
    record = {"schema_version": 1, "locked_files": {name: file_hash(task / name) for name in LOCKED},
              "audio": media}
    return {**record, "task_sha256": digest(record)}


def lock_stage0(task, inherited_media=None):
    result = stage0_manifest(task, inherited_media)
    write_json(Path(task) / "private" / "stage0.json", result)
    return result


def _stage0(task, manifest=None):
    task = Path(task)
    stored = read_json(task / "private/stage0.json")
    if stored != (manifest if manifest is not None else stage0_manifest(task)):
        raise ValueError("Stage 0 question or decoded PCM hash mismatch")
    truth = read_json(task / "private/ground_truth.json")
    scoring = read_json(task / "private/rubric.json")
    judge_config = read_json(task / "private/judge_config.json")
    if (scoring != rubric(truth) or judge_config != JUDGE_CONFIG or
            read_json(task / "input/answer_contract.json") != answer_contract()):
        raise ValueError("Stage 0 frozen rubric, contract or judge configuration mismatch")
    if (set(truth["mixes"]) != set(MIX_IDS) or set(truth["windows"]) != set(WINDOW_IDS) or
            set(truth["orders"]) != set(ORDER_IDS) or {row["id"] for row in truth["events"]} !=
            {f"e{i}" for i in range(1, 7)} or len(truth["events"]) != 6):
        raise ValueError("Stage 0 scoring atoms and truth IDs disagree")
    return stored, truth, scoring


def valid_evidence(value):
    if not isinstance(value, dict) or not isinstance(value.get("file_id"), str):
        return False
    file_id = value["file_id"]
    span = value.get("span_ms")
    if (file_id not in FILE_SECONDS or not isinstance(span, list) or len(span) != 2 or
            any(type(point) is not int for point in span)):
        return False
    start, end = span
    return (0 <= start < end <= 1000 * FILE_SECONDS[file_id] and
            EVIDENCE_MIN_MS <= end - start <= EVIDENCE_MAX_MS)


def intersects(a, b):
    return min(a[1], b[1]) - max(a[0], b[0])


def position_match(evidence, fact):
    if not valid_evidence(evidence) or evidence["file_id"] != fact["file_id"]:
        return False
    span, anchor = evidence["span_ms"], fact["anchor_ms"]
    return (intersects(span, fact["span_ms"]) > 0 and span[0] <= anchor + ANCHOR_TOLERANCE_MS and
            span[1] > anchor - ANCHOR_TOLERANCE_MS)


def observation_match(evidence, fact):
    return position_match(evidence, fact) and evidence["obs"] == fact["obs"]


def _observation(row, item):
    evidence = row.get("evidence")
    if not isinstance(evidence, dict) or row.get("obs") != evidence.get("obs"):
        return False
    return any(observation_match(evidence, fact) for fact in item["facts"])


def optimal_match(rows, facts, edge):
    """Maximize the number of edges, then exact total IoU, then stable IDs."""
    truth = sorted(enumerate(facts), key=lambda pair: pair[1]["id"])
    submissions = sorted(enumerate(rows), key=lambda pair: (str(pair[1].get("event_id")), pair[0]))
    states = {0: (Fraction(0), ())}
    for stable_row, (index, row) in enumerate(submissions):
        evidence = row.get("evidence")
        if not valid_evidence(evidence):
            continue
        span = evidence["span_ms"]
        edges = []
        for stable_fact, (_, fact) in enumerate(truth):
            if edge(row, fact):
                right = fact["span_ms"]
                iou = Fraction(intersects(span, right), max(span[1], right[1]) - min(span[0], right[0]))
                edges.append((stable_fact, iou))
        if not edges:
            continue
        for mask, (score, pairs) in tuple(states.items()):
            for stable_fact, iou in edges:
                if mask & (1 << stable_fact):
                    continue
                expanded = mask | (1 << stable_fact)
                candidate = score + iou, tuple(sorted((*pairs, (stable_fact, stable_row))))
                old = states.get(expanded)
                if old is None or (-candidate[0], candidate[1]) < (-old[0], old[1]):
                    states[expanded] = candidate
    _, (_, matched) = min(states.items(), key=lambda kv: (-kv[0].bit_count(), -kv[1][0], kv[1][1]))
    return {truth[gold][0]: submissions[received][0] for gold, received in matched}


def _rows(raw, key):
    return raw[key]["json"] + raw[key]["text"]


def _fp_key(row):
    evidence = row.get("evidence") or {}
    return digest([row.get("verdict"), evidence.get("file_id"), evidence.get("span_ms"),
                   row.get("obs"), evidence.get("obs")])


def _conflicts(rows, fields):
    for field in fields:
        values = {digest(row[field]) for row in rows if row.get(field) is not None}
        if len(values) > 1:
            return True
    return any(row.get("multi_select") or
               isinstance(row.get("evidence"), dict) and row.get("obs") in OBS_NAMES and
               row["evidence"].get("obs") in OBS_NAMES and row["obs"] != row["evidence"]["obs"] for row in rows)


def _slots(raw, kind, identifier):
    grouped = defaultdict(list)
    for row in _rows(raw, kind):
        value = row.get(identifier)
        if isinstance(value, str):
            grouped[value].append(row)
        elif row.get("multi_select"):
            grouped["<invalid>"].append(row)
    return grouped


def _primary(rows, field, valid=lambda v: v is not None):
    """Use the leading structured row, filling omitted fields from text."""
    if not rows:
        return {}
    complete = {}
    for name in field:
        for row in rows:
            if valid(row.get(name)):
                complete[name] = row[name]
                break
    return complete


def _local_anchors(rows):
    anchors = defaultdict(list)
    for index, row in enumerate(rows):
        evidence = row.get("evidence") or {}
        span = evidence.get("span_ms")
        if (not isinstance(span, list) or len(span) != 2 or not all(type(p) is int for p in span) or
                not span[0] < span[1] or not isinstance(evidence.get("file_id"), str)):
            if row.get("multi_select"):
                anchors[("row", str(row.get("event_id")))].append(index)
            continue
        anchors[evidence["file_id"]].append(index)
    bad, hedges = set(), []
    for key, indices in anchors.items():
        if isinstance(key, tuple):
            bad.update(indices)
            hedges.append({"scope": "events", "rows": indices})
            continue
        indices.sort(key=lambda i: rows[i]["evidence"]["span_ms"])
        conflicts = []
        for offset, a in enumerate(indices):
            first = rows[a]["evidence"]["span_ms"]
            if _conflicts([rows[a]], ("verdict", "obs")):
                conflicts.append({a})
            for b in indices[offset + 1:]:
                second = rows[b]["evidence"]["span_ms"]
                if second[0] >= first[1]:
                    break
                same_anchor = (abs(sum(first) - sum(second)) <= 400 or
                               first == second or rows[a].get("event_id") == rows[b].get("event_id") or
                               (min(first[1] - first[0], second[1] - second[0]) <= EVIDENCE_MAX_MS and
                                intersects(first, second) >= .6 * max(first[1] - first[0], second[1] - second[0])))
                if same_anchor and _conflicts([rows[a], rows[b]], ("verdict", "obs")):
                    conflicts.append({a, b})
        components = []
        for conflict in conflicts:
            common = [group for group in components if group & conflict]
            conflict.update(*common)
            components = [group for group in components if group not in common]
            components.append(conflict)
        for component in components:
            bad.update(component)
            hedges.append({"scope": "events", "file_id": key, "rows": sorted(component)})
    return bad, hedges


def _bindings(task, answer, report, locked):
    return {
        "answer_sha256": file_hash(answer),
        "report_sha256": file_hash(report) if report else None,
        "task_sha256": locked["task_sha256"],
        "ground_truth_sha256": locked["locked_files"]["private/ground_truth.json"],
        "judge_config_sha256": locked["locked_files"]["private/judge_config.json"],
        "rubric_sha256": locked["locked_files"]["private/rubric.json"],
    }


def judge_request(task, answer, report=None, result=None, prepared_stage0=None):
    locked, truth, scoring = _stage0(task, prepared_stage0)
    parsed = extract(answer, report)
    return {"schema_version": 1, "bindings": _bindings(task, answer, report, locked),
            "judge_config": JUDGE_CONFIG, "answer_text": parsed["text"],
            "audio": [{"file_id": file_id, **meta} for file_id, meta in locked["audio"].items()],
            "atoms": {key: scoring["atoms"][key] for key in ORDER_IDS},
            "program_flagged_text_branches": result.get("extract_review_needed", []) if result else [],
            "result_contract": {"model": "gpt-5.5", "bindings": "echo bindings unchanged",
                                "atoms": {"C1..C5": {"pass": "boolean", "rationale": "nonempty string",
                                                      "citation": {"start": "int", "end": "int", "quote": "string"}}}}}


def _formal(path, bindings, parsed):
    if path is None or not Path(path).is_file():
        raise ValueError("Missing external GPT-5.5 judge return")
    record = read_json(path)
    if (not isinstance(record, dict) or record.get("model") != JUDGE_CONFIG["model"] or
            record.get("bindings") != bindings or set(record.get("atoms", {})) != set(ORDER_IDS)):
        raise ValueError("Missing formal atom or judge hashes/model do not match")
    atoms = record["atoms"]
    for key, item in atoms.items():
        if type(item.get("pass")) is not bool or not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
            raise ValueError(f"Malformed external atom {key}")
        quote = recut(parsed["text"], item["citation"])
        if item["pass"] and (not quote.strip() or key not in quote):
            raise ValueError(f"Passing external atom {key} needs a cited work-order excerpt")
    return record


def _evidence_is_text(row):
    return row.get("citation")


def _accept_order(row, item):
    for choice in item["accepted"]:
        if (row.get("action") == choice["action"] and row.get("protect") == choice["protect"] and
                observation_match(row.get("target"), choice["target"]) and
                observation_match(row.get("counter"), choice["counter"])):
            return choice
    return None


def _match_events(raw, facts, optional):
    rows = _rows(raw, "events")
    bad, hedges = _local_anchors(rows)
    eligible = [row for i, row in enumerate(rows) if i not in bad]
    hits = optimal_match(eligible, facts, lambda r, f: r["verdict"] == f["verdict"] and
                         position_match(r["evidence"], f))
    used = set(hits.values())
    for_observation = [row for i, row in enumerate(eligible) if i not in used]
    absent = [fact for i, fact in enumerate(facts) if i not in hits]
    raw_observations = optimal_match(for_observation, absent, lambda r, f:
                                     r["obs"] == f["obs"] and observation_match(r["evidence"], f))
    raw_obs_ids = {absent[index]["id"] for index in raw_observations}
    matches = {facts[index]["id"]: eligible[row] for index, row in hits.items()}
    remaining = [row for i, row in enumerate(eligible) if i not in used]
    exemptions = optimal_match(remaining, optional, lambda r, f: r["verdict"] == f["verdict"] and
                               position_match(r["evidence"], f))
    extra = [row for index, row in enumerate(remaining) if index not in exemptions.values()]
    extra.extend(rows[i] for i in sorted(bad))
    fp = {}
    for row in extra:
        # Empty placeholder rows are omissions. Keep every recognizable distinct failed assertion.
        if isinstance(row.get("verdict"), str) and row["verdict"] in VERDICTS:
            fp.setdefault(_fp_key(row), row)
    return matches, raw_obs_ids, fp, hedges


def _run(parsed, truth, scoring, formal):
    raw = parsed["raw"]
    atoms, hedges, text_flags = {}, [], []
    selected_rows = _rows(raw, "selected_mix")
    selected_set = {row["value"] for row in selected_rows if isinstance(row["value"], str) and row["value"] in MIX_IDS}
    selected_values = {digest(row["value"]) for row in selected_rows}
    selected = next(iter(selected_set)) if len(selected_values) == 1 and len(selected_set) == 1 else None
    if len(selected_values) > 1:
        hedges.append({"scope": "selected_mix"})
        text_flags.extend(filter(None, map(_evidence_is_text, selected_rows)))
    atoms["A1"] = selected == truth["selected_mix"]
    for kind, truth_key, identifier, verdict_atom, evidence_atom in (
            ("assessments", "mixes", "mix_id", "A2", "A3"),
            ("windows", "windows", "window_id", "B2.verdict", "B2.evidence")):
        grouped = _slots(raw, kind, identifier)
        for key, item in truth[truth_key].items():
            rows = grouped.get(key, [])
            conflict = _conflicts(rows, ("verdict", "obs"))
            if conflict:
                hedges.append({"scope": kind, "id": key})
                text_flags.extend(filter(None, map(_evidence_is_text, rows)))
            row = _primary(rows, ("verdict", "obs", "evidence"))
            evidence = row.get("evidence")
            in_window = (truth_key != "windows" or
                         valid_evidence(evidence) and item["public_span_ms"][0] <= evidence["span_ms"][0] and
                         evidence["span_ms"][1] <= item["public_span_ms"][1])
            atoms[f"{verdict_atom}.{key}"] = not conflict and row.get("verdict") == item["verdict"]
            atoms[f"{evidence_atom}.{key}"] = not conflict and in_window and _observation(row, item)
    matches, unrequired, fps, event_hedges = _match_events(raw, truth["events"], truth["optional_events"])
    hedges.extend(event_hedges)
    for fact in truth["events"]:
        key = fact["id"]
        row = matches.get(key)
        atoms[f"B1.hit.{key}"] = row is not None
        atoms[f"B1.obs.{key}"] = (row["obs"] == fact["obs"] and observation_match(row["evidence"], fact)
                                  if row is not None else key in unrequired)
    text_flags.extend(filter(None, map(_evidence_is_text, fps.values())))
    for hedge in event_hedges:
        text_flags.extend(filter(None, (_rows(raw, "events")[index].get("citation") for index in hedge["rows"])))
    comparison = _rows(raw, "compare")
    pair_keys = ("left_window_id", "right_window_id")
    left_right = lambda item: frozenset(str(item.get(key)) for key in pair_keys)
    keys = ("left_window_id", "right_window_id", "keep_window_id")
    combinations_claimed = {(left_right(row), digest(row["keep_window_id"])) for row in comparison}
    bad_compare = len(combinations_claimed) > 1 or any(row.get("multi_select") for row in comparison)
    if bad_compare:
        hedges.append({"scope": "compare"})
        text_flags.extend(filter(None, map(_evidence_is_text, comparison)))
    row = _primary(comparison, keys)
    correct = truth["compare"]
    atoms["B3"] = (not bad_compare and row.get("keep_window_id") == correct["keep_window_id"] and
                   left_right(row) == left_right(correct))
    orders = _slots(raw, "orders", "order_id")
    c1_counter = None
    for key, item in truth["orders"].items():
        rows = orders.get(key, [])
        conflict = _conflicts(rows, ("action", "protect", "target", "counter"))
        if conflict:
            hedges.append({"scope": "orders", "id": key})
            text_flags.extend(filter(None, map(_evidence_is_text, rows)))
        row = _primary(rows, ("action", "protect", "target", "counter", "reason"))
        choice = _accept_order(row, item)
        atoms[key] = bool(not conflict and choice and (formal is None or formal["atoms"][key]["pass"]))
        if key == "C1" and choice:
            c1_counter = choice["counter"]["file_id"]
    flags = sorted({(item["start"], item["end"], item["quote"]) for item in text_flags})
    flags = [dict(start=start, end=end, quote=quote) for start, end, quote in flags]
    if formal is not None and flags:
        review = formal.get("extraction_review", {})
        for stage in ("initial", "review"):
            votes = review.get(stage, [])
            if (len(votes) != 2 or len({row.get("reviewer_id") for row in votes if row.get("reviewer_id")}) != 2 or
                    any(row.get("accept") is not True or row.get("citations") != flags for row in votes)):
                raise ValueError("Text deduction requires two initials and two reviews bound to the excerpts")
        if len({i["reviewer_id"] for stage in ("initial", "review") for i in review[stage]}) != 4:
            raise ValueError("Text deduction review requires four independent reviewer IDs")
    return stage3(atoms, scoring, selected_set, truth, c1_counter, matches, fps, hedges) | {
        "extract_review_needed": flags}


def stage3(atoms, scoring, selected_set, truth, c1_counter, matches, fps, hedges):
    spec = scoring["atoms"]
    if set(atoms) != set(spec) or sum(item["weight"] for item in spec.values()) != 100:
        raise ValueError("Scoring atom set or total differs from frozen rubric")
    gross = sum(spec[key]["weight"] for key, earned in atoms.items() if earned)
    after = {}
    for key, item in spec.items():
        requires = [f"A2.{c1_counter}" if ref == "A2.{{counter.file_id}}" else ref for ref in item["requires"]]
        after[key] = bool(atoms[key] and all(atoms.get(ref, False) for ref in requires))
    raw = sum(spec[key]["weight"] for key, earned in after.items() if earned)
    deductions = {"D_FP": min(10, 2 * len(fps)), "D_HEDGE": min(10, 2 * len(hedges))}
    caps = {}
    if not atoms["A1"]:
        caps["wrong_or_abstain"] = scoring["caps"]["wrong_or_abstain"]
    if len(matches) < 2:
        caps["fewer_than_two_b1"] = scoring["caps"]["fewer_than_two_b1"]
    gate = sorted(key for key in selected_set if truth["mixes"][key]["verdict"] in scoring["gate"])
    final = 0 if gate else min(min(caps.values(), default=100), max(0, raw - sum(deductions.values())))
    details = {key: {"gross_pass": atoms[key], "counted": after[key], "weight": item["weight"],
                     "route": item["route"]} for key, item in spec.items()}
    return {"status": "PASS", "gross_uncascaded": float(gross), "raw_score": float(raw),
            "final_score": float(final), "deductions": deductions, "fp_count": len(fps),
            "fp_claims": list(fps.values()), "hedge_count": len(hedges), "hedges": hedges,
            "caps": caps, "gate": gate, "b1_hits": sorted(matches), "atoms": details}


def evaluate(task, answer, *, simulate_judges=False, judge_results=None, report=None, output=None,
             prepared_stage0=None):
    mode = "SIMULATED" if simulate_judges else "FORMAL"
    try:
        if simulate_judges == (judge_results is not None):
            raise ValueError("Choose exactly one judge mode")
        locked, truth, scoring = _stage0(task, prepared_stage0)
        parsed = extract(answer, report)
        bindings = _bindings(task, answer, report, locked)
        formal = None if simulate_judges else _formal(judge_results, bindings, parsed)
        result = _run(parsed, truth, scoring, formal) | {
            "mode": mode, "bindings": bindings, "stage1_raw": parsed["raw"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result = {"status": "EVAL_ERROR", "mode": mode, "final_score": None,
                  "raw_score": None, "gross_uncascaded": None, "error": str(error)}
    if output:
        write_json(output, result)
    return result
