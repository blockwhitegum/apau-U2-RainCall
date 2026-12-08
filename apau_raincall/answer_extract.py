"""JSON-first blind extraction and lossless retention of competing claims."""

from collections import defaultdict
from itertools import product
from pathlib import Path
import re

from .schemas import json_bytes, strict_json
from .u2_spec import ACTIONS, FILE_SECONDS, MIX_IDS, OBSERVATIONS, ORDER_IDS, PROTECT, VERDICTS, WINDOW_IDS

_JSON_FENCE = re.compile(r"(?m)^\s*```json[ \t]*\n([\s\S]*?)^\s*```[ \t]*$", re.I)
_SPAN = re.compile(r"[\[【(（]\s*(\d+)\s*[,，、–−-]\s*(\d+)\s*[\]】)）]")
_RELEASE = re.compile(r"selected_mix|(?:选择|选定|仅|唯一|推荐|可)?放行|(?<!\w)RELEASE(?!\w)", re.I)
_REJECT_RELEASE = re.compile(r"(?:禁止|不予|不应|不该|不|拒绝|不得|不能)\s*放行|\b(?:do not|never)\s+release", re.I)
_ACTION = ("RELEASE", *(item[0] for item in ACTIONS.values()))
_OBS = tuple(obs for pair in OBSERVATIONS.values() for obs in pair)
_IDS = tuple(FILE_SECONDS)
_OBS_PHRASES = {
    "KEY_AT_GRAB": r"取物(?:处|时)?.{0,4}(?:是|有|听见)钥匙",
    "CUP_AT_GRAB": r"取物(?:处|时)?.{0,5}(?:是|有|碰到)(?:杯子|杯碰|陶瓷杯)",
    "ROLE_ON_ASSIGNED_BUS": r"留言者.{0,9}走远端",
    "ROLE_ON_OTHER_BUS": r"声路(?:互换|接反)|留言者.{0,7}(?:跑到|错接)(?:本端|卧室)",
    "WORD_CORE_CLEAR": r"尾(?:词|字).{0,5}(?:讲清|说完|清楚)",
    "WORD_CORE_MASKED": r"(?:盖住|遮住|压住).{0,5}尾(?:词|字)|尾(?:词|字).{0,5}(?:盖住|遮住|听不清)",
    "RAIN_AT_DOOR_LEAF": r"门扇.{0,9}(?:随后|才|同时).{0,5}雨",
    "RAIN_AT_FALSE_CUE": r"(?:门闩|门锁)响.{0,9}雨(?:景|声).{0,4}(?:已|提前|先)",
    "CLOCK_IN_HOLD": r"留白.{0,7}(?:钟表|挂钟)",
    "HEART_IN_HOLD": r"留白.{0,7}(?:已|提前|先).{0,2}心跳",
    "REMOTE_BED_ENDS": r"挂断后.{0,10}(?:远端|人群|播报).{0,8}(?:停止|消失|切断)",
    "REMOTE_BED_PERSISTS": r"挂断后.{0,10}(?:远端|人群|播报).{0,8}(?:继续|持续|仍在)",
}


def recut(text, citation):
    start, end = citation["start"], citation["end"]
    if (type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(text) or
            citation.get("quote") != text[start:end]):
        raise ValueError("Answer quote does not match its character offsets")
    return citation["quote"]


def _tokens(text, vocabulary):
    pattern = r"(?<![a-zA-Z0-9_])(?:" + "|".join(map(re.escape, vocabulary)) + r")(?![a-zA-Z0-9_])"
    return re.findall(pattern, text)


def _objects(value):
    if isinstance(value, dict):
        return [value]
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _options(value):
    if isinstance(value, list):
        return [option for item in value for option in _options(item)] or [None]
    if isinstance(value, str):
        return list(re.split(r"\s*(?:[/／|｜、]|\bOR\b|或者|或)\s*", value))
    return [value]


def _ev_options(value):
    choices = []
    for item in _objects(value):
        span = item.get("span_ms")
        spans = span if isinstance(span, list) and span and isinstance(span[0], list) else [span]
        choices.extend(dict(file_id=f, span_ms=s, obs=o) for f, s, o in product(
            _options(item.get("file_id")), spans, _options(item.get("obs"))))
    return choices or [None]


def _expand(row, scalars, evidence):
    slots = {key: _options(row.get(key)) for key in scalars}
    slots.update({key: _ev_options(row.get(key)) for key in evidence})
    branches = [dict(zip(slots, values)) for values in product(*slots.values())]
    if "reason" in row:
        for branch in branches:
            branch["reason"] = row["reason"]
    return branches


_FIELDS = {
    "assessments": (("mix_id", "verdict", "obs"), ("evidence",)),
    "events": (("event_id", "verdict", "obs"), ("evidence",)),
    "windows": (("window_id", "verdict", "obs"), ("evidence",)),
    "compare": (("left_window_id", "right_window_id", "keep_window_id"), ()),
    "orders": (("order_id", "action", "protect"), ("target", "counter")),
}


def _json_claims(value):
    if not isinstance(value, dict):
        raise ValueError("A structured diagnosis must be a JSON object")
    a, b, c = (value.get(part, {}) for part in ("part_a", "part_b", "part_c"))
    a, b, c = (item if isinstance(item, dict) else {} for item in (a, b, c))
    claims = defaultdict(list)
    if "selected_mix" in a:
        claims["selected_mix"] += [{"value": item} for item in _options(a["selected_mix"])]
    for key, part in (("assessments", a), ("events", b), ("windows", b), ("compare", b), ("orders", c)):
        for row_no, row in enumerate(_objects(part.get(key))):
            branches = _expand(row, *_FIELDS[key])
            for branch in branches:
                claims[key].append({**branch, "row_no": row_no, "multi_select": len(branches) > 1})
    return claims


def _evidence(text, file_ids, obs):
    matches = list(_SPAN.finditer(text))
    return [{"file_id": identifier, "span_ms": [int(match[1]), int(match[2])], "obs": token}
            for identifier, match, token in zip(file_ids, matches, obs)]


def _text_claims(text, masked):
    claims = defaultdict(list)
    for line_no, match in enumerate(re.finditer(r"[^\n]+", masked)):
        line = match[0]
        citation = {"start": match.start(), "end": match.end(), "quote": text[match.start():match.end()]}
        files, windows, order_ids = (_tokens(line, vocabulary) for vocabulary in (_IDS, WINDOW_IDS, ORDER_IDS))
        mixes = [item for item in files if item in MIX_IDS]
        verdicts, obs, act, protect = (_tokens(line, vocabulary) for vocabulary in (VERDICTS, _OBS, _ACTION, PROTECT))
        if not obs:
            obs = [key for key, pattern in _OBS_PHRASES.items() if re.search(pattern, line)]
        if not verdicts and obs:
            verdicts = list(dict.fromkeys(category if pair[1] in obs else "OK"
                                          for category, pair in OBSERVATIONS.items() if set(pair) & set(obs)))
        spans = _SPAN.findall(line)
        file_id = files[0] if files else "scene_02" if windows else "scene_01"
        evidence = _evidence(line, [file_id] * max(1, len(spans)), (obs or [None]) * max(1, len(spans)))
        if order_ids and act:
            targets = _evidence(line, files, obs)
            row = {"order_id": order_ids, "action": act, "protect": protect, "reason": line,
                   "target": targets[0] if targets else None, "counter": targets[1] if len(targets) > 1 else None}
            key = "orders"
        elif len(windows) >= 3 and re.search(r"比较|保留|compare|keep", line, re.I):
            row = dict(zip(_FIELDS["compare"][0], windows))
            key = "compare"
        elif evidence and verdicts:
            row = {"verdict": verdicts, "obs": obs, "evidence": evidence}
            if mixes:
                key = "assessments"
                row["mix_id"] = mixes
            elif windows:
                key = "windows"
                row["window_id"] = windows
            else:
                key = "events"
                row["event_id"] = f"text-{match.start()}"
        elif (mixes and verdicts and not _RELEASE.search(line)):
            key, row = "assessments", {"mix_id": mixes, "verdict": verdicts, "obs": obs}
        elif windows and verdicts:
            key, row = "windows", {"window_id": windows, "verdict": verdicts, "obs": obs}
        else:
            key = None
        if key:
            branches = _expand(row, *_FIELDS[key])
            for branch in branches:
                observed = branch.get("obs")
                if isinstance(branch.get("evidence"), dict) and observed:
                    branch["evidence"] = dict(branch["evidence"], obs=observed)
                claims[key].append({**branch, "citation": citation, "row_no": line_no,
                                    "multi_select": len(branches) > 1})
        if not order_ids:
            for clause in re.finditer(r"[^，,。；;]+", line):
                if _REJECT_RELEASE.search(clause[0]) or not _RELEASE.search(clause[0]):
                    continue
                at, end = match.start() + clause.start(), match.start() + clause.end()
                attribution = {"start": at, "end": end, "quote": text[at:end]}
                for value in _tokens(clause[0], MIX_IDS):
                    claims["selected_mix"].append({"value": value, "citation": attribution})
    return claims


def _masked_text(text, ranges):
    shifted = list(text)
    for start, end in ranges:
        shifted[start:end] = ("\n" if character == "\n" else " " for character in shifted[start:end])
    return "".join(shifted)


def extract(answer, report=None):
    paths = [Path(answer), *([Path(report)] if report else [])]
    documents = [path.read_bytes().decode("utf-8-sig") for path in paths]
    structured, masks, cursor = [], [], 0
    for path, text in zip(paths, documents):
        if path.suffix.lower() == ".json" or text.lstrip().startswith(("{", "[")):
            structured.append(strict_json(text, path))
            masks.append((cursor, cursor + len(text)))
        else:
            for chunk in _JSON_FENCE.finditer(text):
                structured.append(strict_json(chunk[1], path))
                masks.append((cursor + chunk.start(), cursor + chunk.end()))
        cursor += len(text) + 1
    if structured and any(json_bytes(item) != json_bytes(structured[0]) for item in structured[1:]):
        raise ValueError("Conflicting structured diagnoses")
    combined = "\n".join(documents)
    raw_json = _json_claims(structured[0]) if structured else {}
    raw_text = _text_claims(combined, _masked_text(combined, masks))
    for rows in raw_text.values():
        for row in rows:
            recut(combined, row["citation"])
    raw = {key: {"json": raw_json.get(key, []), "text": raw_text.get(key, [])}
           for key in ("selected_mix", *_FIELDS)}
    return {"text": combined, "raw": raw}
