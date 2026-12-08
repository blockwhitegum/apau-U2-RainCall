"""Candidate-facing material and the private frozen rubric definition."""

from .schemas import atomic_bytes, write_json
from .u2_spec import (
    ACTIONS, ANCHOR_TOLERANCE_MS, EVIDENCE_MAX_MS, EVIDENCE_MIN_MS, FILE_SECONDS, MIX_IDS,
    OBSERVATIONS, ORDER_IDS, PROTECT, VERDICTS, WINDOW_IDS, WINDOW_MS,
)

PROMPT = """# 雨夜来电 · 终混审片

雨夜，接听者在卧室复听一则远端留言，按内容复核，然后取钥匙出门。素材采用真人普通话朗读和现场录音。远端留言的背景可闻公共场所的人声或播报声。卧室内没有这股播报或人群声源。挂断后仍可听见室内动作、窗外雨声和街上车辆。

## 交付

- **A · 放行决定**　听完六条独立试配，选出唯一可放行的一条。每条各给一个主判、一个局部观察和一条时间证据。
- **B · 连续场景**　对 scene_01 自行定位实际缺陷，逐处报告。对 scene_02 按六个公开复核窗逐窗填报，证据仍须落在相应窗口内。按审片工单指定的问题找到一组可比较的窗口，给出保留项。
- **C · 返工工单**　按工单逐单说明改哪条声音、以哪个可听动作为界、改后保住什么。目标和对照各引一条局部证据。

判断物声与取物动作是否一致，按句义明确留言者与接听者的内容职责，复核电话与本端的声路。核验撞响是否遮住尾词的辨义部分。区分门闩与门扇，核验开阔雨街何时出现。真实忙音结束后留出约三秒，听辨其间的钟表和其后的心跳。检查挂断后延续的声音是否属于先前的远端背景。

使用 answer_contract.json 的词表和结构提交 diagnosis.json，或将同一 JSON 放在报告末尾的“定量结果”代码块。文件 ID 省略 .wav。所有区间以该文件零点起算，整数毫秒，左闭右开，宽度 120 至 1500 毫秒。跨时关系用两条各自可复听的局部引用。同一地点选择一个主判和一个观察。
"""

ORDER_BRIEFS = (
    ("C1", "复核放行决定。引用放行短片与一条退回短片，说明所保留的动作或声音。"),
    ("C2", "复核人物声路。对照 scene_01 与 scene_02 的角色声路，说明改动和保护对象。"),
    ("C3", "复核尾词可懂度。对照两个连续场景内的局部声音，说明如何处理相撞的声音。"),
    ("C4", "复核动作与环境进入时机。对照两个连续场景内可听见的开门动作和雨景关系。"),
    ("C5", "复核挂断后的声源归属。对照两个连续场景，指明剪接边界和应保留的背景。"),
)


def answer_contract():
    def string_enum(values):
        return {"type": "string", "enum": list(values)}

    def object_of(**properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    def records(item):
        return {"type": "array", "items": item}

    observation = string_enum(value for name in OBSERVATIONS for value in OBSERVATIONS[name])
    actions = ["RELEASE", *(action for action, _ in ACTIONS.values())]
    verdict = string_enum(VERDICTS)
    window = string_enum(WINDOW_IDS)
    mix = string_enum(MIX_IDS)
    evidence = {"$ref": "#/$defs/evidence"}
    identifier = {"type": "string", "minLength": 1}
    schema = object_of(
        part_a=object_of(selected_mix={"anyOf": [mix, {"type": "null"}]},
                         assessments=records(object_of(mix_id=mix, verdict=verdict, obs=observation, evidence=evidence))),
        part_b=object_of(events=records(object_of(event_id=identifier, verdict=verdict, obs=observation, evidence=evidence)),
                         windows=records(object_of(window_id=window, verdict=verdict, obs=observation, evidence=evidence)),
                         compare=object_of(left_window_id=window, right_window_id=window, keep_window_id=window)),
        part_c=object_of(orders=records(object_of(order_id=string_enum(ORDER_IDS), action=string_enum(actions),
                                                protect=string_enum(PROTECT), target=evidence, counter=evidence,
                                                reason=identifier))),
    )
    schema.update({"$schema": "https://json-schema.org/draft/2020-12/schema",
                   "$defs": {"evidence": object_of(
                       file_id=string_enum(FILE_SECONDS),
                       span_ms={"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer", "minimum": 0}},
                       obs=observation)}})
    return {
        "schema_version": 1,
        "verdicts": list(VERDICTS),
        "observations": {key: list(value) for key, value in OBSERVATIONS.items()},
        "actions": actions,
        "protect": list(PROTECT),
        "file_ids": list(FILE_SECONDS),
        "window_ids": list(WINDOW_IDS),
        "order_ids": list(ORDER_IDS),
        "evidence_ms": {"minimum_width": EVIDENCE_MIN_MS, "maximum_width": EVIDENCE_MAX_MS,
                        "origin": "file_start", "interval": "left_closed_right_open"},
        "schema": schema,
    }


def public_windows():
    return {"schema_version": 1, "file_id": "scene_02",
            "windows": [{"window_id": identifier, "span_ms": list(span)}
                        for identifier, span in zip(WINDOW_IDS, WINDOW_MS)]}


def public_orders(roles):
    return {
        "schema_version": 1,
        "role_assignments": [{"file_id": file_id, **roles[file_id]} for file_id in FILE_SECONDS],
        "compare": {"file_id": "scene_02", "task": "寻找两个同为背景归属复核、可针对同一类远端声源直接比较的窗口，选择可保留的一窗。"},
        "orders": [{"order_id": key, "task": task} for key, task in ORDER_BRIEFS],
    }


def write_public_text(directory, roles):
    atomic_bytes(directory / "prompt.md", PROMPT.encode("utf-8"))
    write_json(directory / "answer_contract.json", answer_contract())
    write_json(directory / "review_windows.json", public_windows())
    write_json(directory / "work_orders.json", public_orders(roles))


JUDGE_CONFIG = {
    "model": "gpt-5.5", "version": "raincall-mu-2.6-v1",
    "instructions": (
        "Evaluate only the five TEXT order atoms. Use each atom's gt, pass, fail, window_s and "
        "listen evidence. Accept equivalent engineering explanations. Require the proposed action, "
        "what the edit is timed to, the target and counter-evidence, and what should be protected. "
        "Report a boolean and quote the answer verbatim with zero-based Unicode character offsets. "
        "For a missing order, cite an empty range and explain the omission. PROGRAM atoms are external."
    ),
    "required_atoms": list(ORDER_IDS),
}


def rubric(truth=None):
    atoms = {}

    def add(key, weight, requires=(), route="PROGRAM", **criteria):
        atoms[key] = {"weight": weight, "route": route, "requires": list(requires), **criteria}

    add("A1", 1)
    for mix in MIX_IDS:
        add(f"A2.{mix}", 2)
        add(f"A3.{mix}", 2, [f"A2.{mix}"])
    for event_number in range(1, 7):
        event_id = f"e{event_number}"
        add(f"B1.hit.{event_id}", 2)
        add(f"B1.obs.{event_id}", 2, [f"B1.hit.{event_id}"])
    for window_id in WINDOW_IDS:
        add(f"B2.verdict.{window_id}", 1)
        add(f"B2.evidence.{window_id}", 2, [f"B2.verdict.{window_id}"])
    compare = truth["compare"] if truth else None
    add("B3", 3, [f"B2.verdict.{compare[key]}" for key in ("left_window_id", "right_window_id")]
        if compare else ["B2.verdict.{{left_window_id}}", "B2.verdict.{{right_window_id}}"])
    for order in ORDER_IDS:
        item = truth["orders"][order] if truth else None
        if order == "C1":
            requires = ["A1", "A2.{{counter.file_id}}"]
        else:
            requires = [f"B1.hit.{item['event_id']}", f"B2.verdict.{item['window_id']}"] if item else [
                "B1.hit.{{event_id}}", "B2.verdict.{{window_id}}"]
        add(order, 6, requires, route="TEXT", **(item["judge"] if item else {}))
    return {"schema_version": 1, "mu_version": "2.6", "weights": {"PROGRAM": 70, "TEXT": 30, "AUDIO": 0},
            "evidence": {"min_ms": EVIDENCE_MIN_MS, "max_ms": EVIDENCE_MAX_MS,
                         "anchor_tolerance_ms": ANCHOR_TOLERANCE_MS},
            "deductions": {"D_FP": {"per": 2, "max": 10}, "D_HEDGE": {"per": 2, "max": 10}},
            "caps": {"wrong_or_abstain": 45, "fewer_than_two_b1": 60},
            "gate": ["TAIL", "BG"], "atoms": atoms}
