"""Export the current engineering receipts and the legacy A01 mapping."""

from pathlib import Path

from .listening import verify_listening
from .schemas import atomic_bytes, file_hash, read_json, write_json
from .u2_spec import FILE_SECONDS, PACKAGE_ROOT
from .xlsx_report import Formula, Link, verify_workbook, write_workbook

LEGACY = PACKAGE_ROOT.parent / "outputs" / "雨夜来电_APAU"
LEGACY_NAMES = ("APAU_待测题包_装配稿.zip", "APAU_私有验收_工作底稿.zip", "APAU_项目交接.pdf",
                "APAU_飞书填表与题卡.xlsx", "工程素材索引.csv")
SPEC = "DESIGN_U2_RAINCALL.md"
MAPPING = (
    ("动作同步", 30, "核对抓取物和真正的门扇动作。B 要求交可复听的局部证据。"),
    ("空间转换", 20, "判断人物与声路、门与雨景、背景属于哪一端。"),
    ("对白可懂度", 25, "在终混核验实际尾词。作者侧留存所选台词、干声和听写证据。"),
    ("留白与配乐", 15, "从忙音结束计叙事留白，核验钟与心跳。对句间真实器乐和末句后 6–8 秒收束做制作验收。"),
    ("工程与输出", 10, "作者侧核验媒体、许可、可重建性和哈希。"),
)
NAMES = ("gt", "blind", "spam_fp", "hedge", "deaf_dsp_basic", "deaf_dsp_strong",
         "deaf_dsp_shuffled_100", "dsp_asr_diagnostic")
CALCULATIONS = ("final_score", "raw_score", "gross_uncascaded")


def _optional(path):
    return read_json(path) if path.is_file() else {}


def _put(path, text):
    atomic_bytes(path, (text.rstrip() + "\n").encode("utf-8"))


def _audit(out, task, locked, reports):
    lines = ["# A01 审计与交接", "",
             "原公开 ZIP 含题面、十轨空工程模板及装配说明。私有 ZIP 保存事件、关键词、分项和验收底稿。"
             "原文件中的事件时码和听写答案待填，素材索引待入库。", "",
             "第一轮五维反事实审计归档为直通 **35**、纯 DSP **79**、DSP + ASR **94**。"
             "出处见冻结设计第一节。此处保留归档数字作为原 A01 的历史记录。", "",
             f"[冻结设计第一节](../{SPEC})", "", "## 原交付文件 SHA-256", "",
             "| 文件 | SHA-256 |", "|---|---|"]
    receipt = reports / "a01_legacy_sha256.json"
    if all((LEGACY / name).is_file() for name in LEGACY_NAMES):
        hashes = {name: file_hash(LEGACY / name) for name in LEGACY_NAMES}
        write_json(receipt, {"schema_version": 1, "files": hashes})
    else:
        hashes = read_json(receipt)["files"]
    for name in LEGACY_NAMES:
        lines.append(f"| {name} | `{hashes[name]}` |")
    lines.extend(["", "## 五维承接", "", "| 原维度 | 原分值 | U2-RainCall |", "|---|---:|---|"])
    lines.extend(f"| {label} | {score} | {reason} |" for label, score, reason in MAPPING)
    relative = task.relative_to(PACKAGE_ROOT).as_posix() if task.is_relative_to(PACKAGE_ROOT) else task.as_posix()
    lines.extend(["", "## 新交付", "",
                  f"- 题版哈希 `{locked['task_sha256']}`",
                  f"- 八条音频、题面、答卷契约、复核窗与工单见 `{relative}/input/`。",
                  f"- 法定署名与许可见 `{relative}/LICENSE_AND_CREDITS.md` 和 `{relative}/licenses/`。",
                  f"- 评分器锁、作者证据、金标、技术报告与听审模板见 `{relative}/private/`。",
                  "- 交接题卡见 [飞书题卡.xlsx](飞书题卡.xlsx)。"])
    _put(out / "A01_AUDIT_AND_HANDOFF.md", "\n".join(lines))


def _redteam_rows(report):
    rows = []
    data = report.get("baselines", {})
    for key in NAMES:
        row = data.get(key, {})
        if key == "deaf_dsp_shuffled_100":
            summary = row.get("summary", {})
            for label, field in (("均值", "mean"), ("P95", "p95"), ("最大值", "max"), ("最坏种子", "worst_seed")):
                rows.append([f"100 次置换 {label}", *[summary.get(metric, {}).get(field) for metric in CALCULATIONS],
                             row.get("status", "PENDING")])
        else:
            rows.append([key, *[row.get(metric) for metric in CALCULATIONS], row.get("status", "PENDING")])
    return rows


def _workbook(out, stage, audio, manifest, lock, listening, sim, formal, counter, rebuild, release):
    overall = [
        ["任务", "U2-RainCall 普通话广播剧终混审片"],
        ["素材规格", "48 kHz / PCM24 LE / 双声道 WAV"],
        ["音频文件数", Formula("COUNTA('音频规格'!B6:B13)", len(stage["audio"]))],
        ["总时长（秒）", Formula("SUM('音频规格'!C6:C13)", sum(FILE_SECONDS.values()))],
        ["考生交付", "diagnosis.json 或报告末尾的定量结果 JSON"],
        ["考生包文件", "8 条 WAV、题面、答卷契约、复核窗、审片工单、署名及许可"],
        ["审片内容", "短片放行与逐条判定、连续场景定位、窗口比较、五项返工"],
        ["PROGRAM / TEXT", "70 / 30（满分 100）"],
        ["本地模拟判官", sim.get("mode", "PENDING") + " · " + sim.get("status", "PENDING")],
        ["外部 GPT-5.5 判官", formal.get("status", "PENDING")],
        ["八条终审听音", listening["status"]],
        ["交叉文件与留出对照", counter.get("status", "PENDING")],
        ["离线双跑复建", rebuild.get("status", "PENDING")],
        ["发布状态", release.get("status", "PENDING")],
        ["题版 SHA-256", stage["task_sha256"]],
    ]
    audio_rows = [[key + ".wav", seconds, seconds * 48000, audio["files"][key]["lufs_i"],
                   audio["files"][key]["dbtp_4x"], audio["files"][key]["ltas_max_delta_db"]]
                  for key, seconds in FILE_SECONDS.items()]
    index = {item["asset_id"]: item for item in lock["assets"]}
    turns = []
    for key, artifact in manifest["files"].items():
        for turn in artifact["turns"]:
            asset = index[turn["asset_id"]]
            turns.append([key, turn["role"], turn["selected_text"], asset["take_id"], asset["license_spdx"],
                          Link("FLEURS 原始发布", asset["source_page_url"])])
    sheets = [
        ("题卡", "雨夜来电终混审片", ["项目", "记录"], [30, 88], overall, False),
        ("音频规格", "八条成片的媒体规格", ["文件", "秒", "立体声帧", "LUFS-I", "dBTP", "LTAS Δ dB"],
         [25, 14, 18, 16, 16, 18], audio_rows, False),
        ("红队成绩", "红队基准和编号置换", ["攻击", "最终分", "前提后毛分", "前提前毛分", "状态"],
         [35, 17, 19, 19, 20], _redteam_rows(sim), False),
        ("对白来源", "实际普通话对白来源", ["文件", "角色", "所选对白", "Take ID", "许可", "原始发布"],
         [18, 16, 68, 31, 17, 25], turns, True),
    ]
    path = out / "飞书题卡.xlsx"
    write_workbook(path, sheets)
    return verify_workbook(path)


def _engineering(out, reports, stage, audio, license_check, sim, formal, counter, rebuild, listening, release):
    text = [
        "# U2-RainCall 工程交接", "", f"题版 SHA-256 为 `{stage['task_sha256']}`。",
        "", "## 当前验收记录", "",
        "| 验收项 | 记录 |", "|---|---|",
        f"| 素材许可证与覆盖 | {license_check['status']} / {license_check['coverage_status']}，"
        f"{license_check['verified']} 条 |",
        f"| 八条 WAV 规格、LTAS、来源区间与 PCM 检查 | {audio['status']} |",
        f"| 28 个跨文件比较和反事实留出 | {counter.get('status', 'PENDING')} |",
        f"| 红队模拟矩阵 | {sim.get('status', 'PENDING')} |",
        f"| GPT-5.5 正式红队和工单 | {formal.get('status', 'PENDING')} |",
        f"| 断网双重构建 | {rebuild.get('status', 'PENDING')} |",
        f"| 独立试片盲听 | {release.get('pilot_listening', 'PENDING')} |",
        f"| 八条实听 | {listening['status']} |",
        f"| 封装状态 | {release.get('status', 'PENDING')} |",
        "", "## 红队记录", "",
        "| 攻击 | 最终分 | 前提后毛分 | 前提前毛分 | 状态 |", "|---|---:|---:|---:|---|",
    ]
    for row in _redteam_rows(sim):
        values = ["待测" if item is None else f"{item:.3f}" if isinstance(item, float) else str(item) for item in row]
        text.append("| " + " | ".join(values) + " |")
    text.extend(["", "参考报告保存逐答卷哈希、逐置换得分和局部证据。Gate 命中时前提前毛分仍受 35 分上限约束。"])
    replay = _optional(reports / "public_fleurs_replay.json")
    if replay.get("status") == "MEASURED" and replay.get("task_sha256") == stage["task_sha256"]:
        text.extend(["", f"公开 FLEURS 素材检索试验对齐 {replay['output_segments']} 个 ASR 片段，"
                     f"其中 {replay['segments_at_corr_0_85']} 个达到 0.85 相关，峰值 "
                     f"{replay['max_correlation']:.4f}。该检索试验记录相关值。"])
    for failure in release.get("failures", []):
        text.append(f"- {failure}")
    for problem in counter.get("failures", []):
        text.append(f"- {problem['category']} / {problem['probe']}，留出方向无关 AUC {problem['auc_direction_free']:.4f}。")
    held = counter.get("probes", {}).get("held_out", {})
    if held:
        text.extend(["", f"{counter['pair_count']} 组跨文件比较的最大相关为 "
                     f"{counter['public_max_similarity']:.4f}，最深对齐相消残差为 "
                     f"{counter['public_deepest_refined_residual_db']:.3f} dB。"
                     "逐探针配对差、区间与方向无关 AUC 保存在 `work/verify_counterfactuals.json`。"])
        text.extend(["", "| 留出对照 | 对数 | 最高方向无关 AUC |", "|---|---:|---:|"])
        for category, probes in held.items():
            worst = max(row["auc_direction_free"] for row in probes.values())
            count = min(row["pairs"] for row in probes.values())
            text.append(f"| {category} | {count} | {worst:.4f} |")
    text.extend(["", "## 从工作区根目录复建", "", "```powershell",
                 "python -m pip install -r requirements.lock",
                 "python -m apau_raincall fetch-assets --source-root staging_raincall",
                 "python -m apau_raincall lock-assets --source-root staging_raincall --out work/source_lock.json",
                 "python -m apau_raincall verify-licenses --lock work/source_lock.json --out work/license_verification.json",
                 "python -m apau_raincall build-pilot --lock work/source_lock.json --seconds 12 --all-six --out work/pilot",
                 "python -m apau_raincall check-pilot --pilot work/pilot --listen-results work/pilot_listening.json",
                 "python -m apau_raincall verify-attack-controls --out work/positive_controls",
                 "python -m apau_raincall build-task --lock work/source_lock.json --task-dir u2_raincall_qa",
                 "python -m apau_raincall check-audio u2_raincall_qa",
                 "python -m apau_raincall verify-counterfactuals --task-dir u2_raincall_qa --all-file-pairs --held-out",
                 "python -m unittest discover -s tests -v",
                 "python -m apau_raincall dump-rubric --output work/rubric.json",
                 "python -m apau_raincall eval-u2 --task-dir u2_raincall_qa --answer u2_raincall_qa/private/gt_answer.json --simulate-judges --output work/gt_sim.json",
                 "python -m apau_raincall verify-baselines --task-dir u2_raincall_qa --simulate-judges --shuffles 100 --out work/redteam_sim",
                 "python -m apau_raincall verify-rebuild --offline --lock work/source_lock.json --source-root staging_raincall --runs 2 --out work/rebuild",
                 "python -m apau_raincall export-judge-batch --runs work/redteam_sim --out work/judge_requests",
                 "python -m apau_raincall eval-u2 --task-dir u2_raincall_qa --answer u2_raincall_qa/private/gt_answer.json --judge-results work/judges/gt.json --output work/gt_formal.json",
                 "python -m apau_raincall verify-baselines --task-dir u2_raincall_qa --judge-results work/judges --shuffles 100 --out work/redteam_formal",
                 "python -m apau_raincall verify-listening --task-dir u2_raincall_qa --results work/final_listening.json --require-all-eight",
                 "python -m apau_raincall export-handoff --task-dir u2_raincall_qa --reports work --out docs",
                 "python -m apau_raincall package-release --task-dir u2_raincall_qa --reports work --out dist",
                 "```", "", "## 人工终审与正式判官", "",
                 "逐条试听并填写私有模板，记录当前题版哈希和 WAV 哈希、对白可懂度、局部缺陷／正确观察／合法诱饵、失真和歧义。"
                 "时间均为以文件零点起算的整数毫秒。每条可复听证据宽 120–1500 ms。将实际签填写入 `work/final_listening.json`。", "",
                 "[八文件听审 JSON Schema](../u2_raincall_qa/private/listening/final_listening.schema.json) · "
                 "[随题版预填哈希的空表](../u2_raincall_qa/private/listening/final_listening_template.json)", "",
                 "正式结果逐答卷绑定题版、金标、判官配置、答卷和 rubric 哈希。保存五个原子外部结论和原文字符切片。"
                 "由正文抽取引发扣分时附两份初审和两份复核。模拟结果用于本地工程回归。", "",
                 "`work/judge_requests/` 保存 GPT-5.5 请求。将返回文件以请求名写入 `work/judges/`。"
                 "试听和判官均通过后，重新执行封装命令以更新发布状态。", "",
                 "Windows 红队使用无能力 AppContainer。每次重编号后重新提供只读公开文件给攻击进程。离线复建从本地校验缓存读取实录。"])
    _put(out / "工程交接.md", "\n".join(text))


def export_handoff(task_dir, reports, out, *, release_status=None):
    task, reports, out = Path(task_dir).resolve(), Path(reports).resolve(), Path(out).resolve()
    stage = read_json(task / "private/stage0.json")
    audio = read_json(task / "private/reports/check_audio.json")
    manifest = read_json(task / "private/render_manifest.json")
    lock = read_json(task / "private/source_lock.json")
    license_check = read_json(task / "private/reports/license_verification.json")
    review = verify_listening(task, reports / "final_listening.json")
    linked = {}
    for name, path in (("sim", reports / "redteam_sim/attack_report.json"),
                       ("formal", reports / "redteam_formal/attack_report.json"),
                       ("counter", reports / "verify_counterfactuals.json"),
                       ("rebuild", reports / "rebuild/verify_rebuild.json")):
        row = _optional(path)
        linked[name] = row if row.get("task_sha256") == stage["task_sha256"] else {}
    release = release_status if release_status is not None else _optional(PACKAGE_ROOT / "dist/release_status.json")
    linked["release"] = release if release.get("task_sha256") == stage["task_sha256"] else {}
    out.mkdir(parents=True, exist_ok=True)
    _audit(out, task, stage, reports)
    _engineering(out, reports, stage, audio, license_check, listening=review, **linked)
    sheets = _workbook(out, stage, audio, manifest, lock, listening=review, **linked)
    return {"status": "PASS", "task_sha256": stage["task_sha256"], "sheets": sheets,
            "outputs": [str(out / key) for key in ("A01_AUDIT_AND_HANDOFF.md", "飞书题卡.xlsx", "工程交接.md")]}
