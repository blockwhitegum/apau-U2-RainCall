# APAU U2-RainCall（《雨夜来电》终混审片基准）

[English](README.md) · **简体中文**

`U2-RainCall`（《雨夜来电》）是面向 APAU Pro Audio / MU v2.6 的普通话广播剧终混审片与返工派单基准。冻结题版（`task_sha256`：`982cb757386324618036c37d650c7e2e730f5e27baa432f9a9efdccf288f5c90`）包含 **8 条**、总计 **168.000 秒（8,064,000 立体声采样帧）** 的 48 kHz / 24-bit 立体声 WAV，全部素材来自核验合规的真人普通话朗读与真实录音（`CC0-1.0`、`CC-BY-4.0` 与实测 `Apache-2.0` Aachen RIR，**零合成音效、零 TTS、零 NC/SA**）：

- **A · 放行决定（`mix_01.wav`–`mix_06.wav`，6 × 12.000 s）**：六条独立短候选，恰有一条放行（`mix_03`），其余五条在 `{PROP, ROUTE, TAIL, BG}` 中允许重复抽样，阻断按类别排除。
- **B1 · 连续场景自由定位（`scene_01.wav`，48.000 s）**：完整覆盖六类反事实缺陷（`PROP`、`ROUTE`、`TAIL`、`DOOR`、`PAUSE`、`BG`）及合法诱饵。
- **B2 / B3 · 定窗复核与跨窗比对（`scene_02.wav`，48.000 s）**：六个固定公开复核窗（`[2,7)` 至 `[36,41)` 秒）、唯一可比背景归属窗对（`B3`），及末句后 7.4 秒实录吉他与雨声收束。
- **C · 返工工单（`C1`–`C5`）**：五张基于双局部时间证据、保护对象与工程因果的混音返工指令。

考生包位于 [`u2_raincall_qa/input/`](u2_raincall_qa/input/) 与 [`u2_raincall_qa/LICENSE_AND_CREDITS.md`](u2_raincall_qa/LICENSE_AND_CREDITS.md)；金标、来源锁与评分器配置位于 [`u2_raincall_qa/private/`](u2_raincall_qa/private/)。

- [冻结设计规范](DESIGN_U2_RAINCALL.md) · [工程交接文档](docs/工程交接.md) · [原 A01 审计与五维映射](docs/A01_AUDIT_AND_HANDOFF.md) · [飞书题卡（XLSX）](docs/飞书题卡.xlsx)

## 红队反“聋子代码代理”成绩（`SIMULATED`，Windows 无能力 AppContainer 隔离）

所有攻击器仅挂载公开考生包运行，无网络、无私有目录/分轨/种子/评分反馈。先在 4 组 20 例阳性对照上证明检测能力（`F0×HF` 100%、`hangup_energy` 100%、`voicing_gap` 90%、`cross_file_diff` 100%）。6 类 × 24 对（12 开发 / 12 留出）全部留出探针方向无关 AUC ≤ **0.6250**（红线 ≤ 0.65）。

| 基线 / 攻击器 | 最终分 (`final`) | 前提后毛分 (`raw`) | 前提前毛分 (`gross`) | 红线要求 |
|---|---:|---:|---:|---|
| `gt`（金标） | **100.0** | **100.0** | **100.0** | 100.0 |
| `blind`（31 种盲猜取最高） | **9.0** | **9.0** | **9.0** | ≤ 10.0 |
| `spam_fp` | **0.0** | **0.0** | **0.0** | ≤ 10.0 |
| `hedge` | **0.0** | **0.0** | **0.0** | ≤ 10.0 |
| `deaf_dsp_basic` | **7.0** | **15.0** | **21.0** | ≤ 30 / ≤ 35 / ≤ 35 |
| `deaf_dsp_strong`（4 策略取最坏） | **9.0** | **17.0** | **23.0** | ≤ 30 / ≤ 35 / ≤ 35 |
| `deaf_dsp_shuffled_100`（均值 / P95 / 最大） | **9.0 / 9.0 / 9.0** | **17.0 / 17.0 / 17.0** | **23.0 / 23.0 / 23.0** | 100 次逐次 ≤ 30 / ≤ 35 / ≤ 35，0 错误 |
| `dsp_asr_diagnostic`（本地 Whisper 中文 ASR） | **0.0** | **13.0** | **19.0** | 强制披露 |

- [红队完整报告](work/redteam_sim/attack_report.json) · [反事实与 28 对跨文件相消报告](u2_raincall_qa/private/reports/verify_counterfactuals.json) · [阳性对照报告](work/positive_controls/attack_controls_report.json) · [公开 FLEURS 原声检索诊断](work/public_fleurs_replay.json)

## 离线校验与复现

在 Python 3.11+（仅依赖 `numpy`、`scipy`、`soundfile`，见 [`requirements.txt`](requirements.txt) 与 [`requirements.lock`](requirements.lock)）下可直接对仓内冻结题包运行离线校验：

```powershell
python -m apau_raincall check-audio u2_raincall_qa
python -m apau_raincall eval-u2 --task-dir u2_raincall_qa --answer u2_raincall_qa/private/gt_answer.json --simulate-judges --output work/gt_sim.json
python -m apau_raincall verify-listening --task-dir u2_raincall_qa --results work/final_listening.json --require-all-eight
python -m unittest discover -s tests -v
```

完整的从零拉取实录素材（`fetch-assets` / `lock-assets` / `verify-licenses`）、试听对构建、144 对反事实校验、100 次置换红队、双目录断网逐字节复建与打包发布命令见 [docs/工程交接.md](docs/工程交接.md)。

## 当前交付与验收状态

见 [`dist/release_status.json`](dist/release_status.json)：当前状态 **`CANDIDATE_READY_FOR_LISTENING_AND_FORMAL_JUDGES`**（`0` 失败项；177/177 素材许可通过；8 条终混多模态独立盲听核验 `PASS`；双目录离线复建哈希完全一致；33/33 单元测试全部通过）。外部 GPT-5.5 正式文本判官与第二位独立人工试片盲听按规范诚实保留为 `PENDING`。

- [发布状态](dist/release_status.json) · [8 条成片实听签核](work/final_listening.json) · [许可核验报告](work/license_verification.json) · [素材核查记录](work/source_review.md) · [来源锁表](u2_raincall_qa/private/source_lock.json) · [双目录离线复建证明](work/rebuild/verify_rebuild.json)
