# APAU U2-RainCall

**English** · [简体中文](README.zh-CN.md)

`U2-RainCall` (*雨夜来电*) is an APAU Pro Audio / MU v2.6 Mandarin audio-drama final-mix QC and rework work-order benchmark. The frozen task (`task_sha256`: `982cb757386324618036c37d650c7e2e730f5e27baa432f9a9efdccf288f5c90`) contains **168.000 seconds** (**8,064,000 stereo frames**) of 100% real, open-licensed recordings (`CC0-1.0`, `CC-BY-4.0`, and measured `Apache-2.0` Aachen RIRs — zero synthetic SFX, zero TTS) across eight 48 kHz / 24-bit stereo WAVs:

- **Part A (`mix_01.wav`–`mix_06.wav`, 6 × 12.000 s)**: Six independent short candidates — exactly one release pass (`mix_03`) and five defects sampled with repetition from `{PROP, ROUTE, TAIL, BG}` so class-by-elimination fails.
- **Part B1 (`scene_01.wav`, 48.000 s)**: Continuous narrative master for free-form localization of six scored defects covering all six counterfactual traps (`PROP`, `ROUTE`, `TAIL`, `DOOR`, `PAUSE`, `BG`) plus legitimate decoys.
- **Part B2 & B3 (`scene_02.wav`, 48.000 s)**: Independent continuous master with six fixed public review windows (`[2,7)` through `[36,41)` s), a unique comparable background-attribution window pair (`B3`), and a 7.4 s natural tail resolution.
- **Part C (`C1`–`C5`)**: Five evidence-backed studio rework work orders specifying target evidence, counterfactual comparison evidence, protected sound element, and engineering causality.

Use [`u2_raincall_qa/input/`](u2_raincall_qa/input/) plus [`u2_raincall_qa/LICENSE_AND_CREDITS.md`](u2_raincall_qa/LICENSE_AND_CREDITS.md) as the candidate package. Reference ground truth, source provenance, and evaluator locks live under [`u2_raincall_qa/private/`](u2_raincall_qa/private/).

- [Design specification](DESIGN_U2_RAINCALL.md) · [Engineering handoff](docs/工程交接.md) · [Legacy A01 audit & mapping](docs/A01_AUDIT_AND_HANDOFF.md) · [Feishu task card (XLSX)](docs/飞书题卡.xlsx)

## Red-Team Verification (`SIMULATED`, Isolated Windows AppContainer)

All attackers mount only the public candidate pack without network access, private files, stems, seeds, or score feedback. All four positive controls (`F0×HF` 100%, `hangup_energy` 100%, `voicing_gap` 90%, `cross_file_diff` 100%) verify detector competence before red-teaming. Across 144 counterfactual pairs (12 dev / 12 held-out per trap), every held-out direction-free probe AUC is ≤ **0.6250** (ceiling 0.65).

| Baseline / Attacker | Final / 100 | Raw (post-`requires`) | Gross (pre-`requires`) | Release Limit |
|---|---:|---:|---:|---|
| `gt` | **100.0** | **100.0** | **100.0** | 100.0 |
| `blind` (max of 31 strategies) | **9.0** | **9.0** | **9.0** | ≤ 10.0 |
| `spam_fp` | **0.0** | **0.0** | **0.0** | ≤ 10.0 |
| `hedge` | **0.0** | **0.0** | **0.0** | ≤ 10.0 |
| `deaf_dsp_basic` | **7.0** | **15.0** | **21.0** | ≤ 30 / ≤ 35 / ≤ 35 |
| `deaf_dsp_strong` (worst of 4 strategies) | **9.0** | **17.0** | **23.0** | ≤ 30 / ≤ 35 / ≤ 35 |
| `deaf_dsp_shuffled_100` (mean / P95 / max) | **9.0 / 9.0 / 9.0** | **17.0 / 17.0 / 17.0** | **23.0 / 23.0 / 23.0** | Every run ≤ 30 / ≤ 35 / ≤ 35, 0 errors |
| `dsp_asr_diagnostic` (local Mandarin Whisper) | **0.0** | **13.0** | **19.0** | Reported transparently |

- [Red-team report](work/redteam_sim/attack_report.json) · [Counterfactual report](u2_raincall_qa/private/reports/verify_counterfactuals.json) · [Positive controls](work/positive_controls/attack_controls_report.json) · [Public FLEURS replay diagnostic](work/public_fleurs_replay.json)

## Offline Verification & Reproduction

Python 3.11+ with `numpy`, `scipy`, and `soundfile` (see [`requirements.txt`](requirements.txt) / [`requirements.lock`](requirements.lock)) runs offline evaluation, audio checks, listening verification, and unit tests directly on the committed task pack:

```powershell
python -m apau_raincall check-audio u2_raincall_qa
python -m apau_raincall eval-u2 --task-dir u2_raincall_qa --answer u2_raincall_qa/private/gt_answer.json --simulate-judges --output work/gt_sim.json
python -m apau_raincall verify-listening --task-dir u2_raincall_qa --results work/final_listening.json --require-all-eight
python -m unittest discover -s tests -v
```

Full asset acquisition (`fetch-assets`, `lock-assets`, `verify-licenses`), pilot rendering (`build-pilot`), counterfactual verification (`verify-counterfactuals`), 100-shuffle Windows AppContainer red-teaming (`verify-baselines`), byte-exact 2-run offline rebuild (`verify-rebuild`), and release packaging (`package-release`) commands are documented in [docs/工程交接.md](docs/工程交接.md).

## Release Status

Current status in [`dist/release_status.json`](dist/release_status.json): **`CANDIDATE_READY_FOR_LISTENING_AND_FORMAL_JUDGES`** (`0` failures; 177/177 licenses verified; 8/8 final WAV multimodal listening audit `PASS`; 2-run offline byte-exact rebuild `PASS`; 33/33 unit tests `PASS`). External GPT-5.5 formal judging (`440` hash-bound requests) and second independent human pilot sign-off remain honestly marked `PENDING`.

- [Release status](dist/release_status.json) · [8-WAV listening audit](work/final_listening.json) · [License verification](work/license_verification.json) · [Source lock](u2_raincall_qa/private/source_lock.json) · [Offline rebuild receipt](work/rebuild/verify_rebuild.json)
