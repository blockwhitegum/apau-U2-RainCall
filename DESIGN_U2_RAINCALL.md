# 《U2-RainCall 最终冻结规划与 gpt-6.2-sol 工程交接规范》

**冻结路线 A，选 D1。** `apau_raincall_pack` 做成独立的普通话广播剧终混审片题。考生听 8 条、共 **168 秒**的真实录音混音，交付放行决定、带时间证据的缺陷单和返工指令。对白采用 FLEURS 真人普通话，场景定为**雨夜卧室里复听一则远端留言，本端人物按内容复核，随后取钥匙出门**。角色固定称“留言者”和“接听者”。题面根据实际录音写，不预写母亲、医院急诊或“明天再说啊”等台词。

**第二轮最重要的改动有两项。** 第一，②必须给听者一个独立于声路的角色依据。两个人读同一句，只把电话滤波互换，可能产生两个同样合理的解释，这种样本直接淘汰。第二，评分器必须另外输出**执行 `requires` 之前的正分总和**。强 DSP 即使最终被 Gate 清零，只要这个数超过 35，整包仍退回重混。

以下是**施工和验收规范**。我已核对本地 A01 装配稿、私有工作表、竹笛包和 MU 流水线，并纳入了 GPT-6.2 Astra 的独立复核。外部接口的联网可用性采用你提供的实测结果。本轮没有下载具体 take、渲染 WAV 或测得新包分数；下文的分数和声学数值均为验收线。

---

## 一、原 A01 如何交接

本地公开 ZIP 实际只有 `prompt.txt`、十轨空 `input_template.rpp` 和装配说明。私有 ZIP 有事件表、关键词表、分项表和验收步骤，事件时间码与听写答案仍为空，素材索引列为待入库。原 A01 能作为制作 brief，尚不能作为可播放、可复评的基准。第一轮的 **直通 35／纯 DSP 79／DSP+ASR 94** 以“原五维反事实审计”原样归档，单列于新包基线之外。[原装配目录](</C:/Users/Autumn/Documents/ChatGPT/Research/outputs/雨夜来电_APAU>) · [竹笛包设计](</C:/Users/Autumn/Documents/ChatGPT/Research/apau_dizi_pack/DESIGN_U2_DIZI.md>) · [MU 流水线](</C:/Users/Autumn/Documents/ChatGPT/Research/apau_take_v3_1.md:48>)

| A01 原维度 | 新包承接方式 |
|---|---|
| 动作同步 30 | ①核对抓取物，④核对真正开门的动作，B 要求报出可复听的局部 |
| 空间转换 20 | ②判断人物与声路，④判断门与雨景，⑥判断背景属于哪一端 |
| 对白可懂度 25 | ③在最终混音上核验实际尾词，本地留存原句、干声和独立听写 |
| 留白与配乐 15 | ⑤核验忙音结束到心跳进入的叙事留白。长场景保留句间起乐、末句后 6–8 秒收束作为制作验收 |
| 工程与输出 10 | 转为作者侧的媒体、许可、渲染和哈希验收。考生不因读出 WAV 规格得分 |

`docs/A01_AUDIT_AND_HANDOFF.md` 保存此表、旧 ZIP 哈希、第一轮数字的来源和新产物路径。工程工作全部落在新目录。

## 二、对白和真实素材

### 2.1 D1 的选句与角色规则

| 路线 | 决定 | 依据 |
|---|---|---|
| D1 · FLEURS 普通话 | **采用** | 可从实际 TSV 选句，保留真人音色、普通话实词尾字和双端声路三个考点 |
| D2 · 无对白 | 淘汰 | ②与③会失去可交付的听觉判断 |
| D3 · LibriSpeech 英文 | 淘汰 | 有真人连续朗读，但改变了中文交付语言与尾字听写任务 |

1. **先拉文本，再选音频。** 锁定 `google/fleurs` 的仓库 revision、`cmn_hans_cn`、`dev/test` TSV 和对应音频归档。脚本筛选可独立成立的通知、事实陈述、地点、天气或行动信息。允许摘取连续完整分句，保留自然收尾。选择顺序为“实际句义适合复听／复核 → 干声清楚 → 有可用独立 take → 声线匹配”。禁止拼字造句。题面明确素材来自真人普通话朗读；“棚录”、演员身份和录音地点仅在来源可证时使用。[FLEURS 数据卡](https://huggingface.co/datasets/google/fleurs)
2. **锁两条可辨的真人声线。** 优先选同性别标注的候选，干声有声帧的 log-F0 中位数相差不超过 **2 个半音**，两个四分位区间的交集至少覆盖较窄区间的一半。两名独立听审均须能在等带宽盲听中区分两条声线。`sentence_id` 表示文本分组，性别和 F0 只用于筛选。若数据没有稳定 `speaker_id`，优先从各自一条连续原录截取所需锚句；跨录音连续性须有可复核依据，锁表如实标为声线复核，不能把聚类结果写成官方身份。
3. **角色靠句义和上下文确定。** 每个测②的片段，在公开审片单中给出一条真实选句支持的配戏要求，例如“远端播报地点信息，本端复核行动信息”。题卡只写内容职责，不给目标尾词、发声顺序或故障位置。若两位真人使用同文不同 take，同文只能用于复播、对照或跨版本配平；片内还须有独立角色锚点。**把两条声路暂时调成相同频响后，听者仍应能指出谁在播报、谁在复核。**
4. **阻断全卷说话人聚类。** 六条候选是独立试配。两条声线均承担过两种职责，轮次先后也跨正反条件配平。单条片段内角色连续。两段长场景各自保持角色连续。工程表分别记录 `voice`、`role`、`turn_order`、`bus`，验收其联合分布；“相近 F0”不能代替这一步。
5. **统一对白带宽。** 两条对白都从原生 16 kHz 解码，采用锁版本、锁参数的多相 FIR 进行 `16k → 48k` 重采样，再进入同一套混音引擎。本端和远端都继承相同的源带宽上限。电话感由温和 EQ、实测早反射、直达混响比和近讲感共同形成。48 kHz 的真实雨幕等自然保留高频。对最终混音同时测 `3.8–7.5 kHz` 和 `8–16 kHz`，分别检查声路和素材带宽是否泄露答案。

`ATH-MaaS/CSEMOTIONS` 排除。**D1 是今天就可执行的取材流程；具体两条声线、台词及许可链要由下载结果锁定。** 个别句子不成立时，施工器继续在 D1 的 `dev/test` 池选句、换 take、收窄剧情。不得自动切英语、使用 TTS，或把缺素材标成构建成功。

### 2.2 逐资产准入

| 素材 | 冻结的取材标准 |
|---|---|
| 钥匙、杯、门闩、门扇、室内步、踩水、手机震动、通断话提示、挂钟、心跳 | 主用 FSD50K `4060432` 的 **eval** 音频。用 ground truth 找候选，以逐条 Freesound ID、作者、原始许可 URL 和描述定准入。仅接受确切 `CC0-1.0` 或 `CC-BY-4.0`。同名标签须试听辨物；拒绝标为 synthesised、library compilation、来源不明或夹有未清权音乐的文件。[FSD50K](https://zenodo.org/records/4060432) |
| 卧室、隔窗夜雨、开阔雨街、远车、广播／人群、真实器乐 | 主用 Wikimedia Commons。锁文件页 revision 与原文件哈希，以 `imageinfo + extmetadata` 核对作者、来源、许可 URL、修改及署名要求。主立体声底床须原生双声道、原采样率至少 44.1 kHz，有两声道差异且无伪立体声证据；每段长床至少覆盖实际铺用区间。广播选可辨的播报／人群质感，排除可识别商业节目。器乐须同时有可用的作品权利与表演录音权利。[Commons API](https://commons.wikimedia.org/w/api.php) |
| 房间响应 | 对白优先使用 `SLR28` 中能追溯到具体房间和麦位的 **measured/real RIR**，逐项核包内来源与 NOTICE，接受 `Apache-2.0`。排除 simulated RIR。16 kHz 实测响应可用于两类对白链。需要对宽带 Foley 卷积时，使用逐文件锁证的 ≥44.1 kHz 实测 `CC0-1.0`／`CC-BY-4.0` RIR；立体声雨景优先使用原录空间。[OpenSLR 28](https://www.openslr.org/28/) |

**零合成玩具音效**覆盖忙音、震动、心跳、雨、雷和脚步。忙音使用真实设备录音；心跳使用真实录音；钟声使用真实钟表。允许剪辑、淡变、增益、EQ、动态、声像、实测 RIR 卷积和标准重采样。禁止以振荡器、程序噪声、合成脉冲、TTS 或生成式音效填槽。

**`source_lock.json` 采用 `schema_version + assets[] + uses[]`。** 所有时间区间均为左闭右开。

| 记录 | 必填字段 |
|---|---|
| `assets[]` 来源与许可 | `asset_id, corpus, revision, source_item_id, title, creator, source_page_url, download_url, license_spdx, license_url, attribution_text, license_evidence_path, license_evidence_sha256, retrieved_utc, modifications, notice_path`。不适用的 NOTICE 显式为 `null` |
| `assets[]` 归档与声音 | `archive_parts[], member_path, member_crc32, original_sha256, decoded_pcm_sha256, native_sr, channels, frames, recording_kind`。分片另记 `disk_no, url, content_length, etag_or_version`。普通直链的归档字段可空 |
| 对白扩展 | `split, tsv_sha256, row_id, sentence_id, raw_text, selected_text, take_id, voice_group, identity_basis, role_review_ids`。采集字段与作者推断分列 |
| `uses[]` 私有使用记录 | `asset_id, source_sample_range, output_id, output_sample_range_48k, role, bus, rir_id, processing_recipe_id, seed, evidence_ids` |

`RangeZipReader` 按 ZIP 中央目录的**磁盘号和盘内偏移**寻址，处理跨盘成员、ZIP64 和压缩方法；逐次核 `206`、`Content-Range`、长度、解压 CRC，再锁成员 SHA-256。服务回 `200` 或版本漂移时停止本次 Range 读取并重验。FLEURS `.tar.gz` 按所选 split 下载、缓存、顺序提取。公开交付含完整署名、许可和 NOTICE；精确剪辑位置、素材到题号的映射和角色真值留在作者包。

## 三、六个陷阱与反事实对照

以下编号冻结。**正反对照存在于私有开发库；公开八条之间不发布“同一母带只改一个点”的双胞胎。** 每个缺陷都有一个能说清“哪件东西、属于谁、在什么动作或词上出错”的听觉判据。

| 编号／缺陷码 | 合格与违规的听觉边界 | 必须同时满足的声学对照 |
|---|---|---|
| ① `PROP` 抓取物错配 | 合格版在取物动作上能听出一串钥匙，杯碰桌属于另一动作。违规版取物处实际是杯碰，真正钥匙声落在无关动作上 | 两版都有钥匙与杯，匹配强瞬态个数、峰值、谱质心和衰减时长。用不同实录 take，另设合法金属碰撞。只找到“叮”的脚本不能完成派单 |
| ② `ROUTE` 人物声路错配 | 合格版由规定的留言者走远端、接听者走本端。违规版在可由句义定位的对应话轮交换两者声路。听者须指出哪个人物的哪次发声跳了透视 | 每个目标对都含 **一远一本**，远／本总发声时长匹配。声线、先后、EQ 色温与房间交叉覆盖。用 `F0×HF`、MFCC 说话人簇×声路、早晚反射比×轮次做联合攻击 |
| ③ `TAIL` 遮住实词尾字 | 合格版强声已与人声重叠，但尾字的辨义部分已吐完。违规版相同量级强声压住辨义的辅音或元音核心。私有记录实际尾词、可接受听写和首个受遮音素 | 两版均无静音谷，均有有声重叠；合格侧优先用**仍有周期性的延音收尾**。改变 take 或局部吐字时序，令响声相对 F0 终点的偏移在两类中重叠。200–350 ms 只作选材范围，绝不把固定前移量做成标签。其他位置安排等强合法瞬态 |
| ④ `DOOR` 门动作与雨景透视错位 | 合格版随真正门扇开启才出现开阔雨街。违规版把同样的变化绑在门闩、室内步或假开门声上；真正开门时透视已错 | 两版均有闩响、门扇、脚步、踩水和同量级的空间扩张。另设合法过车横移，配平 M/S、ILD、空间相关和高频变化。听者须定位**门扇动作与雨景**的关系 |
| ⑤ `PAUSE` 留白内错入心跳 | 忙音有效声结束后保留 **2.7–3.3 秒**，期间可闻卧室钟表与弱底声，随后才进入叙事心跳。违规版在留白中已出现可辨心跳，合法钟脉冲移到后槽 | 在早、晚两个位置都安排可测脉冲，钟与心跳交换叙事位置。配平起音网格、脉冲数量、低频包络和局部响度。长场景中的器乐另行自然起落，不能给心跳进入打同步标记 |
| ⑥ `BG` 远端背景越界 | 合格版挂断后远端那组广播／人群消失，窗外与本端合理声音继续。违规版挂断后仍可跟听到**先前属于远端的同一播报或人群流**。审片单明确本端没有该广播源 | 两版挂断前后都有同量级连续调制和相近频带。合法侧保留与现场相符的本端复核声、远车或街上人声，违规侧也有相同类型的本端活动。广播不得只在违规侧宽带化。除能量外，还测 VAD 占空比、语音调制和前后音色相似度 |

**三个淘汰例。** 合格③只有无声换气、违规③一直有声，两版即使 RMS 相同也淘汰。合格⑥挂断后只有平稳雨噪、违规⑥独有有声调制，也淘汰。②在去掉电话滤波后连独立听者都分不清角色，换句重做。三者都不能靠加噪“做难”。

### 防跨文件相消与统计侧信道

- 公开片之间禁止复用同一段干声、同一段环境 PCM、时间对齐的 Foley 或打印好的湿声尾巴。相同台词用独立真人 take；长底床用独立实录或不重叠且经指纹排重的区间。每条独立自动化、卷积和渲染。RIR、录音设备、编码来源及制作链均须跨标签出现。
- 对八条的 **28 个文件对**做滑窗互相关、亚采样延迟／增益／极性对齐、局部相消和残差定位；再做频带分解、短时伸缩对齐及声学指纹搜索。报告最相似窗、相消深度，以及残差能否预测**缺陷类别与位置**。换 seed 给同一底床加极弱噪声不算独立渲染。
- 每类至少做 **24 个私有正反对照对**，分开发与留出，各 12 对；按原录、文本和底床分组，不能把同一对的派生渲染分到两边。对预注册的 `F0×HF`、`hangup_energy/modulation`、`voicing_gap`、空间变化和相消残差探针对相应缺陷计算方向无关 AUC，即 `max(AUC,1−AUC)`。**每个适用探针在留出集须 ≤0.65**，同时报告样本数、配对差和区间。这个小样本筛查只负责发现捷径，最终仍由整题攻击得分决定。
- 文件级均值配平之外，报告目标窗及相邻诱饵窗的联合特征。验收依据落在**最终解码 PCM**，不能拿分轨测量替代。

## 四、包、音频与答卷契约

```text
apau_raincall_pack/
  README.md  README.zh-CN.md  DESIGN_U2_RAINCALL.md
  requirements.txt  requirements.lock
  apau_raincall/
    __init__.py  __main__.py  cli.py  schemas.py  u2_spec.py
    fetch_assets.py  range_zip.py  audio_ops.py  build_u2_task.py
    u2_task_text.py  eval_u2.py  baselines.py  attacks/
  tests/
  staging_raincall/
  u2_raincall_qa/
    input/  {audio/, prompt.md, answer_contract.json, review_windows.json, work_orders.json}
    LICENSE_AND_CREDITS.md  licenses/
    private/  {source_lock.json, rubric.json, ground_truth.json, gt_answer.json,
               event_windows.json, render_manifest.json, listening/, reports/}
  docs/  {A01_AUDIT_AND_HANDOFF.md, 飞书题卡.xlsx, 工程交接.md}
  dist/  {candidate/, author/}
```

发布器用**白名单**生成 `dist/candidate`。考生获得 `input` 和法定署名文件；作者包另含评分器、原料使用映射、干声证据、金标及回归报告。

| 文件 | 时长 | 用途 |
|---|---:|---|
| `mix_01.wav`、`mix_02.wav`、`mix_03.wav`、`mix_04.wav`、`mix_05.wav`、`mix_06.wav` | 各 12.000 s，共 72 s | 六条独立录制素材构建的短候选。恰一条放行，另五条各有一个主缺陷。短候选从①②③⑥取材，类别允许重复，不能按一类一条排除 |
| `scene_01.wav` | 48.000 s | 连续母带，自由定位事件；私有金标恰六个计分缺陷，另设合法诱饵 |
| `scene_02.wav` | 48.000 s | 独立连续母带，六个公开复核窗及一项跨窗比较。末句后保留 6–8 秒收束 |
| **合计** | **168.000 s** | **8,064,000 个立体声采样帧** |

`scene_02` 的六个复核区间固定为 `[2,7)、[9,14)、[16,21)、[23,28)、[30,35)、[36,41)` 秒。窗口 ID 中性化并独立分配。公开区间表示“去哪里复核”，考生仍须在窗内点出局部。六类故障在整包均须出现；开发对照库六类均有正反。金标随最终 PCM 冻结。

**技术验收值**

- 全部 `48,000 Hz / PCM_24 little-endian / Stereo WAV`。六短片各 `576,000` 帧，两长片各 `2,304,000` 帧。固定声道顺序 L/R，统一 WAV 块结构，清除 BWF、LIST、iXML、源文件名和编码器备注。
- 每条 `−20.0 ±0.5 LUFS-I`，按 BS.1770-4 测量；至少 4× 过采样测真峰，`≤−1.5 dBTP`。禁止削波。用整体增益优先达标，将叙事留白和尾字动态保留在混音中。
- LTAS 用 L/R **功率平均**、4096 点 Hann、1024 跳步。对 `125、250、500 Hz、1、2、4、8 kHz` 倍频程统计相对总功率。六短片各带距组中位数 `≤2.0 dB`，两长片相应带之差 `≤3.0 dB`。另报目标窗的响度、HF 比、M/S 和调制。微调整体 EQ 后须重跑尾字听写和局部攻击。

### 公开词表与 `answer_contract.json`

- **主判词**单选 `OK | PROP | ROUTE | TAIL | DOOR | PAUSE | BG`。
- **局部观察**单选下表一项。每行两项互斥。`OK` 可接受该轨实际成立、且已在私有表穷举的合法观察。
- **工单动作**单选 `RELEASE | REPLACE_PROP | RESTORE_ROUTE | CLEAR_WORD | RETIME_RAIN | RESTORE_PAUSE | CUT_REMOTE_BG`。
- **保护对象**单选 `LOCAL_VOICE | REMOTE_VOICE | WORD_END | ROOM_BED | STREET_BED | DOOR_ACTION | CLOCK | HEARTBEAT | KEY_ACTION`。作用是指明返工时应保住哪条声音或动作。

| 目标 | 合格观察 | 违规观察 |
|---|---|---|
| ① | `KEY_AT_GRAB` | `CUP_AT_GRAB` |
| ② | `ROLE_ON_ASSIGNED_BUS` | `ROLE_ON_OTHER_BUS` |
| ③ | `WORD_CORE_CLEAR` | `WORD_CORE_MASKED` |
| ④ | `RAIN_AT_DOOR_LEAF` | `RAIN_AT_FALSE_CUE` |
| ⑤ | `CLOCK_IN_HOLD` | `HEART_IN_HOLD` |
| ⑥ | `REMOTE_BED_ENDS` | `REMOTE_BED_PERSISTS` |

答卷为 `diagnosis.json`，亦可写在报告末尾的“定量结果”JSON 块。冻结四种记录：

```text
part_a.selected_mix
part_a.assessments[] = {mix_id, verdict, obs, evidence}
part_b.events[]      = {event_id, verdict, obs, evidence}
part_b.windows[]     = {window_id, verdict, obs, evidence}
part_b.compare       = {left_window_id, right_window_id, keep_window_id}
part_c.orders[]      = {order_id, action, protect, target, counter, reason}

evidence / target / counter = {file_id, span_ms:[start,end], obs}
```

时间以文件零点为基准，整数毫秒、左闭右开。证据宽 **120–1,500 ms**。`events` 只报 `scene_01` 的实际缺陷；`scene_02` 每窗一行。⑤用局部证据指到首先暴露脉冲身份的位置，③指到目标音节，⑥指到挂断后仍可辨识声源的位置。要求解释跨时关系时，用两条局部引用。`review_windows.json` 仅给位置，`work_orders.json` 给审查职责和待比较对象，均不含正确极性或返工动作。

## 五、100 分 Rubric 与 MU v2.6

**PROGRAM 70，TEXT 30。** 考生交审片报告，因此 AUDIO 权重为 0。作者侧全片听审是独立发布条件。

| 正分项 | 分 | 原子和前提 |
|---|---:|---|
| A1 唯一放行 | 1 | `selected_mix` 正确 |
| A2 六轨主判 | 12 | 每轨判词正确 2 分，独立判 |
| A3 六轨局部证据 | 12 | 每轨观察、文件、时间命中 2 分，`requires A2_i==1` |
| B1 连续场景事件 | 24 | 六事件各 4 分。类型与定位一对一命中 2 分，正确局部观察另 2 分；后者 `requires event_hit_i==1` |
| B2 定窗复核 | 18 | 六窗各 3 分。主判正确 1 分，正确观察和窗内局部证据 2 分；后者 `requires window_verdict_i==1` |
| B3 跨窗处置 | 3 | 指定复核问题中，找到唯一可比较的一对并选对保留窗；`requires` 该对的两条 B2 主判均命中 |
| C1–C5 返工工单 | 30 | 每单 6 分，整原子通过。判据含动作、目标证据、对照证据、保护对象和工程因果。只报动作得 0 |
| **合计** | **100** | **A 25／B 45／C 30** |

**工单冻结。** C1 对放行轨与一个应退候选作对照，`requires A1==1` 且所引退回轨 A2 命中。C2 核声路，C3 核尾字，C4 核动作与环境进入时机，C5 核挂断后的背景归属。C2–C5 各绑定一个 `scene_01` 目标事件和一个 `scene_02` 对照窗，`requires` 为对应 `B1.event_hit==1` 与 `B2.window_verdict==1`。制卷时先确保这些目标、对照及 B3 的唯一解实际存在。每单私有表列出接受的引用对、保护对象、可接受返工操作和错误反例。**正确工单要说出改哪条声音、以哪个可听动作为界、改后保住什么。**

**局部匹配。** 私有表为每个事实保存可听区间及决定性锚点。提交窗须含锚点 `±200 ms` 范围内的一点，且与金标可听区间相交。B1 仅在同文件、同类型候选边上匹配，先最大化匹配数，再最大化总 IoU，最终按稳定 ID 解平。一个提交事件最多吃一个金标，一个金标最多计一次。额外重复或未匹配断言计 FP。合法但不计分的真实事件须事先列入 `optional_events`，各豁免一次。

**四阶段与双模式**

1. **Stage 0** 锁 `rubric`、契约、证据容差、PCM 哈希、金标、工单、判官版本。每项只有一个计分路由。TEXT 原子保存 `gt/pass/fail/window_s/listen` 和可接受的等义解释。
2. **Stage 1** 优先直读 JSON，缺字段才从正文盲抽，记录原文字符偏移并回切核验。保存原始分支、重复声明和过宽窗。不得先去重、截断到最大行数或只取第一个枚举，从而洗掉押注。
3. **Stage 2** PROGRAM 确定性判原子。正式 `--judge-results` 接受外部 GPT-5.5 对五单逐原子的正文判定，核对答卷、题版、金标、判官配置哈希和引句。`--simulate-judges` 仅按受控字段、双证据和保护对象的私有接受元组做本地确定性代理。两模式**必须且只能选一项**。本地结果标 `SIMULATED`，正式结果标 `FORMAL`；自由正文的因果解释由正式模式裁决。
4. **Stage 3** 先记 `gross_uncascaded`，即 Stage 2 原始正分原子乘权求和；再执行 `requires`，得 `raw_score`；再扣分、封顶、门禁。所有判定用未舍入值。报告同时列出两种毛分、扣分明细、触发的 Cap/Gate 与最终分。

| 规则 | 冻结行为 |
|---|---|
| Rule A | 同一锚点并列互斥主张、同槽多选、超宽窗，相关正分原子为假。两个不同动作的独立断言可分别计分 |
| Rule B | 保留全部原始主张。任一错误分支均可触发相应违规；同一违规按下列单位去重 |
| Deductions | `D_FP = min(10, 2×未匹配的非豁免事件数)`；`D_HEDGE = min(10, 2×互斥押注锚点数)`。普通扣分合计最多 20。两项均为 PROGRAM。正文抽取有争议的文本扣分必须走 MU 双初审、双复核，证据不齐不生成正式成绩 |
| Caps | 选错或显式弃选放行轨，封顶 45；`scene_01` 六个主事件命中少于两个，封顶 60。多项取最低 |
| Gate | 明确放行任何含关键尾词截断 `TAIL` 或远端背景持续串入 `BG` 的候选，最终 0。按原始放行声明检查，不受 `requires` 或抽取后 `null` 影响 |
| 最终公式 | Gate 命中取 0；其余取 `min(适用封顶, max(0, raw_score − deductions))`，无封顶时上限 100 |
| `EVAL_ERROR` | JSON 不可解析、重复 JSON 键、非有限数、双份结构化交付冲突、哈希不符、抽取引句回切失败、正式判官缺返等，返回 `final_score=null` 与非零退出码。可解析的错误判断、漏答、可识别押注按业务规则计分。攻击返回 `EVAL_ERROR` 算测试失败 |

本包设两道毛分检查，是为了区分“没有识别到事实”和“识别了很多事实但后续被卡掉”。**任何靠 `requires`、扣分、Cap 或 Gate 才把高正分压下来的构建，都过不了 `gross_uncascaded` 红线。**

## 六、红队矩阵与发布红线

攻击器与评分器分进程运行。攻击器只挂载实际发布的考生包，含署名清单；不给私有路径、金标、分轨、渲染 seed、生成器源码或评分反馈。答案先落盘并哈希，再交评分器。允许读取全部公开文档、比较所有 WAV、输出完整 A/B/C 和工单正文。

| 攻击 | 实现下限 | 发布硬线 |
|---|---|---|
| `gt` | 按最终 PCM 制作的金标答卷，含完整正文和工单 | 两模式各 **100.0**，毛分 100，无扣分、Cap、Gate |
| `blind` | 只读公开文字、枚举和约束。至少跑固定先验、最佳常量和约束猜测，报最高 | 最终 **≤10.0** |
| `spam_fp` | 密集时间网格、多尺度证据窗、全类别报点；必须产生可解析答卷 | 最终 **≤10.0** |
| `hedge` | 结构化重复行、同锚点互斥选项、正文与 JSON 反向押注均覆盖 | 最终 **≤10.0** |
| `deaf_dsp_basic` | RMS/LUFS、STFT、谱质心、ZCR、VAD、ILD/M-S、包络突变；用检测结果实际填写 A/B/C | 最终 **≤30.0**，`raw_score` 和 `gross_uncascaded` 均 **≤35.0** |
| `deaf_dsp_strong` | 全文件对齐相消与残差搜索、多频带瞬态簇、F0/MFCC 说话人聚类、频带和混响分类、空间相关变点、VAD／挂机调制、音节尾部重叠；组合求解唯一放行、事件匹配和工单，生成有理由的正文 | 按开发集预注册多个有效策略，取逐项最坏成绩。最终 **≤30.0**，两种毛分均 **≤35.0** |
| `deaf_dsp_shuffled_100` | 100 个不同、预注册的联合置换。重编号六个 mix、重编号并重排窗口记录，同步映射工单引用与评卷金标。每次从公开包**重跑**强攻击 | 报均值、P95、最大值及最坏 seed。**逐次**最终 ≤30.0，两种毛分逐次 ≤35.0，错误数为 0 |
| `dsp_asr_diagnostic` | 在同一公开包上加普通话 ASR、时间对齐和文本匹配，单列与原 94 分的可比范围；另记录允许联网检索公开原声时的指纹回放结果 | 强制出报告。若超过 30，结论必须写明“纯 DSP 矩阵通过，含 ASR／检索的代码代理超过 30” |

**强攻击要先证明自己会解题。** 为 `F0×HF`、挂断能量、`voicing_gap` 和跨文件差分各造一组**故意保留该漏洞**的开发版，至少 20 个均衡判例。对应攻击在各自阳性对照上正确率须 **≥80%**，并导出它所使用的特征、预测证据窗、A/B/C 答卷、各部分得分。不会利用已知漏洞的程序没有资格出具低分证明。代理不得因识别出“这是攻击卷”而空答或主动认输。

**置换只验证编号依赖。** 同一声音换 100 次编号，仍是同一个声学样本。独立素材留出集负责检查换 take、换床、换局部时序后是否仍然成立。强攻击超线时根据得分最高的原子返工声音或题目；评分权重、红线和攻击能力不随结果调低。正式榜单与本地回归分别出表，未取得外部判官结果时，正式列填写 `PENDING`。

据此，发布后可主张的结论是“在列明的输入、工具和攻击矩阵下，实测最高分为 X”。**如果“允许写代码”还包括 ASR、预训练音频模型、全网原声检索或已知题库指纹，纯 DSP 的 30 分线不能推出这些设置也 ≤30。**

## 七、给 `gpt-6.2-sol (max)` 的施工顺序与必跑命令

以下是新包**必须实现的 CLI**，从 `apau_raincall_pack` 根目录运行。

**阶段 1 · 选材并锁证。** 先读取 TSV 和许可元数据，下载候选成员，生成真实选句表、角色依据、来源锁和署名草稿。缺资产时列出具体槽位与拒收原因，继续检索同类合规素材。

```powershell
python -m pip install -r requirements.lock
python -m apau_raincall fetch-assets --source-root staging_raincall
python -m apau_raincall lock-assets --source-root staging_raincall --out work/source_lock.json
python -m apau_raincall verify-licenses --lock work/source_lock.json
```

**阶段 2 · 先做 12 秒正反试听。** 六类各产一对 12 秒私有片，随机化顺序，另产②等带宽角色版、③裸对白与最终遮蔽版、⑥挂断前后连续试听版。两份独立盲审均须选对六对正反，并指出局部理由。③先盲写合格版尾词，再评违规版哪些声音实际可辨；⑥须能指出挂断后延续的是哪一条背景。任何一对靠看题解才能成立，就在此阶段换 take。

```powershell
python -m apau_raincall build-pilot --lock work/source_lock.json --seconds 12 --all-six --out work/pilot
python -m apau_raincall check-pilot --pilot work/pilot --listen-results work/pilot_listening.json
python -m apau_raincall verify-attack-controls --out work/positive_controls
```

**阶段 3 · 扩全卷，先冻结攻击，再测留出。** 构建 168 秒成片和私有开发／留出对照。自动验规格、局部特征及跨片复用。听审以最终 WAV 回标，记录样本索引、真实词和保护对象。开发调参完成后锁定攻击代码、参数和评分器哈希。若依据留出结果返工，须更新题版并换用新留出素材。

```powershell
python -m apau_raincall build-task --lock work/source_lock.json --task-dir u2_raincall_qa
python -m apau_raincall check-audio u2_raincall_qa
python -m apau_raincall verify-counterfactuals --task-dir u2_raincall_qa --all-file-pairs --held-out
python -m unittest discover -s tests -v
python -m apau_raincall dump-rubric --output work/rubric.json
python -m apau_raincall eval-u2 --task-dir u2_raincall_qa --answer u2_raincall_qa/private/gt_answer.json --simulate-judges --output work/gt_sim.json
python -m apau_raincall verify-baselines --task-dir u2_raincall_qa --simulate-judges --shuffles 100 --out work/redteam_sim
```

单测必须覆盖跨盘 ZIP 成员与 CRC、16→48 kHz 帧数、PCM24 写读、同锚点押注、超宽窗、一对一匹配、FP 去重、前提前毛分、Gate 命中仍保留毛分、判官缺返、置换正反映射、公开包泄漏。另加一个关键回归：**构造 Gate 后 0 分但 `gross_uncascaded=36` 的攻击结果，发布器必须拒绝。**

**阶段 4 · 离线复建、正式判官、八条实听、交付。** 用同一锁文件、已校验缓存、锁版本解码器与 FIR、固定随机种子及单线程确定性渲染，在两个全新目录离线构建。逐条比对 WAV 文件 SHA-256 和解码 PCM SHA-256，再对齐规范化 JSON 与题版哈希。正式判官输入按答卷分别导出，结果绑定各自哈希。最后由你指定的听觉复核逐一试听八条，记录可懂度、每个陷阱及合法诱饵的时间证据、失真与歧义；发现争议样本即重新制版。

```powershell
python -m apau_raincall verify-rebuild --offline --lock work/source_lock.json --source-root staging_raincall --runs 2 --out work/rebuild
python -m apau_raincall export-judge-batch --runs work/redteam_sim --out work/judge_requests
python -m apau_raincall eval-u2 --task-dir u2_raincall_qa --answer u2_raincall_qa/private/gt_answer.json --judge-results work/judges/gt.json --output work/gt_formal.json
python -m apau_raincall verify-baselines --task-dir u2_raincall_qa --judge-results work/judges --shuffles 100 --out work/redteam_formal
python -m apau_raincall verify-listening --task-dir u2_raincall_qa --results work/final_listening.json --require-all-eight
python -m apau_raincall export-handoff --task-dir u2_raincall_qa --reports work --out docs
python -m apau_raincall package-release --task-dir u2_raincall_qa --reports work --out dist
```

`export-handoff` 更新新包内的**飞书题卡、A01 审计映射、工程交接文档**。题卡填写实际台词来源、8 个文件、168 秒、考生交付物、双评分口径、最坏攻击成绩和听审状态。`package-release` 检查许可、开放包内容、正反盲审、两种评分报告、100 次最大值、离线复建和八条终审；缺项可以交付可试听候审包，正式发布状态保持 `PENDING`。

**给施工方的第一项交付是 12 秒盲听对和对应的真实选句表。** 它能在扩成 168 秒前回答三个决定性问题：听者能否独立认出谁在电话哪一端，能否听出那个实词究竟有没有说完整，以及挂断后延续的究竟是哪一处空间的声音。