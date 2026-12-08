# RainCall 素材复核记录

## 已核实的环境实录

- 森林轻雨和远雷，原件由 kvgarlic 使用一对 Sennheiser ME66 实录。48 kHz 原生双声道，110.137 秒。[Commons · revision 597175619](https://commons.wikimedia.org/w/index.php?oldid=597175619)
- Browne Lake 雨晨，原片拍摄地点和天气与文件说明一致。原生双声道 48 kHz，提取原声得到 59.02 秒。[Commons 原件说明](https://commons.wikimedia.org/wiki/File:Overlooking_Browne_Lake_on_a_Calm_Rainy_Morning_in_Late_Autumn.webm)
- Dannigkow 的 Storm Paul 雨风，原片画面可见雨幕。原生双声道 44.1 kHz，39.184 秒，使用区间短于 48 秒。[Commons · revision 1045857341](https://commons.wikimedia.org/w/index.php?oldid=1045857341)

Urban Street on a Rainy Afternoon 的 FLAC 编码有双声道，数个区间的声道差功率接近 PCM16 的量化底，低频到中频的相关系数接近 1。锁为现场雨街窄声素材，三条合格立体声雨床的统计和时长未计入该来源。Medium Shower Accompanied by Thunders 实测为单声道。Sonoma 候选文件的原件只有视频流。

## 真实电话线路提示

- FSD50K dev **328188**，foongaz，*Occupied Signal Telephone*，CC0-1.0。归档解码为 44.1 kHz 单声道。实测九次约 425 Hz 的电话忙音脉冲，间隙 RMS 百分位约 −85 至 −82 dBFS，脉冲内可见谐波和旁峰。CRC32 为 `1c640a6a`。SHA-256 为 `a5240e434f932e7e87238992039ef3cb7816c0899e9dc6b2a68277d171300c4a`。[Freesound](https://freesound.org/people/foongaz/sounds/328188/)
- FSD50K dev **188693**，are16ocean，*out of service_europe.mp3*，CC0-1.0。作者说明为真实 VoIP 呼叫中的线路不可用提示。归档有约 950、1400 和 1800 Hz 的分段信号及录音／编码间隙。CRC32 为 `ef71823d`。SHA-256 为 `33fb99b558652d5e67cb72aae112b68e8fce373a3d08774f312da5ebbfca9534`。[Freesound](https://freesound.org/people/are16ocean/sounds/188693/)

两个条目均经 Zenodo 4060432 的六卷开发音频 ZIP 范围读取。读取器逐请求校验 HTTP 206、Content-Range、响应长度和归档版本。中央目录定位、成员 CRC32、原件与解码 PCM 的 SHA-256 保存在锁表。声学检查记录在 `busy_acoustic_inspection.json`。真人盲听仍待复核。

拒收 FSD50K 178820、178821、164404。作者分别说明用 Audacity 或 SoX 制作。45720 和 45721 的描述缺少独立录制出处。188695 是通话内信号，137774 是含静电的循环拨号提示。这四条只保留在候选取证记录。

## 第一阶段电话来源排查

FSD50K eval 标签、标题、描述和标签词对照后，明确记录的是拨号、回铃、摘机、挂机及手机提示。电话样本中确认实际线路提示的包括 FSD 119849 和 261838。它们的源作者分别说明手持电话开机／拨号与真实通话尝试／回铃。

Commons 的 Call-progress tones、Busy signal 与跨语言检索中，可查忙音的部分为软件制作示例。其余候选中出现公共领域描述但没有 CC0 URL，或原始 URL 为 CC BY-SA 3.0、CC BY-SA 4.0。US dial tone / JA dial tone 虽有 CC0 链接，文件页没有证明它是录得的忙音。Wikimedia 技术博物馆的实录候选明确记录的是拨号盘与电话机机械动作。

以西语、法语、波兰语、德语、日语、中文及英语的 busy／engaged／reorder 词查找，新增候选包括 France 线路录音、合成版法国忙音和儿童玩具电话。法国线路版本标 CC BY-SA 3.0，法国合成版标 CC BY-SA 4.0，玩具录音未提供 CC0 URL。

- [Commons Call-progress tones](https://commons.wikimedia.org/wiki/Category:Call-progress_tones)
- [FSD50K 原始发行](https://zenodo.org/records/4060432)

## RIR 与声线

OpenSLR ZIP 的 README 明列 Aachen 测量数据，项目页声明 SLR28 采用 Apache 2.0。归档中发现的 pointsource_noises/LICENSE 属于其它子集。采用了带官方 MIT 标签的 Aachen 原始发布作为额外权利证据，未经充分证实的 RWCP 与以 simroom 命名的条目排除。OpenSLR 选中的测量目录没有 NOTICE。

对白沿用 16 kHz 真人普通话 FLEURS 录音。voice_identity_evidence.json 保存嵌入模型、同组和跨组余弦统计。第二阶段撤下两条有截取或文本问题的营地句，重取清醒句尾。更新后的片对使用整段连续原录，保留干声、末尾声学量测和本地 ASR 字符线索。两位独立听审仍需确认声线与各段配戏。

TAIL 的新版留出对照另用 12 个互异 FLEURS 文本与录音，以及 7 条 CC0 雨景实录的官方 Freesound HQ 预览。预览为 44.1 或 48 kHz 双声道，左右声道的电平与相关量测保存在来源锁。Freesound 文件页与 FSD50K 发布的背景资料分别保留，逐项核验许可。该批素材仅用于作者侧留出。

第七版 TAIL 刷新了留出素材。重新选取 17 条互异的 FLEURS 开发／测试读句，使用其中 12 条，并锁定 6 条新雨景实录的官方双声道预览（86344、91113、117625、157433、159761、352419，均为 CC0-1.0）。开发组与留出组的原录哈希、文本 ID 和房间脉冲响应分离。碰响采用真实撞击及后续的摩擦、金属碰撞。两侧使用相同的动态处理，并在 150–250 ms 的核心遮蔽范围及 40 ms 以内的收尾重叠范围内配时。

第八版重新取用 FLEURS 中 24 条之前未使用的读句，以及 8 条原生双声道雨景的官方预览（236292、188681、380153、427549、363252、398741、328995、200972）。八条预览均为 CC0-1.0。撞响期间对两侧对白采用同一条有界增益曲线，衰减与真实碰响同时进入，干声的相位和连续性按原录保存。公开母带的撞响重新对齐，另在 `check_audio.json` 保存三处遮蔽和一处合格释放的有声重叠量测。
