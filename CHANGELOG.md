# 更新日志

## 1.3.0 - 2026-08-22

### 主要功能

- 将自然回复从“文字发送后补一条聚合语音”改为整批媒介选择：一次回复只发送完整文字批次或一条 QQ 语音。
- 新增发送前原位替换链路；用户明确要求语音、唱歌、朗读或声音表演时直接选择语音，`frequency` 命中时也以语音替代整批文字。
- 默认策略改为 `requested`；保留 `never / appropriate / requested / frequency / always` 五档及可调概率、情绪、情景、推理和 SoX 参数。

### 细节

- 在 Replyer 完整正文进入后处理前完成策略、TTS、SoX 和 WAV 暂存；全部成功后才关闭本批次的文字切分，准备失败或超时则原样发送文字。
- 在 `send_service.after_build_message` 的 EARLY 阶段注入标准 Base64 `VoiceComponent`，早于智能分段插件；组件正文保留完整回复供 Maisaka 历史使用，NapCat 只编码一条 `record`。
- `send_service.after_send` 只提交已注入语音产物的 `sent / failed` 终态，不再从普通文字启动 TTS；缺失回执或卸载中断记为 `interrupted`。
- `appropriate` 增加声音必要性的硬约束；普通问候、安慰、祝贺、亲密交流和明显情绪本身不再视为语音理由。
- 新增 `delivery.replacement_prepare_timeout_seconds`；富媒体回复固定保留原批次，避免语音替换时丢失图片、表情或 @。
- 语音已经注入后的平台投递失败只记录失败，不自动补发文字，避免 Planner 重试造成双发。
- READY 计划与投递中 lease 使用原子状态转换，允许同一聊天流存在多个精确匹配的并发回复，并在配置热更新或卸载时阻止旧代次语音发布。

## 1.2.0 - 2026-08-21

### 主要功能

- 新增最终 WAV 短期产物仓；`voiceurl` 与 Base64 均在 QQ 投递前原子提交同一份 SoX 后音频及 JSON sidecar。
- 新增有界结构化生命周期日志，按 artifact ID 追踪暂存、成功、失败、取消、旧配置跳过与清理结果。

### 细节

- sidecar 记录 SHA-256、体积、消息关联、配置代次、情绪 profile、scene、SoX 和 transport，不保存聊天或回复正文。
- 默认保留 15 分钟、100 个产物及 512 MiB；NapCat 保护期内不提前删除，保护期结束后按创建时间执行过期与配额清理。
- `/voice_status` 增加产物目录、数量、体积、保护数量与最近产物，投递失败和任务取消也保留最终 WAV 供短期诊断。
- 暂存失败时停止该条语音投递，避免产生无法关联文件和日志的 QQ 语音。

## 1.1.0 - 2026-08-21

### 主要功能

- 新增 `never / appropriate / requested / frequency / always` 五档自然语音策略，默认由聊天情景决定是否补发语音。
- 通过用户入站、命令识别、Replyer 后处理前、最终发送成功四个 Hook 关联真实回复；按入站消息 ID 隔离群聊上下文，概率与模型判断按逻辑回复执行一次，多段文本复用同一结果并逐段续期。
- 新增语音包清单，支持按上下文自动选择多个情绪参考 profile；德蕾琪娜默认启用 `neutral / happy / sad`，保留 `surprised` 供固定模式使用。
- 新增 `speech / singing / audiobook / asmr / stage` 五种表达情景；语音频率、情绪与 scene 共用一次自然分类，情景结果会调整 GPT-SoVITS 有效推理参数。
- 新增可选 SoX/SoX_ng 场景母带处理，在合成后、QQ 投递前执行固定 allowlist，并完整复验输出 WAV。
- 训练管线作为可选 Git submodule 接入，运行时插件不依赖训练环境。

### 细节

- 开放语音预期、情绪预期、分类模型、置信度、超时、概率、请求/拒绝正则以及 GPT-SoVITS 推理参数。
- 开放情景预期、允许场景、场景参考映射与 SoX binary/位深/profile override；默认不自动选择 `singing`，并明确文本 TTS 不生成旋律。
- 语音包固定选中的权重、参考音频、精确提示词、文件大小与 SHA-256，并支持训练管线产出的相对路径资产。
- strict v2 可选 `rendering` 绑定场景目录、支持范围、情景参考映射和 profile 采样覆盖，同时拒绝携带本机 SoX 命令或任意 effects。
- 严格训练包使用 schema v2，端到端绑定数据集、训练计划、权利声明、评测选择和 checkpoint 哈希；现有 schema v1 仅作为 legacy 本地包兼容读取并明确告警。
- strict v2 资产始终执行 SHA-256 校验，不允许通过兼容配置关闭完整性门禁。
- 独占 API 在 Runner 的 5 秒关停期限前升级为强制结束；即使卸载任务被取消也会完成回收，避免热重载留下占用端口或 CUDA 的孤儿进程。
- Planner 正文仍只作为内部推理；插件只朗读 Replyer 后处理并成功发送到 QQ 的最终 TextComponent。
- 情绪分类失败不会破坏已触发的 `always / requested / frequency` 语义；`appropriate` 情景判断失败时保留纯文字。
- 配置更新区分待发布与活动代次；新服务验证成功后才原子生效，失败保持关闭，切换为 `never` 或禁用还会阻止在途旧推理继续投递语音。
- 后续分段必须关联原始目标或上一条成功消息，降低同流第三方 `typing` 文本被误吸收的风险。
- 补齐“请语音回复一下”“只用文字回复”“text only”等中英文请求与拒绝规则，自动情绪模式强制默认 profile 本身可自动选择。

## 1.0.0 - 2026-08-21

### 主要功能

- 接入本地 GPT-SoVITS `api_v2.py`，默认固定德蕾琪娜 v5 评测胜出的 GPT e6 + SoVITS e4 权重。
- 监听 QQ 已成功发送的最终文本，在后台串行合成并补发 QQ 语音。
- 支持本机 `voiceurl` 与跨主机 Base64 两种 NapCat 语音传输方式。

### 细节

- 独占 API 进程使用插件运行时配置，不修改 GPT-SoVITS 工作树中的全局配置或权重记录。
- 加入模型与参考音频 SHA-256 校验、API 就绪探针、WAV 校验、队列限流、消息去重和临时文件清理。
- 提供 `/voice_status`、`/voice_test`、`/voice_reload` 三个管理员命令。
