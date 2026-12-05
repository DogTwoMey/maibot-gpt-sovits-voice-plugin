# GPT-SoVITS QQ 语音插件

让 MaiBot 在每个完整 Replyer 回复中先选择“文字”或“语音”。用户明确要求语音、朗读、唱歌或声音表演时可以直接发声；可选概率模式命中时，也用按句依次发送的 QQ 语音替代整批文字。日常使用不需要命令，通过语音插件与 QQ 适配器的有序动作链路投递。

## 实际链路

```text
用户消息
  -> chat.receive.after_process：只记录当前用户自己的顶层文本
  -> chat.command.before_execute：命中命令时按真实消息 ID 移除该快照
  -> Planner 调用 reply 工具
  -> maisaka.reply.before_post_process：对完整回复执行五档媒介策略 + 情绪 profile + scene
  -> 独占 GPT-SoVITS api_v2.py POST /tts
  -> 可选固定 allowlist SoX 场景母带
  -> 原子暂存最终 WAV + JSON sidecar + 有界 JSONL 生命周期日志
  -> 准备成功：关闭本批次文字切分；失败/超时：原完整文字继续发送
  -> send_service.after_build_message EARLY：在智能分段前原位替换为有序语音组件
  -> NapCat Adapter -> OneBot record -> QQ 语音
  -> send_service.after_send：记录各 WAV 的投递终态；失联投递记为 interrupted
```

Planner 正文属于内部推理，不会直接发给用户，因此插件不会朗读或泄露 Planner 思考。媒介策略以完整 Replyer 回复为单位执行一次；TTS 按完整句子分别执行，每句保持一种情绪；语音命中后不会再产生该批次的首段或后续文字，QQ 客户端自身显示的语音转写不属于机器人补发。QQ 语音不能作为引用回复，因此语音替换会移除引用组件，但完整回复正文仍保留在内部历史中。群聊上下文按 Replyer 实际回复的入站 `message_id` 精确关联，不会把同群另一位用户刚发的“要/不要语音”套到当前回复。

## 自然语音频率

在 `config.toml` 或 MaiBot 插件配置中修改 `policy.mode`：

| 模式 | 行为 |
| --- | --- |
| `never` | 从不发送自动语音 |
| `appropriate` | 仅当声音本身承载文字无法替代的信息时，由 MaiBot `utils` 模型选择语音 |
| `requested` | 默认；只有用户当前消息明确要求语音、朗读、唱歌等声音表达时选择语音 |
| `frequency` | 以 `frequency_probability` 对每个完整逻辑回复做一次稳定概率抽样，命中后整批替换 |
| `always` | 每个符合长度和平台门限的纯文本 Replyer 回复都由语音替代 |

用户明确说“不要语音”“只用文字回复”或 “text only” 时，拒绝规则优先于所有发声触发；“请语音回复一下”“唱一段”“读给我听”等明确要求会直接触发 `appropriate`、`requested` 和 `frequency`。请求与拒绝表达可通过 `request_patterns`、`deny_patterns` 调整。`frequency` 的抽样对同一逻辑回复保持稳定，不会因为智能分段或重试重复掷骰。

`appropriate` 的主要高级参数：

- `expectation`：声音必要性硬门槛之外的附加预期；普通问候、安慰、祝贺、亲密交流或明显情绪本身不会触发；
- `decision_model`、`decision_temperature`、`decision_max_tokens`：MaiBot 决策模型任务与采样参数；
- `minimum_voice_confidence`：低于该置信度时保留纯文字；
- `context_ttl_seconds`、`reply_window_seconds`：用户消息、完整回复和发送前替换计划的关联窗口。

`delivery.replacement_prepare_timeout_seconds` 控制媒介决策、TTS、SoX 与暂存的总等待时间。任一步失败或超时都不会改写发送消息，原完整文字批次会自然继续。附加表情跟随整批媒介选择：语音命中且准备成功时，文字、表情和引用一起替换为按句发送的独立语音；未命中或准备失败时保留原批次。含图片或 @ 的回复保持原样。

每个完整句子独立合成、独立母带，并按原文顺序逐条发送。少于六字的短语气句与邻句连读，避免碎片。全部音频准备成功后才替换原正文；投递中途失败停止后续发送，批次未完成时各段记为结果未知，不自动重发。

## 选择已训练模型

在 WebUI 插件配置的“语音包 → 当前模型”中选择候选模型并保存，插件会热加载对应的完整语音包。“候选模型”使用列表表单，每项填写模型名称和训练管线产出的 `voice-bundle.json` 路径，可直接添加、编辑、删除和排序。每个实例独立维护列表；添加后保存并重新打开配置页，新模型会出现在下拉选项中。删除当前模型前先切换到另一项。

选择“自定义语音包”时使用 `bundle.manifest_path`，兼容已有配置。候选模型统一携带 GPT/SoVITS 权重、情绪参考、文本语言和推理参数；切换会清理尚未发送的旧配置语音，并校验新包资产。模型加载失败会记录在日志和 `/voice_status` 中。

语音目标语言取自包内默认参考的 `prompt_lang`。日语、英语、韩语模型会向 Planner 和 Replyer 注入目标语言要求，并在合成前一次性逐句翻译；各句顺序、情绪和语速保持对应。合成入口检查目标语言字符并固定对应的单语言模式，译文异常时停止语音准备。文字回复继续使用对话语言。本地合成脚本不调用聊天模型，须直接提供目标语言文本。

## 情绪、表达情景与推理参数

`emotion.mode="auto"` 会在语音包允许的参考 profile 中选择情绪；`fixed` 始终使用 `default_profile`。可调整：

- `allowed_profiles`：允许自动选择的 profile；
- `expectation`：角色应如何表达情绪；
- `minimum_confidence`：低置信度时回到 `default_profile`；
- `default_profile`：固定情绪或自动分类不确定时的参考音频；自动模式下必须同时列入 `allowed_profiles`，且语音包须标记 `auto_enabled=true`。

当前德蕾琪娜语音包自动开放 `neutral`、`happy`、`sad`。`surprised` 仍保留在包内，但当前统一评测中容易误判成悲伤，因此默认 `auto_enabled=false`；需要时可设为 `emotion.mode="fixed"`、`default_profile="surprised"` 人工使用。

`scene` 与情绪是独立轴：情绪决定参考 profile，scene 决定语速与采样形态，并可进一步选择场景专用参考。`scene.mode="auto"` 与语音频率、情绪共用同一次模型调用；`fixed` 始终使用 `default_scene`。

| scene | 用途 | 相对默认推理变化 |
| --- | --- | --- |
| `speech` | 自然日常对话 | 保持基准参数 |
| `audiobook` | 稳定、略慢的长篇叙述 | `speed_factor=0.98`，更保守采样 |
| `asmr` | 轻声、耳语、亲密低语 | `speed_factor=0.97`，更低随机性 |
| `stage` | 戏剧化、宣告、舞台表达 | `speed_factor=1.02` |
| `singing` | 配合已有演唱参考的保守声乐表达 | 默认不参与自动选择 |

GPT-SoVITS 文本推理不会生成旋律或乐谱时序；没有演唱参考时，`singing` 仍是朗读韵律。可用 `allowed_scenes`、`expectation`、`minimum_confidence` 和 `reference_profiles` 调整自动场景与部署侧参考映射。语音包 strict v2 若带 `rendering`，其 scene→情绪 profile→实际参考映射优先，避免插件重新猜训练评测结果。

`inference` 还暴露 `top_k`、`top_p`、`temperature`、`text_split_method`、`speed_factor`、`fragment_interval`、`seed`、`parallel_infer`、`repetition_penalty` 等 GPT-SoVITS `api_v2` 参数。

每次合成都先生成独立 `RenderingPlan`：完整回复按 `。！？!?` 标记换行，保留标点、闭引号及句内逗号；默认 `cut0` 由上游消费这些换行。已配置的其他 `cut*` 方法仍可显式使用。随机 `seed=-1` 在计划生成时固定为实际种子。

语音包 v1/v2 都支持可选顶层 `inference`；已有 `rendering` 结构可用于参考映射。有效参数依次应用：插件 `inference` → `rendering` 参考采样覆盖和内置场景变换 → 包内 `inference.defaults` → `inference.profiles[实际参考]` → `inference.scenes[场景]`。包内覆盖都是绝对值；发布评测模型时应填齐各场景的有效参数，让部署直接复用评测结果。

```json
"inference": {
  "defaults": {"top_k": 20, "top_p": 0.96, "temperature": 1.0, "speed_factor": 1.0, "text_split_method": "cut0", "seed": 2333},
  "profiles": {"neutral": {"temperature": 0.9}},
  "scenes": {"speech": {"speed_factor": 1.0}, "asmr": {"speed_factor": 0.97}},
  "text_replacements": {"德蕾琪娜·挽昼": "德蕾琪娜挽昼"}
}
```

前三个对象支持现有 `InferenceConfig` 的字段，加载时校验类型、范围及 profile/scene 名称。`text_replacements` 为一次性字面替换；显式空对象保留全部姓名连接号，省略时保留现有角色姓名兼容规则。

### 可选 SoX 场景母带

SoX 默认关闭。启用后，插件只执行内置 `speech / singing / audiobook / asmr / stage` allowlist，不从语音包或聊天文本接收可执行参数：

```toml
[postprocess.sox]
enabled = true
binary = "D:/Tools/sox_ng-14.8.0.1/sox_ng.exe"
output_bits = 16
profile_override = "auto"
```

`profile_override="auto"` 跟随模型选择的 scene；其他值只建议用于诊断。SoX 使用无 shell 子进程，输出会再次校验 WAV 结构、体积、位深、采样率、声道、时长和削波。启用后找不到二进制、出现非零退出或复验失败时，本条语音计划不会提交，原文字批次仍会发送，错误会出现在日志和 `/voice_status`。

## 短期产物追踪

每次 GPT-SoVITS（含可选 SoX）得到最终 WAV 后，插件都会先原子提交一组同名产物，再尝试 QQ 投递。自然回复替换与管理员直测共用这条路径；投递失败、回执失联、任务取消或配置代次已经变化时，WAV 仍保留并在 sidecar 中标记 `failed / interrupted / cancelled / skipped_stale`。

默认目录为 MaiBot 运行目录下的 `voice_artifacts`：

```text
voice_artifacts/
  <artifact_id>.wav       # 实际交给 NapCat 或编码为 Base64 的最终音频
  <artifact_id>.json      # SHA-256、字节数、profile、scene、消息关联与发送结果
  events.jsonl            # 结构化生命周期事件
  events.jsonl.1          # 达到上限后的上一轮日志
```

JSON 和日志保存 `stream_id / message_id / turn_id`、字符数、配置代次、profile、scene、SoX、transport、SHA-256 和结果。新产物的 `trace.rendering` 还保存 `bundle_id`、GPT/SoVITS/参考音频哈希、实际请求参数、实际种子、目标和参考文本哈希，以及稳定 `request_sha256`；正文和本地模型路径不写入该快照。默认保留 900 秒，最多 100 个产物、WAV 与 sidecar 合计 512 MiB；可调整：

```toml
[artifacts]
retention_seconds = 900.0
max_artifacts = 100
max_total_bytes = 536870912
event_log_max_bytes = 2097152
```

`delivery.file_cleanup_delay_seconds` 是 NapCat 读取 `voiceurl` 文件的最短保护窗口。清理器不会在发送中或保护期内提前删除文件；若保护中的产物暂时超过配额，会在窗口结束后按创建时间淘汰最旧产物。暂存失败会阻止该条语音发送，避免出现无法追踪的投递。

## 语音包边界

运行时插件只消费一个 `voice-bundle.json`，不导入训练代码，也不猜测“最后一个 checkpoint”。语音包固定：

- 明确选中的 GPT 与 SoVITS 权重；
- 模型版本和 `api_v2` 契约；
- 每个参考 profile 的音频、逐字提示词、语言和适用描述；
- 可选的安全 `rendering`：scene 目录、支持范围、场景参考映射与 profile 采样覆盖；
- 文件字节数与 SHA-256；
- 训练管线生成时附带的来源、选择、权利与分发声明。

默认本机包位于：

```text
D:\voice-dataset-pipeline\workspaces\dracaene_sunbringer\bundles\dracaene-v5-e6-s4\voice-bundle.json
```

它使用 2026-08-21 统一评测选中的德蕾琪娜 GPT e6 + SoVITS e4（`v2ProPlus`），推理默认值为 `zh / cut0 / top_k=20 / top_p=0.96 / temperature=1.0 / speed_factor=1.0 / seed=2333`。角色训练工作区与运行时语音包统一维护在 `D:\voice-dataset-pipeline\workspaces\dracaene_sunbringer`。

这个既有本地包按 `legacy schema v1` 兼容读取：模型与参考音频仍执行长度和 SHA-256 校验，但因为原训练已完成且本任务不能替用户补写权利声明，它不会伪装成具备完整审计链的严格包，加载时会明确告警。它没有 `rendering`，因此先使用插件内与管线一致的 scene 参数，不做场景参考重映射。训练子模块新生成的包统一使用 `strict schema v2`，并额外强制 rights、provenance、相对路径和完整文件白名单；`rendering` 可选，一旦存在则严格拒绝 SoX binary、enabled 或任意 effects。

模型和参考素材不会提交进插件仓库。插件启动前会检查文件长度和 SHA-256，防止路径写错后静默加载预训练模型；strict v2 即使把 `bundle.verify_hashes` 设为 `false` 也会强制哈希校验，只有 legacy v1 允许显式关闭。换模型时应由训练管线生成一个新包，再修改 `bundle.manifest_path`。

## 安装与运行

1. 将本仓库放入 MaiBot 的独立插件目录。
2. 确认 `D:\GPT-SoVITS\.venv\Scripts\python.exe`、`D:\GPT-SoVITS\api_v2.py` 和配置的语音包存在。
3. 如需母带处理，安装 SoX/SoX_ng 并把 `postprocess.sox.binary` 指向可执行文件。
4. 在 MaiBot WebUI 启用插件或重启 MaiBot。

默认 `prewarm_on_load=true`，插件会在后台启动专用 `127.0.0.1:9880` API，并使用插件自己的 YAML，不修改 GPT-SoVITS 工作树。无需运行旧的 `start-inference-service.bat`。端口已被占用时会明确报错；只有显式设置 `reuse_existing_service=true` 才会复用并切换共享进程的全局权重。

## 可选训练子模块

训练管线位于可选 Git submodule：

```text
training/voice-dataset-pipeline
```

市场安装和普通 `git clone` 不会自动下载 submodule，但这不影响语音包的运行时推理。需要自行训练时，在插件目录执行：

```powershell
git submodule update --init --recursive
Set-Location '.\training\voice-dataset-pipeline'
uv sync --extra train
```

薄包装脚本不会安装依赖、复制权重或修改 GPT-SoVITS 仓库，只把参数原样交给已初始化的管线：

```powershell
.\scripts\voice-dataset.ps1 export 'D:\voice-workspace\character-a'
.\scripts\voice-dataset.ps1 train 'D:\voice-workspace\character-a' gpt-sovits

# 只有显式传入 --execute 才会真正启动外部预处理和训练
.\scripts\voice-dataset.ps1 train 'D:\voice-workspace\character-a' gpt-sovits --execute
```

正式训练默认只接受已复核条目，并验证 WAV、逐字文本、语言、唯一 ID、文件哈希和数据集指纹。训练完成后必须使用相同参数评估 checkpoint，再从评测报告派生显式 `selection.json`。该文件必须包含 `gpt_path/gpt_sha256`、`sovits_path/sovits_sha256` 和对应的 `training_plan_fingerprint`；评测报告本身不能直接充当选择文件，也不能自动把最后 epoch 当成上线模型。

随后准备逐字准确的 `reference-profile.json` 和私有 `rights-attestation.json`，构建运行时包：

```powershell
$pipeline = '.\training\voice-dataset-pipeline'
$python = Join-Path $pipeline '.venv\Scripts\python.exe'

& $python -m voice_dataset_pipeline.voice_bundle build `
  --bundle-id 'character.voice.v1' `
  --display-name '角色语音 V1' `
  --selection 'D:\voice-evaluation\selection.json' `
  --reference-profile 'D:\private\reference-profile.json' `
  --rendering-profile 'D:\private\rendering-profile.json' `
  --rights-attestation 'D:\private\rights-attestation.json' `
  --training-plan 'D:\voice-workspace\training\gpt_sovits\character_v1\training-plan.json' `
  --training-result 'D:\voice-workspace\training\gpt_sovits\character_v1\training-result.json' `
  --artifacts 'D:\voice-workspace\training\gpt_sovits\character_v1\artifacts.json' `
  --dataset-metadata 'D:\voice-workspace\training\exports\dataset-id\metadata.json' `
  --output 'D:\voice-dataset-pipeline\workspaces\character-slug\bundles\character.voice.v1'
```

`--rendering-profile` 是可选输入，只允许 `scene_catalog/default_scene/supported_scenes/scene_reference_profiles/profile_sampling_overrides`；不能写入 SoX 路径、开关或 effect argv。本机是否启用母带仍由插件部署配置决定。

管线要求权利声明明确允许训练与本地推理；模型和参考音频的分发默认关闭。该声明是可审计门禁，不替代用户对录音、声音主体、角色、表演和许可范围的法律判断。原始数据、权利证据和训练素材不会被复制进语音包。

## QQ 管理员命令

- `/voice_status`：查看 API、语音包、频率/情绪/scene、SoX、队列、暂存用量、最近产物和最近错误；
- `/voice_test <文本>`：强制测试默认 profile，不改变自然语音策略；
- `/voice_reload`：重启独占 API，或重新固定共享服务权重。

三个命令都要求 operator 权限，其文字回执带内部标记，不会参与自然语音替换。

## QQ 传输与失败语义

自然回复替换固定使用标准 Base64 `VoiceComponent`：每个组件保存对应句子，完整正文保留于 `processed_plain_text` 供 Maisaka 历史和后续对话使用，出站组件严格只有语音，不携带 `reply`。SnowLuma / NapCat 适配器将多个音频组件编码成依次执行的独立 `record(base64://...)` 消息，不会把正文再发成 QQ 文字。`max_audio_bytes` 默认 10 MB，为 16 MB 插件 RPC 帧保留编码余量。

`delivery.transport` 只控制管理员 `/voice_test` 等直接投递：同机 NapCat 可使用 `voiceurl`，Adapter 收到 `file:///.../voice_artifacts/<artifact_id>.wav` 后交给 NapCat 转为 QQ Silk；跨主机或文件 ACL 不共享时使用 `base64`。无论哪种路径，最终 WAV 与发送结果都会在插件侧短期暂存。

自然回复在发送前同步准备，服务锁保证同一 GPT-SoVITS 实例不会并发切权重；管理员 `/voice_test` 仍使用单 worker 队列。配置更新时会关闭新计划入口、终结旧 READY 产物并在后台构建新运行时；只有新模型、scene/rendering 与可选 SoX 验证成功才发布新的活动代次。切换为 `never` 或禁用后，旧代次产物不会继续注入 QQ。

准备阶段的决策超时、模型启动失败、HTTP 非音频响应、截断 WAV、SoX 失败、体积超限或暂存失败都会记录明确错误并保留原文字。语音已经原位注入后，如果 Platform IO 或 NapCat 投递失败，artifact 会标记为 `failed`，插件不会再主动补发文字；这是为了避免 Planner 重试时同时出现重复语音和重复文字。插件卸载时只关闭自己启动的 API，不关闭显式复用的共享服务。

## 开发验证

```powershell
Set-Location 'D:\MaiBot2\plugins\DogTwoMey_maibot-gpt-sovits-voice-plugin'
& 'D:\MaiBot2\.venv\Scripts\python.exe' -m pytest -q
& 'D:\MaiBot2\.venv\Scripts\python.exe' -m ruff check .
```

市场发布前还需用当前 MaiBot 的 ManifestValidator 校验 `_manifest.json`。仓库根目录已保留 `_manifest.json`、`plugin.py`、`LICENSE`；训练 submodule 必须能由目标用户访问，并需自行初始化。

## 本地生成与部署验证

`scripts/synthesize-local.py` 使用插件的真实配置、模型包、句界处理、参考音频和 SoX 链路，只保存本地 WAV。它不向聊天平台发送消息。输出路径必须是新文件，同名 `.rendering.json` 记录实际参数、权重、参考音频和输出哈希。

```powershell
& 'D:\MaiBot2\.venv\Scripts\python.exe' `
  'D:\MaiBot2\plugins\DogTwoMey_maibot-gpt-sovits-voice-plugin\scripts\synthesize-local.py' `
  --text '你好，我是德蕾琪娜挽昼，希望你今天也能过得安心。' `
  --profile neutral --scene speech `
  --output 'D:\voice-dataset-pipeline\workspaces\dracaene_sunbringer\outputs\my-voice.wav'
```

长文本可改用 `--text-file 'D:\texts\dialogue.txt'`，与 `--text` 二选一。`--scene` 支持 `speech`（默认）、`audiobook`、`asmr`、`stage`、`singing`；唱歌场景只是表达及后处理预设，不提供旋律控制。`--no-sox` 保存未做母带处理的 TTS 输出，`--reuse-only` 要求配置的 API 已运行。默认允许根据配置启动服务；脚本退出时只关闭自身启动的服务。

部署新的模型包只需更新 `config.toml` 的 `bundle.manifest_path`。应选择经过对照评测的模型包，并保留旧路径用于回退；本机部署路径不需要与代码默认值绑定为同一版本。
