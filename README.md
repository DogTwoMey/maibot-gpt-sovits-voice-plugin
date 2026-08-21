# GPT-SoVITS QQ 语音插件

把 MaiBot 已成功发送到 QQ 的最终文本交给本地 GPT-SoVITS 合成，然后通过内置 NapCat Adapter 补发一条 QQ 语音。首版不修改 MaiBot、NapCatQQ 或 Adapter 主程序。

## 实际链路

```text
Planner 调用 reply 工具
  -> Replyer 生成并后处理最终文字
  -> send_service 成功发送 QQ 文本
  -> 本插件 after_send Hook 快速入队
  -> 独占 GPT-SoVITS api_v2.py POST /tts
  -> send.custom("voiceurl" 或 "voice")
  -> NapCat Adapter 转为 OneBot record
  -> QQ 语音
```

Planner 的规划正文是内部推理，并不直接发送给用户；插件只朗读真正成功发到 QQ 的最终可见 TextComponent，不会读取或泄露 Planner 思考。引用回复只提取当前消息自己的文本，不朗读被引用正文。

## 默认德蕾琪娜模型

用户最初给出的 `D:\MaiBot2\runtime\dracaene\_voice\_training` 并不存在。当前实际训练根目录是：

```text
D:\MaiBot2\runtime\dracaene_voice_training
```

默认配置使用 2026-08-21 v5 统一评测选中的组合：

- GPT：`dracaene_mainline_v5_augmented_20260821a-e6.ckpt`
- SoVITS：`dracaene_mainline_v5_augmented_20260821a_e4_s140.pth`
- 模型版本：`v2ProPlus`
- 参考风格：neutral / conversational
- 参数：`zh`、`cut0`、`top_k=20`、`top_p=0.96`、`temperature=1.0`、`speed_factor=1.04`、`seed=2333`

插件启动前会校验两份权重和参考音频的 SHA-256，防止 GPT-SoVITS 因路径错误静默退回预训练模型。要替换成其他角色模型，请同时修改路径，并把对应 SHA-256 填入配置；若明确不需要哈希校验可留空。

## 安装与启动

1. 把本仓库作为独立目录放入 MaiBot 的 `plugins`：

   ```text
   D:\MaiBot2\plugins\DogTwoMey_maibot-gpt-sovits-voice-plugin
   ```

2. 确认以下文件存在：

   ```text
   D:\GPT-SoVITS\.venv\Scripts\python.exe
   D:\GPT-SoVITS\api_v2.py
   ```

3. 在 MaiBot WebUI 启用插件或重启 MaiBot。默认 `prewarm_on_load=true`，插件会在后台启动专用的 `127.0.0.1:9880` API。

无需运行旧的 `start-inference-service.bat`；该启动器可能是 WebUI 或旧权重，并非本插件所需的独占 API。若 9880 已被其他服务占用，默认会明确报错，不会猜测服务里的模型。可换端口，或明确设置 `reuse_existing_service=true`；复用会切换共享服务的进程级全局权重，存在与其他调用方竞争的风险。

## QQ 管理员命令

- `/voice_status`：查看 API、进程、模型、传输方式、队列和最近错误。
- `/voice_test 你好，我是德蕾琪娜。`：把测试文本加入后台 TTS 队列。
- `/voice_reload`：重启插件独占 API；共享模式下重新固定配置权重。

三个命令均要求 MaiBot operator 权限，命令回执不会被本插件再次合成。

## 传输方式

默认：

```toml
[delivery]
transport = "voiceurl"
```

`voiceurl` 会把 WAV 临时写到 `ctx.paths.runtime_dir/audio`，以绝对 `file:///D:/...` URI 交给同机 NapCat，避免大块 Base64 两次穿过插件 RPC。文件默认在 180 秒后清理。

如果 NapCat 位于 Docker、远程主机或无法读取 MaiBot 的本地目录，改为：

```toml
[delivery]
transport = "base64"
```

Base64 模式由 Host 构造 VoiceComponent，Adapter 最终发出 `record` 的 `base64://...`。插件直接调用一次 `send.custom` 能力，避免 SDK 2.7.1 兼容代理把同一份 Base64 复制到两个字段。`max_audio_bytes` 默认 10 MB，为 16 MiB 插件 RPC 帧预留编码和信封空间。

## 失败与并发语义

- `after_send` Hook 只校验并无等待入队，实际模型启动、推理和语音发送都在单一后台 worker 中执行。
- 单 worker 同时限制 GPU 推理并发为 1，并保持消息顺序；`queue_capacity` 作为动态门限，WebUI 热更新后立即生效。
- TTS 失败、HTTP 超时、非法 WAV、队列满或音频过大时，原 QQ 文本仍然保留，错误会进入插件日志和 `/voice_status`。
- 插件只终止自己启动的 `api_v2.py`，不会关闭显式复用的共享服务。共享服务只在首次接管、配置更新或显式重载时固定权重，不提供与其他调用方的权重隔离。
- API 只允许绑定回环地址，因为 GPT-SoVITS 的权重切换与控制接口没有鉴权。

## 当前来源边界

MaiBot 1.1.4 的公共 `send_service.after_send` Hook 没有 `replyer/source_kind` 字段。因此自动模式的精确定义是“所有成功发送到 QQ 的文本”，其中包括 Replyer 正式回复，也可能包括其他插件主动发送的文本。插件自己的三个命令回执已显式排除。

如果未来必须严格只朗读内置 Replyer、同时排除所有第三方插件文本，需要 MaiBot 核心在出站消息中增加稳定的来源标记；本插件没有用文本相关性猜测来伪造这项保证。

## 开发验证

```powershell
Set-Location 'D:\MaiBot2\plugins\DogTwoMey_maibot-gpt-sovits-voice-plugin'
& 'D:\MaiBot2\.venv\Scripts\python.exe' -m pytest -q
```

市场发布前还应使用当前 MaiBot 的 ManifestValidator 校验 `_manifest.json`。官方市场要求仓库根目录包含 `_manifest.json`、`plugin.py`、`LICENSE`，当前推荐通过 “Add Plugin / 添加插件” Issue 提交。
