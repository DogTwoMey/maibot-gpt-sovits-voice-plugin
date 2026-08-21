# 更新日志

## 1.0.0 - 2026-08-21

### 主要功能

- 接入本地 GPT-SoVITS `api_v2.py`，默认固定德蕾琪娜 v5 评测胜出的 GPT e6 + SoVITS e4 权重。
- 监听 QQ 已成功发送的最终文本，在后台串行合成并补发 QQ 语音。
- 支持本机 `voiceurl` 与跨主机 Base64 两种 NapCat 语音传输方式。

### 细节

- 独占 API 进程使用插件运行时配置，不修改 GPT-SoVITS 工作树中的全局配置或权重记录。
- 加入模型与参考音频 SHA-256 校验、API 就绪探针、WAV 校验、队列限流、消息去重和临时文件清理。
- 提供 `/voice_status`、`/voice_test`、`/voice_reload` 三个管理员命令。
