"""MaiBot Hook 队列与 QQ 语音投递测试。"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import asyncio
import base64
import logging

import pytest


class FakeSend:
    """记录 SDK send 能力调用。"""

    def __init__(self) -> None:
        self.custom_calls: List[Dict[str, Any]] = []
        self.text_calls: List[Dict[str, Any]] = []

    async def custom(self, custom_type: str, data: Any, stream_id: str, **kwargs: Any) -> bool:
        self.custom_calls.append(
            {"custom_type": custom_type, "data": data, "stream_id": stream_id, "kwargs": kwargs}
        )
        return True

    async def text(self, text: str, stream_id: str, **kwargs: Any) -> bool:
        self.text_calls.append({"text": text, "stream_id": stream_id, "kwargs": kwargs})
        return True


class FakeService:
    """不启动真实模型的推理服务替身。"""

    def __init__(self, audio: bytes) -> None:
        self.audio = audio
        self.calls: List[Dict[str, Any]] = []

    async def synthesize(self, text: str, max_audio_bytes: int) -> bytes:
        self.calls.append({"text": text, "max_audio_bytes": max_audio_bytes})
        return self.audio


def _make_context(tmp_path: Path) -> Any:
    """构造满足插件测试所需的最小上下文。"""

    capability_calls: List[Dict[str, Any]] = []

    async def call_capability(capability: str, **kwargs: Any) -> bool:
        capability_calls.append({"capability": capability, "kwargs": kwargs})
        return True

    return SimpleNamespace(
        paths=SimpleNamespace(data_dir=tmp_path / "data", runtime_dir=tmp_path / "runtime"),
        logger=logging.getLogger("gpt-sovits-voice-test"),
        send=FakeSend(),
        call_capability=call_capability,
        capability_calls=capability_calls,
    )


def _prepare_plugin(plugin_module: Any, tmp_path: Path) -> Any:
    """注入配置、上下文、队列与服务锁。"""

    plugin = plugin_module.GPTSoVITSVoicePlugin()
    plugin.set_plugin_config(plugin.build_default_config())
    plugin._set_context(_make_context(tmp_path))
    plugin._queue = asyncio.Queue()
    plugin._service_guard = asyncio.Lock()
    return plugin


@pytest.mark.asyncio
async def test_after_send_enqueues_only_successful_qq_text(plugin_module: Any, tmp_path: Path) -> None:
    """失败发送、非 QQ 和语音消息均不进入 TTS 队列。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    qq_text = {
        "platform": "qq",
        "session_id": "stream-1",
        "message_id": "message-1",
        "raw_message": [{"type": "text", "data": "最终回复"}],
    }

    await plugin.handle_after_send(message=qq_text, sent=False)
    await plugin.handle_after_send(message={**qq_text, "platform": "console"}, sent=True)
    await plugin.handle_after_send(
        message={**qq_text, "raw_message": [{"type": "voice", "data": ""}]},
        sent=True,
    )
    assert plugin._queue.empty()

    await plugin.handle_after_send(message=qq_text, sent=True, typing=True)
    job = plugin._queue.get_nowait()
    assert job.text == "最终回复"
    assert job.stream_id == "stream-1"


@pytest.mark.asyncio
async def test_after_send_deduplicates_message_id(plugin_module: Any, tmp_path: Path) -> None:
    """同一平台、会话和消息 ID 只合成一次。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    message = {
        "platform": "qq",
        "session_id": "stream-1",
        "message_id": "message-1",
        "raw_message": [{"type": "text", "data": "不要重复"}],
    }

    await plugin.handle_after_send(message=message, sent=True)
    await plugin.handle_after_send(message=message, sent=True)

    assert plugin._queue.qsize() == 1


def test_queue_capacity_updates_without_reloading_worker(plugin_module: Any, tmp_path: Path) -> None:
    """队列容量使用当前配置门限，WebUI 热更新后立即生效。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.delivery.queue_capacity = 1
    first = plugin_module.VoiceJob("stream-1", "第一条", "message-1", "test")
    second = plugin_module.VoiceJob("stream-1", "第二条", "message-2", "test")

    assert plugin._enqueue_job(first) is True
    assert plugin._enqueue_job(second) is False

    plugin.config.delivery.queue_capacity = 2
    assert plugin._enqueue_job(second) is True


@pytest.mark.asyncio
async def test_voiceurl_delivery_uses_absolute_file_uri(plugin_module: Any, tmp_path: Path) -> None:
    """本机默认模式只通过 RPC 传递小型 file URI。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    fake_audio = b"RIFF" + b"\x00" * 64
    fake_service = FakeService(fake_audio)
    plugin._service = fake_service
    job = plugin_module.VoiceJob("stream-1", "你好", "message-1", "test")

    await plugin._synthesize_and_send(job)

    call = plugin.ctx.send.custom_calls[0]
    assert call["custom_type"] == "voiceurl"
    assert call["data"].startswith("file:///")
    generated_path = Path(call["data"].removeprefix("file:///").replace("/", "\\"))
    assert generated_path.is_file()
    assert generated_path.read_bytes() == fake_audio
    assert call["kwargs"]["storage_message"] is False

    for task in list(plugin._background_tasks):
        task.cancel()
    await asyncio.gather(*plugin._background_tasks, return_exceptions=True)
    generated_path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_base64_delivery_uses_voice_component(plugin_module: Any, tmp_path: Path) -> None:
    """跨主机模式发送 VoiceComponent 可识别的 Base64。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.delivery.transport = "base64"
    fake_audio = b"RIFF" + b"\x00" * 64
    fake_service = FakeService(fake_audio)
    plugin._service = fake_service
    job = plugin_module.VoiceJob("stream-1", "你好", "message-1", "test")

    await plugin._synthesize_and_send(job)

    call = plugin.ctx.capability_calls[0]
    assert call["capability"] == "send.custom"
    assert call["kwargs"]["message_type"] == "voice"
    assert base64.b64decode(call["kwargs"]["content"]) == fake_audio
    assert "data" not in call["kwargs"]
    assert "custom_type" not in call["kwargs"]
    assert call["kwargs"]["storage_message"] is False


@pytest.mark.asyncio
async def test_control_text_is_suppressed_during_send(plugin_module: Any, tmp_path: Path) -> None:
    """发送返回后才到达的 Hook 仍能识别插件自己的命令回执。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    assert await plugin._send_control_text("状态", "stream-1") is True
    call = plugin.ctx.capability_calls[0]
    marker = call["kwargs"]["processed_plain_text"]
    assert call["kwargs"]["message_type"] == "text"

    await plugin.handle_after_send(
        message={
            "platform": "qq",
            "session_id": "stream-1",
            "message_id": "control-message",
            "processed_plain_text": marker,
            "raw_message": [{"type": "text", "data": "状态"}],
        },
        sent=True,
    )

    assert plugin._queue.empty()


@pytest.mark.asyncio
async def test_closing_plugin_rejects_new_background_restart(plugin_module: Any, tmp_path: Path) -> None:
    """卸载开始后的命令竞态不能重新启动 GPT-SoVITS 进程。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin._closing = True
    started = False

    async def late_restart() -> None:
        nonlocal started
        started = True

    task = asyncio.create_task(late_restart())
    plugin._track_background_task(task)
    await asyncio.gather(task, return_exceptions=True)
    await plugin._restart_service()

    assert task.cancelled()
    assert started is False
    assert plugin._service is None
