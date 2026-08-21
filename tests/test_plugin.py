"""MaiBot Hook 队列与 QQ 语音投递测试。"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import asyncio
import base64
import json
import logging
import threading

import pytest


class FakeSend:
    """记录 SDK send 能力调用。"""

    def __init__(self) -> None:
        self.custom_calls: List[Dict[str, Any]] = []
        self.text_calls: List[Dict[str, Any]] = []

    async def custom(self, custom_type: str, data: Any, stream_id: str, **kwargs: Any) -> bool:
        self.custom_calls.append({"custom_type": custom_type, "data": data, "stream_id": stream_id, "kwargs": kwargs})
        return True

    async def text(self, text: str, stream_id: str, **kwargs: Any) -> bool:
        self.text_calls.append({"text": text, "stream_id": stream_id, "kwargs": kwargs})
        return True


class FakeService:
    """不启动真实模型的推理服务替身。"""

    def __init__(self, audio: bytes) -> None:
        self.audio = audio
        self.calls: List[Dict[str, Any]] = []

    async def synthesize(
        self,
        text: str,
        max_audio_bytes: int,
        profile_name: str,
        scene: str = "speech",
    ) -> bytes:
        self.calls.append(
            {
                "text": text,
                "max_audio_bytes": max_audio_bytes,
                "profile_name": profile_name,
                "scene": scene,
            }
        )
        return self.audio


class BlockingService(FakeService):
    """允许测试在推理期间切换配置代次。"""

    def __init__(self, audio: bytes) -> None:
        super().__init__(audio)
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False

    async def synthesize(
        self,
        text: str,
        max_audio_bytes: int,
        profile_name: str,
        scene: str = "speech",
    ) -> bytes:
        self.started.set()
        await self.release.wait()
        return await super().synthesize(text, max_audio_bytes, profile_name, scene)

    async def close(self) -> None:
        self.closed = True


class ReloadService(FakeService):
    """允许测试配置重建的预热发布门与失败路径。"""

    def __init__(self, failure: Optional[Exception] = None) -> None:
        super().__init__(b"RIFF" + b"\x00" * 64)
        self.failure = failure
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False

    async def ensure_ready(self) -> None:
        self.started.set()
        if self.failure is not None:
            raise self.failure
        await self.release.wait()

    async def close(self) -> None:
        self.closed = True


def _make_context(tmp_path: Path) -> Any:
    """构造满足插件测试所需的最小上下文。"""

    capability_calls: List[Dict[str, Any]] = []
    llm_calls: List[Dict[str, Any]] = []

    async def call_capability(capability: str, **kwargs: Any) -> bool:
        capability_calls.append({"capability": capability, "kwargs": kwargs})
        return True

    async def generate(**kwargs: Any) -> Dict[str, Any]:
        llm_calls.append(kwargs)
        return {
            "success": True,
            "response": (
                '{"speak":true,"voice_confidence":0.9,"profile":"neutral","emotion_confidence":0.9,'
                '"scene":"speech","scene_confidence":0.9,"reason":"适合"}'
            ),
        }

    return SimpleNamespace(
        paths=SimpleNamespace(data_dir=tmp_path / "data", runtime_dir=tmp_path / "runtime"),
        logger=logging.getLogger("gpt-sovits-voice-test"),
        send=FakeSend(),
        llm=SimpleNamespace(generate=generate),
        call_capability=call_capability,
        capability_calls=capability_calls,
        llm_calls=llm_calls,
    )


def _prepare_plugin(plugin_module: Any, tmp_path: Path) -> Any:
    """注入配置、上下文、队列与服务锁。"""

    plugin = plugin_module.GPTSoVITSVoicePlugin()
    plugin.set_plugin_config(plugin.build_default_config())
    plugin._set_context(_make_context(tmp_path))
    plugin._queue = asyncio.Queue()
    plugin._service_guard = asyncio.Lock()
    plugin._artifact_store = plugin._build_artifact_store()
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    profiles = {
        name: bundle_module.VoiceReference(
            name=name,
            description=name,
            auto_enabled=True,
            audio_path=tmp_path / f"{name}.wav",
            audio_sha256="0" * 64,
            audio_bytes=1,
            prompt_text=name,
            language="zh",
        )
        for name in ["neutral", "happy", "sad"]
    }
    plugin._bundle = bundle_module.VoiceBundle(
        bundle_id="test",
        display_name="test",
        manifest_path=tmp_path / "voice-bundle.json",
        model=bundle_module.VoiceModel(
            version="v2ProPlus",
            gpt_path=tmp_path / "gpt.ckpt",
            gpt_sha256="0" * 64,
            gpt_bytes=1,
            sovits_path=tmp_path / "sovits.pth",
            sovits_sha256="0" * 64,
            sovits_bytes=1,
        ),
        default_profile="neutral",
        profiles=profiles,
    )
    plugin._policy = policy_module.VoicePolicy(
        plugin.config.policy,
        plugin.config.emotion,
        plugin._bundle,
        plugin.ctx.llm.generate,
        plugin.config.scene,
    )
    plugin._turn_correlator = policy_module.TurnCorrelator(300.0, 60.0, 512)
    return plugin


def _only_artifact_metadata(tmp_path: Path) -> Dict[str, Any]:
    """读取测试运行时唯一一个已提交语音产物的 sidecar。"""

    metadata_paths = list((tmp_path / "runtime" / "voice_artifacts").glob("*.json"))
    assert len(metadata_paths) == 1
    return json.loads(metadata_paths[0].read_text(encoding="utf-8"))


async def _mark_replyer_turn(plugin: Any, user_text: str = "你好") -> None:
    """模拟用户入站以及 Replyer 即将发送最终回复。"""

    await plugin.handle_inbound_context(
        message={
            "platform": "qq",
            "session_id": "stream-1",
            "message_id": "incoming-1",
            "raw_message": [{"type": "text", "data": user_text}],
        }
    )
    await plugin.handle_before_reply_post_process(
        response="候选回复",
        session_id="stream-1",
        reply_message_id="incoming-1",
    )


@pytest.mark.asyncio
async def test_after_send_enqueues_only_successful_qq_text(plugin_module: Any, tmp_path: Path) -> None:
    """失败发送、非 QQ 和语音消息均不进入 TTS 队列。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "always"
    plugin.config.emotion.mode = "fixed"
    plugin._policy = plugin_module.VoicePolicy(
        plugin.config.policy,
        plugin.config.emotion,
        plugin._bundle,
        plugin.ctx.llm.generate,
        plugin.config.scene,
    )
    await _mark_replyer_turn(plugin)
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

    await plugin.handle_after_send(
        message=qq_text,
        sent=True,
        typing=False,
        reply_message_id="incoming-1",
    )
    job = plugin._queue.get_nowait()
    assert job.text == "最终回复"
    assert job.stream_id == "stream-1"


@pytest.mark.asyncio
async def test_after_send_deduplicates_message_id(plugin_module: Any, tmp_path: Path) -> None:
    """同一平台、会话和消息 ID 只合成一次。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "always"
    plugin.config.emotion.mode = "fixed"
    plugin._policy = plugin_module.VoicePolicy(
        plugin.config.policy,
        plugin.config.emotion,
        plugin._bundle,
        plugin.ctx.llm.generate,
        plugin.config.scene,
    )
    await _mark_replyer_turn(plugin)
    message = {
        "platform": "qq",
        "session_id": "stream-1",
        "message_id": "message-1",
        "raw_message": [{"type": "text", "data": "不要重复"}],
    }

    await plugin.handle_after_send(message=message, sent=True, reply_message_id="incoming-1")
    await plugin.handle_after_send(
        message=message,
        sent=True,
        typing=True,
        reply_message_id="incoming-1",
    )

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
async def test_voiceurl_delivery_uses_persisted_artifact_and_marks_sent(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """本机模式通过同一份可追踪 WAV 投递，并把 sidecar 标为成功。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    fake_audio = b"RIFF" + b"\x00" * 64
    fake_service = FakeService(fake_audio)
    plugin._service = fake_service
    job = plugin_module.VoiceJob("stream-1", "你好", "message-1", "test")

    await plugin._synthesize_and_send(
        job,
        plugin_module.VoiceDecision(True, "neutral", "test", 1.0, 1.0, "speech", 1.0),
    )

    call = plugin.ctx.send.custom_calls[0]
    assert call["custom_type"] == "voiceurl"
    assert call["data"].startswith("file:///")
    generated_path = Path(call["data"].removeprefix("file:///").replace("/", "\\"))
    assert generated_path.is_file()
    assert generated_path.read_bytes() == fake_audio
    assert generated_path.parent == (tmp_path / "runtime" / "voice_artifacts").resolve()
    metadata_path = generated_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["send_outcome"] == "sent"
    assert metadata["trace"]["transport"] == "voiceurl"
    assert metadata["trace"]["message_id"] == "message-1"
    assert metadata["trace"]["text_chars"] == 2
    assert call["kwargs"]["storage_message"] is False


@pytest.mark.asyncio
async def test_base64_delivery_reuses_persisted_wav_and_marks_sent(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """跨主机模式仍先暂存同一份 WAV，再发送可识别的 Base64。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.delivery.transport = "base64"
    fake_audio = b"RIFF" + b"\x00" * 64
    fake_service = FakeService(fake_audio)
    plugin._service = fake_service
    job = plugin_module.VoiceJob("stream-1", "你好", "message-1", "test")

    await plugin._synthesize_and_send(
        job,
        plugin_module.VoiceDecision(True, "neutral", "test", 1.0, 1.0, "speech", 1.0),
    )

    call = plugin.ctx.capability_calls[0]
    assert call["capability"] == "send.custom"
    assert call["kwargs"]["message_type"] == "voice"
    assert base64.b64decode(call["kwargs"]["content"]) == fake_audio
    assert "data" not in call["kwargs"]
    assert "custom_type" not in call["kwargs"]
    assert call["kwargs"]["storage_message"] is False
    artifact_dir = tmp_path / "runtime" / "voice_artifacts"
    generated_paths = list(artifact_dir.glob("*.wav"))
    assert len(generated_paths) == 1
    assert generated_paths[0].read_bytes() == fake_audio
    metadata = json.loads(generated_paths[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["send_outcome"] == "sent"
    assert metadata["trace"]["transport"] == "base64"


@pytest.mark.asyncio
async def test_voiceurl_delivery_false_marks_artifact_failed_and_retains_wav(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """NapCat 明确拒绝时保留最终 WAV，并记录 failed 而不是立即删除。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    fake_audio = b"RIFF" + b"\x01" * 64
    plugin._service = FakeService(fake_audio)

    async def reject_voice(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return False

    plugin.ctx.send.custom = reject_voice
    job = plugin_module.VoiceJob("stream-1", "发送失败", "message-1", "test")

    with pytest.raises(plugin_module.GPTSoVITSError, match="QQ 语音发送失败"):
        await plugin._synthesize_and_send(
            job,
            plugin_module.VoiceDecision(True, "neutral", "test", 1.0, 1.0, "speech", 1.0),
        )

    metadata = _only_artifact_metadata(tmp_path)
    wav_path = tmp_path / "runtime" / "voice_artifacts" / f"{metadata['artifact_id']}.wav"
    assert metadata["send_outcome"] == "failed"
    assert wav_path.read_bytes() == fake_audio


@pytest.mark.asyncio
async def test_voiceurl_delivery_exception_marks_artifact_failed_without_masking_error(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """投递抛错时 sidecar 可追踪，同时调用方仍收到原始异常。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin._service = FakeService(b"RIFF" + b"\x02" * 64)

    async def raise_delivery_error(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        raise RuntimeError("NapCat transport unavailable")

    plugin.ctx.send.custom = raise_delivery_error
    job = plugin_module.VoiceJob("stream-1", "发送异常", "message-1", "test")

    with pytest.raises(RuntimeError, match="NapCat transport unavailable"):
        await plugin._synthesize_and_send(
            job,
            plugin_module.VoiceDecision(True, "neutral", "test", 1.0, 1.0, "speech", 1.0),
        )

    metadata = _only_artifact_metadata(tmp_path)
    assert metadata["send_outcome"] == "failed"
    assert "RuntimeError" in metadata["error"]


@pytest.mark.asyncio
async def test_cancel_during_delivery_marks_artifact_cancelled_and_retains_wav(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """发送协程取消时先尽力刷入 cancelled，再原样传播取消。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin._service = FakeService(b"RIFF" + b"\x03" * 64)
    delivery_started = asyncio.Event()

    async def block_delivery(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        delivery_started.set()
        await asyncio.Event().wait()
        return True

    plugin.ctx.send.custom = block_delivery
    job = plugin_module.VoiceJob("stream-1", "取消发送", "message-1", "test")
    task = asyncio.create_task(
        plugin._synthesize_and_send(
            job,
            plugin_module.VoiceDecision(True, "neutral", "test", 1.0, 1.0, "speech", 1.0),
        )
    )
    await delivery_started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    metadata = _only_artifact_metadata(tmp_path)
    assert metadata["send_outcome"] == "cancelled"
    assert (tmp_path / "runtime" / "voice_artifacts" / f"{metadata['artifact_id']}.wav").is_file()


@pytest.mark.asyncio
async def test_cancel_after_delivery_waits_for_sent_outcome_commit(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """QQ 已成功返回后，即使卸载取消 worker，也要完成 sent 的原子提交。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin._service = FakeService(b"RIFF" + b"\x14" * 64)
    real_record_outcome = plugin._record_artifact_outcome
    outcome_started = asyncio.Event()
    release_outcome = asyncio.Event()

    async def block_outcome(*args: Any, **kwargs: Any) -> None:
        outcome_started.set()
        await release_outcome.wait()
        await real_record_outcome(*args, **kwargs)

    plugin._record_artifact_outcome = block_outcome
    job = plugin_module.VoiceJob("stream-1", "完成后取消", "message-1", "test")
    task = asyncio.create_task(
        plugin._synthesize_and_send(
            job,
            plugin_module.VoiceDecision(True, "neutral", "test", 1.0, 1.0, "speech", 1.0),
        )
    )
    await outcome_started.wait()

    task.cancel()
    release_outcome.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert _only_artifact_metadata(tmp_path)["send_outcome"] == "sent"


@pytest.mark.asyncio
async def test_voice_status_exposes_artifact_usage_and_latest_path(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """管理员状态直接给出短期产物目录、用量和最近结果。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin._service = None
    artifact = plugin._artifact_store.stage(
        b"RIFF" + b"\x04" * 64,
        plugin_module.ArtifactTrace(
            stream_id="stream-1",
            message_id="message-1",
            turn_id="turn-1",
            source="test",
            config_epoch=0,
            text_chars=2,
            selected_profile="neutral",
            resolved_profile="neutral",
            scene="speech",
            transport="base64",
            sox_enabled=False,
        ),
    )
    plugin._artifact_store.record_outcome(artifact, "sent")

    sent, error, intercepted = await plugin.handle_voice_status(stream_id="stream-1")

    assert sent is True
    assert error is None
    assert intercepted is True
    content = plugin.ctx.capability_calls[0]["kwargs"]["content"]
    assert "产物暂存：1/100 个" in content
    assert str((tmp_path / "runtime" / "voice_artifacts").resolve()) in content
    assert f"最近产物：{artifact.id} / sent / {artifact.path}" in content


@pytest.mark.asyncio
async def test_load_failure_does_not_leave_artifact_maintenance_task(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """语音包初始化失败时，尚未启动的产物维护循环不能逃逸加载生命周期。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)

    def fail_bundle_load() -> Any:
        raise RuntimeError("bundle initialization failed")

    plugin._load_bundle = fail_bundle_load

    with pytest.raises(RuntimeError, match="bundle initialization failed"):
        await plugin.on_load()

    assert plugin._background_tasks == set()
    assert plugin._worker_task is None


@pytest.mark.asyncio
async def test_cancelled_artifact_io_waits_for_file_thread_to_finish(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """卸载取消文件操作时必须等线程退出，防止新旧 Store 争用同名 partial。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    operation_started = threading.Event()
    release_operation = threading.Event()

    def blocking_file_operation() -> None:
        operation_started.set()
        assert release_operation.wait(timeout=2.0)

    task = asyncio.create_task(
        plugin._run_artifact_io(
            blocking_file_operation,
            task_name="test-blocking-artifact-io",
        )
    )
    assert await asyncio.to_thread(operation_started.wait, 2.0)

    task.cancel()
    await asyncio.sleep(0)
    assert task.done() is False
    release_operation.set()
    with pytest.raises(asyncio.CancelledError):
        await task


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


@pytest.mark.asyncio
async def test_reply_segments_reuse_one_policy_decision(plugin_module: Any, tmp_path: Path) -> None:
    """同一 Replyer 逻辑回合的多个可见分段只调用一次分类模型。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    first = plugin_module.VoiceJob(
        "stream-1",
        "第一段",
        "message-1",
        "replyer",
        turn_id="turn-1",
        user_text="我通过考试了",
        decision_text="第一段。第二段。",
    )
    second = plugin_module.VoiceJob(
        "stream-1",
        "第二段",
        "message-2",
        "replyer",
        turn_id="turn-1",
        user_text="我通过考试了",
        decision_text="第一段。第二段。",
    )

    first_decision = await plugin._decision_for_job(first)
    second_decision = await plugin._decision_for_job(second)

    assert first_decision is second_decision
    assert len(plugin.ctx.llm_calls) == 1
    assert "第一段。第二段。" in plugin.ctx.llm_calls[0]["prompt"]


@pytest.mark.asyncio
async def test_command_hook_discards_only_the_matching_inbound_context(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """命令识别晚于入站 Hook 时，按消息 ID 清除命令文本而非整条聊天流。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    command_message = {
        "platform": "qq",
        "session_id": "stream-1",
        "message_id": "command-1",
        "raw_message": [{"type": "text", "data": "/voice_test 请发语音"}],
    }
    await plugin.handle_inbound_context(message=command_message)
    await plugin.handle_command_before_execute(message=command_message)
    await plugin.handle_before_reply_post_process(
        response="命令之后的 Replyer 回复",
        session_id="stream-1",
        reply_message_id="command-1",
    )

    context = plugin._turn_correlator.accept_sent(
        "stream-1",
        "command-1",
        False,
        message_id="reply-after-command",
    )

    assert context is not None
    assert context.user_text == ""


@pytest.mark.asyncio
async def test_disabling_plugin_drops_queued_and_inflight_old_epoch_jobs(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """配置切为禁用后，旧队列和已经在推理的任务都不能再投递 QQ 语音。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "always"
    plugin.config.emotion.mode = "fixed"
    service = BlockingService(b"RIFF" + b"\x00" * 64)
    plugin._service = service
    plugin._worker_task = asyncio.create_task(plugin._voice_worker())
    first = plugin_module.VoiceJob("stream-1", "第一条", "message-1", "replyer")
    second = plugin_module.VoiceJob("stream-1", "第二条", "message-2", "replyer")
    assert plugin._enqueue_job(first) is True
    await service.started.wait()
    assert plugin._enqueue_job(second) is True

    plugin.config.plugin.enabled = False
    await plugin.on_config_update("self", {}, "1.1.0")
    service.release.set()
    await plugin._queue.join()
    await asyncio.gather(*list(plugin._background_tasks), return_exceptions=True)

    assert plugin._queue.empty()
    assert service.closed is True
    assert plugin.ctx.send.custom_calls == []
    assert plugin.ctx.capability_calls == []
    metadata = _only_artifact_metadata(tmp_path)
    assert metadata["send_outcome"] == "skipped_stale"
    assert metadata["trace"]["message_id"] == "message-1"

    plugin._worker_task.cancel()
    await asyncio.gather(plugin._worker_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_enabled_config_reload_publishes_new_epoch_only_after_prewarm(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """enabled→enabled 热更新在新服务验证完成前保持关闭门，随后原子发布新代次。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    old_service = BlockingService(b"RIFF" + b"\x00" * 64)
    new_service = ReloadService()
    plugin._service = old_service
    plugin._load_bundle = lambda: plugin._bundle
    plugin._build_policy = lambda bundle: plugin._policy
    plugin._build_turn_correlator = lambda: plugin._turn_correlator
    plugin._build_service = lambda bundle: new_service

    await plugin.on_config_update("self", {}, "1.1.0")
    reload_tasks = list(plugin._background_tasks)
    await new_service.started.wait()

    assert plugin._config_reload_pending is True
    assert plugin._active_config_epoch == 0
    assert old_service.closed is True
    assert plugin._enqueue_job(plugin_module.VoiceJob("stream-1", "旧任务", "old", "replyer")) is False

    new_service.release.set()
    await asyncio.gather(*reload_tasks)

    assert plugin._config_reload_pending is False
    assert plugin._active_config_epoch == 1
    assert plugin._service is new_service
    assert plugin._enqueue_job(plugin_module.VoiceJob("stream-1", "新任务", "new", "replyer", config_epoch=1)) is True


@pytest.mark.asyncio
async def test_rapid_config_update_cancels_stale_prewarm_before_starting_latest(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """连续更新会立即回收旧 target，最新代次不等待旧模型 180 秒启动超时。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin._service = BlockingService(b"RIFF" + b"\x00" * 64)
    stale_service = ReloadService()
    latest_service = ReloadService()
    services = iter([stale_service, latest_service])
    plugin._load_bundle = lambda: plugin._bundle
    plugin._build_policy = lambda bundle: plugin._policy
    plugin._build_turn_correlator = lambda: plugin._turn_correlator
    plugin._build_service = lambda bundle: next(services)

    await plugin.on_config_update("self", {}, "1.1.0")
    stale_task = plugin._config_reload_task
    assert stale_task is not None
    await stale_service.started.wait()

    await plugin.on_config_update("self", {}, "1.1.0")
    latest_task = plugin._config_reload_task
    assert latest_task is not None and latest_task is not stale_task
    await asyncio.wait_for(latest_service.started.wait(), 1.0)

    assert stale_service.closed is True
    assert stale_task.cancelled()
    assert plugin._config_reload_pending is True

    latest_service.release.set()
    await asyncio.gather(stale_task, latest_task, return_exceptions=True)

    assert plugin._service is latest_service
    assert plugin._active_config_epoch == 2
    assert plugin._config_reload_pending is False


@pytest.mark.asyncio
async def test_rapid_artifact_reconfigure_finishes_with_latest_epoch_settings(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """旧产物配置线程被阻塞时，新代次仍必须最后发布，不能被旧参数覆盖。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin._schedule_config_reload = lambda target_epoch, task_name: None
    store = plugin._artifact_store
    real_reconfigure = store.reconfigure
    first_started = threading.Event()
    release_first = threading.Event()

    def blocking_reconfigure(**kwargs: Any) -> Any:
        if kwargs["retention_seconds"] == 120.0:
            first_started.set()
            assert release_first.wait(timeout=2.0)
        return real_reconfigure(**kwargs)

    store.reconfigure = blocking_reconfigure
    plugin.config.artifacts.retention_seconds = 120.0
    first_update = asyncio.create_task(plugin.on_config_update("self", {}, "1.2.0"))
    assert await asyncio.to_thread(first_started.wait, 2.0)

    plugin.config.artifacts.retention_seconds = 600.0
    plugin.config.artifacts.max_artifacts = 77
    second_update = asyncio.create_task(plugin.on_config_update("self", {}, "1.2.0"))
    await asyncio.sleep(0)
    release_first.set()
    await asyncio.gather(first_update, second_update)

    snapshot = store.snapshot()
    assert snapshot.retention_seconds == 600.0
    assert snapshot.max_artifacts == 77
    assert plugin._config_epoch == 2
    assert plugin._artifact_applied_epoch == 2


@pytest.mark.asyncio
async def test_config_update_cancels_initial_load_prewarm_before_rebuild(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """加载期旧模型仍在预热时，配置更新应先取消它再启动新代次。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    initial_service = ReloadService()
    latest_service = ReloadService()
    plugin._service = initial_service
    plugin._load_bundle = lambda: plugin._bundle
    plugin._build_policy = lambda bundle: plugin._policy
    plugin._build_turn_correlator = lambda: plugin._turn_correlator
    plugin._build_service = lambda bundle: latest_service

    plugin._schedule_initial_prewarm()
    initial_prewarm = plugin._prewarm_task
    assert initial_prewarm is not None
    await initial_service.started.wait()

    await plugin.on_config_update("self", {}, "1.1.0")
    reload_task = plugin._config_reload_task
    assert reload_task is not None
    await asyncio.wait_for(latest_service.started.wait(), 1.0)

    assert initial_prewarm.cancelled()
    assert initial_service.closed is True
    assert plugin._prewarm_task is None
    assert plugin._config_reload_pending is True

    latest_service.release.set()
    await reload_task

    assert plugin._service is latest_service
    assert plugin._active_config_epoch == 1
    assert plugin._config_reload_pending is False


@pytest.mark.asyncio
async def test_failed_config_reload_keeps_gate_closed_and_does_not_publish_epoch(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """重建失败不会把新代次绑定到旧策略或已关闭服务，需显式重试。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    old_service = BlockingService(b"RIFF" + b"\x00" * 64)
    new_service = ReloadService(RuntimeError("prewarm failed"))
    plugin._service = old_service
    plugin._load_bundle = lambda: plugin._bundle
    plugin._build_policy = lambda bundle: plugin._policy
    plugin._build_turn_correlator = lambda: plugin._turn_correlator
    plugin._build_service = lambda bundle: new_service

    await plugin.on_config_update("self", {}, "1.1.0")
    reload_tasks = list(plugin._background_tasks)
    await asyncio.gather(*reload_tasks)

    assert old_service.closed is True
    assert new_service.closed is True
    assert plugin._service is None
    assert plugin._config_reload_pending is True
    assert plugin._active_config_epoch == 0
    assert "prewarm failed" in plugin._last_error
    assert plugin._enqueue_job(plugin_module.VoiceJob("stream-1", "旧任务", "old", "replyer")) is False
    maintenance_calls = 0
    store = plugin._artifact_store
    real_maintain = store.maintain

    def track_maintenance() -> Any:
        nonlocal maintenance_calls
        maintenance_calls += 1
        return real_maintain()

    store.maintain = track_maintenance
    await plugin._maintain_artifacts_once()

    assert plugin._config_reload_pending is True
    assert plugin._artifact_applied_epoch == plugin._config_epoch == 1
    assert maintenance_calls == 1


@pytest.mark.asyncio
async def test_config_epoch_prevents_stale_llm_decision_cache_collision(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """配置在 LLM 等待期间更新时，旧 turn_id 的结果不能污染新关联器同名回合。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_generate(**kwargs: Any) -> Dict[str, Any]:
        del kwargs
        started.set()
        await release.wait()
        return {
            "success": True,
            "response": (
                '{"speak":true,"voice_confidence":0.9,"profile":"neutral","emotion_confidence":0.9,'
                '"scene":"speech","scene_confidence":0.9,"reason":"适合"}'
            ),
        }

    plugin._policy.llm_generate = delayed_generate
    job = plugin_module.VoiceJob(
        "stream-1",
        "回复",
        "message-1",
        "replyer",
        turn_id="stream-1:1",
        user_text="你好",
    )
    decision_task = asyncio.create_task(plugin._decision_for_job(job))
    await started.wait()

    plugin._config_epoch += 1
    plugin._config_reload_pending = True
    release.set()
    decision = await decision_task

    assert decision.speak is True
    assert plugin._turn_decisions == {}
