"""MaiBot Hook 队列与 QQ 语音投递测试。"""

from dataclasses import replace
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


class FailingService(FakeService):
    """模拟整批文本在发送前合成失败。"""

    async def synthesize(
        self,
        text: str,
        max_audio_bytes: int,
        profile_name: str,
        scene: str = "speech",
    ) -> bytes:
        await super().synthesize(text, max_audio_bytes, profile_name, scene)
        raise RuntimeError("tts unavailable")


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


def _rebuild_policy(plugin_module: Any, plugin: Any) -> None:
    """按测试刚修改的配置重建纯策略对象。"""

    plugin._policy = plugin_module.VoicePolicy(
        plugin.config.policy,
        plugin.config.emotion,
        plugin._bundle,
        plugin.ctx.llm.generate,
        plugin.config.scene,
    )


def _outbound_text_message(text: str, components: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """构造 after_build_message 收到的最小 SessionMessage 字典。"""

    return {
        "message_id": "outgoing-1",
        "timestamp": "0",
        "platform": "qq",
        "message_info": {"additional_config": {}},
        "raw_message": components or [{"type": "text", "data": text}],
        "reply_to": "incoming-1",
        "session_id": "stream-1",
    }


def _message_from_hook_result(result: Any, original: Dict[str, Any]) -> Dict[str, Any]:
    """读取 Hook 改写后的消息；continue 且未改写时返回原消息。"""

    if not isinstance(result, dict):
        return original
    modified_kwargs = result.get("modified_kwargs")
    if not isinstance(modified_kwargs, dict):
        return original
    message = modified_kwargs.get("message")
    return message if isinstance(message, dict) else original


def _voice_component_type(component: Dict[str, Any]) -> str:
    """同时识别直接媒体组件和宿主 DictComponent 形态。"""

    component_type = str(component.get("type") or "")
    if component_type != "dict":
        return component_type
    data = component.get("data")
    return str(data.get("type") or "") if isinstance(data, dict) else ""


async def _prepare_replyer_turn(plugin: Any, user_text: str, reply_text: str) -> Any:
    """模拟用户入站并让 Replyer 的完整候选进入语音准备阶段。"""

    await plugin.handle_inbound_context(
        message={
            "platform": "qq",
            "session_id": "stream-1",
            "message_id": "incoming-1",
            "raw_message": [{"type": "text", "data": user_text}],
        }
    )
    return await plugin.handle_before_reply_post_process(
        response=reply_text,
        session_id="stream-1",
        reply_message_id="incoming-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_transport", ["voiceurl", "base64"])
async def test_requested_reply_is_prepared_once_and_atomically_replaced_with_standard_voice(
    plugin_module: Any,
    tmp_path: Path,
    configured_transport: str,
) -> None:
    """明确要求语音时，完整 Replyer 批次只合成一次且出站只剩一个语音组件。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    plugin.config.delivery.transport = configured_transport
    _rebuild_policy(plugin_module, plugin)
    audio = b"RIFF" + b"\x21" * 64
    service = FakeService(audio)
    plugin._service = service
    reply_text = "第一段。第二段。第三段。"
    decision_calls = 0
    real_decide = plugin._policy.decide

    async def count_decisions(context: Any) -> Any:
        nonlocal decision_calls
        decision_calls += 1
        return await real_decide(context)

    plugin._policy.decide = count_decisions

    prepare_result = await _prepare_replyer_turn(plugin, "请用语音回复", reply_text)

    assert prepare_result["action"] == "continue"
    prepared_kwargs = prepare_result["modified_kwargs"]
    assert prepared_kwargs["response"] == reply_text
    assert prepared_kwargs["skip_post_process"] is True
    assert prepared_kwargs["enable_splitter"] is False
    assert prepared_kwargs["enable_chinese_typo"] is False
    outbound = _outbound_text_message(
        reply_text,
        [
            {"type": "text", "data": "第一段。"},
            {"type": "text", "data": "第二段。第三段。"},
        ],
    )
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )
    replaced = _message_from_hook_result(build_result, outbound)

    assert build_result["action"] == "continue"
    assert len(replaced["raw_message"]) == 1
    voice_component = replaced["raw_message"][0]
    assert voice_component["type"] == "voice"
    assert voice_component["data"] == reply_text
    assert base64.b64decode(voice_component["binary_data_base64"]) == b"RIFF" + b"\x21" * 64
    assert all(component.get("type") != "text" for component in replaced["raw_message"])
    assert decision_calls == 1
    assert len(service.calls) == 1
    assert service.calls[0]["text"] == reply_text
    assert plugin.ctx.send.custom_calls == []
    assert plugin.ctx.capability_calls == []

    metadata = _only_artifact_metadata(tmp_path)
    assert metadata["send_outcome"] == "staged"
    assert metadata["trace"]["transport"] == "base64"
    additional_config = replaced["message_info"]["additional_config"]
    assert metadata["artifact_id"] in json.dumps(additional_config, ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("preexisting_reply", [False, True])
async def test_voice_replacement_drops_quote_and_preserves_original_history_text(
    plugin_module: Any,
    tmp_path: Path,
    preexisting_reply: bool,
) -> None:
    """QQ 语音不能携带引用组件，但内部历史仍保留完整回复正文。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x27" * 64)
    reply_text = "这段完整回复会保留在内部历史。"
    await _prepare_replyer_turn(plugin, "请用语音回复", reply_text)
    components = [{"type": "text", "data": reply_text}]
    if preexisting_reply:
        components.insert(0, {"type": "reply", "data": {"target_message_id": "incoming-1"}})
    outbound = _outbound_text_message(reply_text, components)

    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
        set_reply=True,
        storage_message=True,
    )
    modified_kwargs = build_result["modified_kwargs"]
    replaced = modified_kwargs["message"]

    assert modified_kwargs["set_reply"] is False
    assert replaced["processed_plain_text"] == reply_text
    assert len(replaced["raw_message"]) == 1
    voice_component = replaced["raw_message"][0]
    assert voice_component["type"] == "voice"
    assert voice_component["data"] == reply_text
    assert base64.b64decode(voice_component["binary_data_base64"]) == b"RIFF" + b"\x27" * 64
    assert all(component.get("type") != "text" for component in replaced["raw_message"])


@pytest.mark.asyncio
async def test_same_stream_ready_replies_are_claimed_independently_by_target_and_full_text(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """同一聊天流并发准备的完整回复按目标消息与正文各自替换，互不覆盖。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    audio = b"RIFF" + b"\x2a" * 64
    plugin._service = FakeService(audio)
    turns = [
        ("incoming-a", "请用语音回复第一条", "第一条完整回复。"),
        ("incoming-b", "第二条也请用语音回复", "第二条完整回复。"),
    ]
    for incoming_id, user_text, _reply_text in turns:
        await plugin.handle_inbound_context(
            message={
                "platform": "qq",
                "session_id": "stream-1",
                "message_id": incoming_id,
                "raw_message": [{"type": "text", "data": user_text}],
            }
        )

    prepare_results = await asyncio.gather(
        *(
            plugin.handle_before_reply_post_process(
                response=reply_text,
                session_id="stream-1",
                reply_message_id=incoming_id,
            )
            for incoming_id, _user_text, reply_text in turns
        )
    )
    assert all(result is not None and result["action"] == "continue" for result in prepare_results)

    # 故意倒序发送，证明 READY 计划不是“每个 stream 只留最后一个”。
    for incoming_id, _user_text, reply_text in reversed(turns):
        outbound = _outbound_text_message(reply_text)
        outbound["message_id"] = f"outgoing-{incoming_id}"
        outbound["reply_to"] = incoming_id
        build_result = await plugin.handle_after_build_message(
            message=outbound,
            stream_id="stream-1",
            processed_plain_text=reply_text,
        )
        replaced = _message_from_hook_result(build_result, outbound)
        assert build_result is not None and build_result["action"] == "continue"
        assert len(replaced["raw_message"]) == 1
        voice_component = replaced["raw_message"][0]
        assert voice_component["type"] == "voice"
        assert voice_component["data"] == reply_text
        assert base64.b64decode(voice_component["binary_data_base64"]) == audio

    assert len(plugin._inflight_artifacts) == 2


@pytest.mark.asyncio
async def test_ambiguous_same_stream_target_and_text_preserve_original_batch(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """无法从出站载荷区分的并发计划宁可全部保留文字，也不能串用另一回合音频。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x2d" * 64)
    reply_text = "两条并发回复恰好正文相同。"

    await _prepare_replyer_turn(plugin, "请用语音回复", reply_text)
    await _prepare_replyer_turn(plugin, "还是请用语音回复", reply_text)
    assert len(plugin._replacement_plans) == 2

    outbound = _outbound_text_message(reply_text)
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )

    assert build_result is None
    assert outbound["raw_message"] == [{"type": "text", "data": reply_text}]
    assert plugin._replacement_plans == {}
    assert plugin._inflight_artifacts == {}
    await asyncio.gather(*list(plugin._background_tasks))
    metadata_paths = list((tmp_path / "runtime" / "voice_artifacts").glob("*.json"))
    assert len(metadata_paths) == 2
    assert {
        json.loads(path.read_text(encoding="utf-8"))["send_outcome"] for path in metadata_paths
    } == {"skipped_stale"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("sent", "expected_outcome"), [(True, "sent"), (False, "failed")])
async def test_after_send_only_commits_replacement_artifact_outcome(
    plugin_module: Any,
    tmp_path: Path,
    sent: bool,
    expected_outcome: str,
) -> None:
    """after_send 只提交已替换语音的终态，绝不再调用 send.custom 补发。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x22" * 64)
    reply_text = "这是一整批回复。"
    await _prepare_replyer_turn(plugin, "发条语音吧", reply_text)
    outbound = _outbound_text_message(reply_text)
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )
    replaced = _message_from_hook_result(build_result, outbound)

    await plugin.handle_after_send(message=replaced, sent=sent)

    assert _only_artifact_metadata(tmp_path)["send_outcome"] == expected_outcome
    assert plugin.ctx.send.custom_calls == []
    assert plugin.ctx.capability_calls == []


@pytest.mark.asyncio
async def test_after_send_keeps_inflight_lease_until_terminal_outcome_is_committed(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """终态 sidecar 首次写失败时保留 lease，after_send 重试成功后才移除。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x2b" * 64)
    reply_text = "终态写入失败后仍可重试。"
    await _prepare_replyer_turn(plugin, "请发语音", reply_text)
    outbound = _outbound_text_message(reply_text)
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )
    replaced = _message_from_hook_result(build_result, outbound)
    artifact_id = next(iter(plugin._inflight_artifacts))

    store = plugin._artifact_store
    real_record_outcome = store.record_outcome
    attempts = 0

    def fail_first_outcome(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("sidecar commit failed once")
        return real_record_outcome(*args, **kwargs)

    store.record_outcome = fail_first_outcome

    await plugin.handle_after_send(message=replaced, sent=True)

    assert artifact_id in plugin._inflight_artifacts
    assert _only_artifact_metadata(tmp_path)["send_outcome"] == "staged"

    await plugin.handle_after_send(message=replaced, sent=True)

    assert artifact_id not in plugin._inflight_artifacts
    assert attempts == 2
    assert _only_artifact_metadata(tmp_path)["send_outcome"] == "sent"


@pytest.mark.asyncio
async def test_expired_ready_and_missing_after_send_artifacts_reach_terminal_states(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """未进入发送或发送链未回调的产物会被维护任务终结，不会永久占用活动 lease。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x28" * 64)
    reply_text = "需要追踪终态的完整回复。"

    await _prepare_replyer_turn(plugin, "请用语音回复", reply_text)
    plan_id, ready = next(iter(plugin._replacement_plans.items()))
    plugin._replacement_plans[plan_id] = replace(ready, created_at=0.0)
    await plugin._prune_replacement_plans()
    await asyncio.gather(*list(plugin._background_tasks))
    assert _only_artifact_metadata(tmp_path)["send_outcome"] == "skipped_stale"

    await _prepare_replyer_turn(plugin, "请用语音回复", reply_text)
    outbound = _outbound_text_message(reply_text)
    await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )
    _artifact_id, inflight = next(iter(plugin._inflight_artifacts.items()))
    inflight.started_at = 0.0
    await plugin._prune_inflight_artifacts()
    await asyncio.gather(*list(plugin._background_tasks))

    metadata_paths = list((tmp_path / "runtime" / "voice_artifacts").glob("*.json"))
    outcomes = {json.loads(path.read_text(encoding="utf-8"))["send_outcome"] for path in metadata_paths}
    assert outcomes == {"skipped_stale", "interrupted"}
    assert plugin._inflight_artifacts == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["config_reload", "unload"])
async def test_after_build_does_not_publish_claimed_plan_across_lifecycle_transition(
    plugin_module: Any,
    tmp_path: Path,
    transition: str,
) -> None:
    """计划被 claim 后若配置代次或生命周期改变，不得继续发布旧语音。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x2c" * 64)
    reply_text = "这条旧代次语音不能越过生命周期边界。"
    await _prepare_replyer_turn(plugin, "请发语音", reply_text)
    outbound = _outbound_text_message(reply_text)

    claim_started = asyncio.Event()
    release_claim = asyncio.Event()
    real_claim = plugin._claim_track_and_build_replacement

    async def block_before_claim(*args: Any, **kwargs: Any) -> Any:
        claim_started.set()
        await release_claim.wait()
        return await real_claim(*args, **kwargs)

    plugin._claim_track_and_build_replacement = block_before_claim
    build_task = asyncio.create_task(
        plugin.handle_after_build_message(
            message=outbound,
            stream_id="stream-1",
            processed_plain_text=reply_text,
        )
    )
    await claim_started.wait()

    if transition == "config_reload":
        plugin._schedule_config_reload = lambda target_epoch, task_name: None
        await plugin.on_config_update("self", {}, "1.3.0")
    else:
        # 本测试只验证 after_build 生命周期边界；避免卸载额外触发服务替身行为。
        plugin._service = None
        await plugin.on_unload()

    release_claim.set()
    build_result = await build_task

    assert build_result is None
    assert plugin._inflight_artifacts == {}


@pytest.mark.asyncio
async def test_unload_marks_inflight_replacement_as_interrupted(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """已经注入但缺少 after_send 回执的语音在卸载时记录 interrupted。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x2d" * 64)
    reply_text = "已经注入但发送结果未知。"
    await _prepare_replyer_turn(plugin, "请发语音", reply_text)
    outbound = _outbound_text_message(reply_text)
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )
    assert build_result is not None and build_result["action"] == "continue"
    assert plugin._inflight_artifacts

    plugin._service = None
    await plugin.on_unload()

    assert _only_artifact_metadata(tmp_path)["send_outcome"] == "interrupted"
    assert plugin._inflight_artifacts == {}


@pytest.mark.asyncio
async def test_frequency_hit_replaces_whole_reply_with_one_base64_voice_component(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """frequency 命中后语音替代整批文本，而不是在多个文字气泡后额外补发。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "frequency"
    plugin.config.policy.frequency_probability = 1.0
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    plugin.config.delivery.transport = "base64"
    _rebuild_policy(plugin_module, plugin)
    audio = b"RIFF" + b"\x23" * 64
    service = FakeService(audio)
    plugin._service = service
    reply_text = "完整的第一段。完整的第二段。"

    await _prepare_replyer_turn(plugin, "正常聊天", reply_text)
    outbound = _outbound_text_message(
        reply_text,
        [
            {"type": "text", "data": "完整的第一段。"},
            {"type": "text", "data": "完整的第二段。"},
        ],
    )
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )
    replaced = _message_from_hook_result(build_result, outbound)

    assert len(replaced["raw_message"]) == 1
    component = replaced["raw_message"][0]
    assert _voice_component_type(component) == "voice"
    assert component["data"] == reply_text
    assert base64.b64decode(component["binary_data_base64"]) == audio
    assert len(service.calls) == 1
    assert service.calls[0]["text"] == reply_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "probability", "user_text"),
    [
        ("requested", 0.25, "正常聊聊吧"),
        ("frequency", 0.0, "正常聊聊吧"),
        ("frequency", 1.0, "不要语音，只用文字回复"),
    ],
)
async def test_policy_miss_or_deny_preserves_original_text_message(
    plugin_module: Any,
    tmp_path: Path,
    mode: str,
    probability: float,
    user_text: str,
) -> None:
    """未命中和显式拒绝都不准备语音，也不改写原始文字消息。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = mode
    plugin.config.policy.frequency_probability = probability
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    service = FakeService(b"RIFF" + b"\x24" * 64)
    plugin._service = service
    reply_text = "仍然发送这一整批文字。"

    await _prepare_replyer_turn(plugin, user_text, reply_text)
    outbound = _outbound_text_message(reply_text)
    expected = json.loads(json.dumps(outbound, ensure_ascii=False))
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )

    assert _message_from_hook_result(build_result, outbound) == expected
    assert service.calls == []
    assert list((tmp_path / "runtime" / "voice_artifacts").glob("*.json")) == []


@pytest.mark.asyncio
async def test_synthesis_failure_keeps_text_and_does_not_register_replacement(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """发送前 TTS 失败时让原文字正常通过，不能留下会吞掉文本的半成品计划。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FailingService(b"RIFF" + b"\x25" * 64)
    reply_text = "合成失败后要保留的文字。"

    prepare_result = await _prepare_replyer_turn(plugin, "请语音回复", reply_text)
    outbound = _outbound_text_message(reply_text)
    expected = json.loads(json.dumps(outbound, ensure_ascii=False))
    build_result = await plugin.handle_after_build_message(
        message=outbound,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )

    assert prepare_result in (None, {"action": "continue"})
    assert _message_from_hook_result(build_result, outbound) == expected
    assert list((tmp_path / "runtime" / "voice_artifacts").glob("*.json")) == []
    assert plugin.ctx.send.custom_calls == []


@pytest.mark.asyncio
async def test_replacement_requires_exact_complete_reply_and_skips_rich_message(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """计划只匹配完整纯文本；分段文本或带图片消息不能被误吞。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "requested"
    plugin.config.emotion.mode = "fixed"
    plugin.config.scene.mode = "fixed"
    _rebuild_policy(plugin_module, plugin)
    plugin._service = FakeService(b"RIFF" + b"\x26" * 64)
    reply_text = "完整回复包含两段。这里是第二段。"
    await _prepare_replyer_turn(plugin, "用语音回答", reply_text)

    fragment = _outbound_text_message("完整回复包含两段。")
    fragment_result = await plugin.handle_after_build_message(
        message=fragment,
        stream_id="stream-1",
        processed_plain_text="完整回复包含两段。",
    )
    assert _message_from_hook_result(fragment_result, fragment) == fragment

    rich_message = _outbound_text_message(
        reply_text,
        [
            {"type": "text", "data": reply_text},
            {"type": "image", "data": "file:///tmp/example.png"},
        ],
    )
    expected = json.loads(json.dumps(rich_message, ensure_ascii=False))
    rich_result = await plugin.handle_after_build_message(
        message=rich_message,
        stream_id="stream-1",
        processed_plain_text=reply_text,
    )

    assert _message_from_hook_result(rich_result, rich_message) == expected


@pytest.mark.asyncio
async def test_after_send_never_enqueues_plain_reply_for_tts(plugin_module: Any, tmp_path: Path) -> None:
    """旧式“文字成功后再入队补发语音”路径必须彻底关闭。"""

    plugin = _prepare_plugin(plugin_module, tmp_path)
    plugin.config.policy.mode = "always"
    plugin._turn_correlator.mark_reply("stream-1", "incoming-1", "完整回复")
    await plugin.handle_after_send(
        message=_outbound_text_message("完整回复"),
        sent=True,
        typing=False,
        reply_message_id="incoming-1",
    )

    assert plugin._queue.empty()
    assert plugin.ctx.send.custom_calls == []
    assert plugin.ctx.capability_calls == []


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
    plugin.config.policy.mode = "appropriate"
    _rebuild_policy(plugin_module, plugin)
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
    _rebuild_policy(plugin_module, plugin)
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
    plugin.config.policy.mode = "appropriate"
    _rebuild_policy(plugin_module, plugin)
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
