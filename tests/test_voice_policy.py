"""自然语音五档策略、情绪/情景分类与 Replyer 回合关联测试。"""

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import pytest


def _make_bundle(plugin_module: Any, tmp_path: Path) -> Any:
    """构造带三个自动 profile 和一个手动 profile 的语音包。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    profiles = {
        name: bundle_module.VoiceReference(
            name=name,
            description=description,
            auto_enabled=name != "surprised",
            audio_path=tmp_path / f"{name}.wav",
            audio_sha256="0" * 64,
            audio_bytes=1,
            prompt_text=name,
            language="zh",
        )
        for name, description in {
            "neutral": "默认",
            "happy": "开心",
            "sad": "难过",
            "surprised": "惊讶",
        }.items()
    }
    return bundle_module.VoiceBundle(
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


def _context(policy_module: Any, *, user_text: str = "你好", reply_text: str = "你好呀") -> Any:
    """构造稳定的逻辑回复上下文。"""

    return policy_module.VoiceContext(
        turn_id="turn-1",
        stream_id="stream-1",
        message_id="message-1",
        user_text=user_text,
        reply_text=reply_text,
    )


def _make_policy(
    plugin_module: Any,
    tmp_path: Path,
    responses: List[Dict[str, Any]],
) -> tuple[Any, Any, List[Dict[str, Any]]]:
    """构造可注入 LLM 返回值的策略。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    calls: List[Dict[str, Any]] = []

    async def generate(**kwargs: Any) -> Dict[str, Any]:
        calls.append(kwargs)
        return responses[len(calls) - 1]

    policy = policy_module.VoicePolicy(
        config.policy,
        config.emotion,
        _make_bundle(plugin_module, tmp_path),
        generate,
        config.scene,
    )
    return policy, config, calls


@pytest.mark.asyncio
async def test_never_and_requested_modes_do_not_call_llm(plugin_module: Any, tmp_path: Path) -> None:
    """never 从不触发；requested 只响应当前用户自己的明确请求。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    policy, config, calls = _make_policy(plugin_module, tmp_path, [])
    config.policy.mode = "never"
    config.emotion.mode = "fixed"
    config.scene.mode = "fixed"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)
    assert (await policy.decide(_context(policy_module))).speak is False

    config.policy.mode = "requested"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)
    assert (await policy.decide(_context(policy_module, user_text="请用语音回复"))).speak is True
    assert (await policy.decide(_context(policy_module, user_text="请不要用语音回复"))).speak is False
    assert (await policy.decide(_context(policy_module, user_text="正常回答就好"))).speak is False
    assert calls == []


@pytest.mark.asyncio
async def test_requested_mode_treats_singing_and_vocal_performance_as_voice_requests(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """唱、哼、朗读和耳语属于声音表达请求，不需要额外指令入口。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    policy, config, calls = _make_policy(plugin_module, tmp_path, [])
    config.policy.mode = "requested"
    config.emotion.mode = "fixed"
    config.scene.mode = "fixed"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)

    for user_text in ("唱一段给我听", "哼一下吧", "朗读这一句", "悄悄说给我听"):
        assert (await policy.decide(_context(policy_module, user_text=user_text))).speak is True
    assert calls == []


@pytest.mark.asyncio
async def test_frequency_probability_has_exact_boundaries(plugin_module: Any, tmp_path: Path) -> None:
    """概率 0 永不触发、概率 1 总是触发，且固定情绪无需 LLM。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    policy, config, calls = _make_policy(plugin_module, tmp_path, [])
    config.policy.mode = "frequency"
    config.emotion.mode = "fixed"
    config.scene.mode = "fixed"
    config.policy.frequency_probability = 0.0
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)
    assert (await policy.decide(_context(policy_module))).speak is False

    config.policy.frequency_probability = 1.0
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)
    assert (await policy.decide(_context(policy_module))).speak is True
    assert calls == []


@pytest.mark.asyncio
async def test_appropriate_and_auto_emotion_share_one_llm_call(plugin_module: Any, tmp_path: Path) -> None:
    """情景门控和情绪选择由一次严格 JSON 分类共同完成。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    response = {
        "success": True,
        "response": (
            '{"speak":true,"voice_confidence":0.91,"profile":"happy","emotion_confidence":0.84,'
            '"scene":"stage","scene_confidence":0.83,"reason":"发音示范"}'
        ),
    }
    policy, config, calls = _make_policy(plugin_module, tmp_path, [response])
    config.policy.mode = "appropriate"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)

    decision = await policy.decide(
        _context(policy_module, user_text="这个词怎么念", reply_text="我示范一下这个词的读音。")
    )

    assert decision.speak is True
    assert decision.profile == "happy"
    assert decision.scene == "stage"
    assert decision.scene_confidence == pytest.approx(0.83)
    assert len(calls) == 1
    assert calls[0]["model"] == "utils"
    assert calls[0]["temperature"] == 0.0
    assert "普通问候、安慰、庆祝" in calls[0]["prompt"]


@pytest.mark.asyncio
async def test_auto_emotion_rejects_disabled_or_low_confidence_profile(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """未允许的 surprised 和低置信度情绪都回到 neutral。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    response = {
        "success": True,
        "response": (
            '{"speak":true,"voice_confidence":0.9,"profile":"surprised","emotion_confidence":0.99,'
            '"scene":"speech","scene_confidence":0.9,"reason":"意外"}'
        ),
    }
    policy, config, _ = _make_policy(plugin_module, tmp_path, [response])
    config.policy.mode = "always"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)

    decision = await policy.decide(_context(policy_module))

    assert decision.speak is True
    assert decision.profile == "neutral"
    assert decision.emotion_confidence == 0.0


@pytest.mark.asyncio
async def test_auto_scene_rejects_unknown_or_low_confidence_scene(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """情景不在白名单或置信度不足时稳定回到 speech。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    response = {
        "success": True,
        "response": (
            '{"speak":true,"voice_confidence":0.9,"profile":"neutral","emotion_confidence":0.9,'
            '"scene":"singing","scene_confidence":0.99,"reason":"用户提到歌曲"}'
        ),
    }
    policy, config, _ = _make_policy(plugin_module, tmp_path, [response])
    config.policy.mode = "always"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)

    decision = await policy.decide(_context(policy_module, user_text="聊聊一首歌"))

    assert decision.speak is True
    assert decision.scene == "speech"
    assert decision.scene_confidence == 0.0


@pytest.mark.asyncio
async def test_triggered_voice_uses_default_profile_when_only_emotion_model_fails(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """always/requested/frequency 已触发后，情绪分类故障不应改变频率语义。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    failed_response = {"success": False, "error": "utils unavailable"}
    policy, config, _ = _make_policy(plugin_module, tmp_path, [failed_response])
    config.policy.mode = "always"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)

    decision = await policy.decide(_context(policy_module))

    assert decision.speak is True
    assert decision.profile == "neutral"
    assert "utils unavailable" in decision.warning


@pytest.mark.asyncio
async def test_appropriate_mode_does_not_guess_when_situation_model_fails(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """appropriate 的核心门控失败时保持纯文字并让错误完整暴露。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    policy, config, _ = _make_policy(
        plugin_module,
        tmp_path,
        [{"success": False, "error": "utils unavailable"}],
    )
    config.policy.mode = "appropriate"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)

    with pytest.raises(policy_module.VoicePolicyError, match="utils unavailable"):
        await policy.decide(_context(policy_module))


def test_turn_correlator_ignores_quoted_request_and_accepts_reply_segments(plugin_module: Any) -> None:
    """引用正文不会触发 requested，Replyer 首段和 typing 分段共享 turn_id。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    correlator = policy_module.TurnCorrelator(300.0, 60.0, 16)
    correlator.capture_inbound(
        {
            "session_id": "stream-1",
            "message_id": "incoming-1",
            "raw_message": [
                {"type": "reply", "data": {"target_message_content": "请发语音"}},
                {"type": "text", "data": "还是文字回答吧"},
            ],
            "processed_plain_text": "请发语音\n还是文字回答吧",
        },
        now=1.0,
    )
    turn_id = correlator.mark_reply("stream-1", "incoming-1", "完整的 Replyer 候选", now=2.0)

    assert correlator.accept_sent("stream-1", "other", False, message_id="foreign-1", now=3.0) is None
    first = correlator.accept_sent("stream-1", "incoming-1", False, message_id="sent-1", now=3.0)
    second = correlator.accept_sent("stream-1", "sent-1", True, message_id="sent-2", now=4.0)

    assert first is not None and first.turn_id == turn_id
    assert second is not None and second.turn_id == turn_id
    assert first.user_text == "还是文字回答吧"
    assert first.reply_text == "完整的 Replyer 候选"


def test_turn_correlator_matches_exact_inbound_message_in_busy_group(plugin_module: Any) -> None:
    """同群消息交错时，Replyer 只消费它实际回复的入站消息。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    correlator = policy_module.TurnCorrelator(300.0, 60.0, 16)
    correlator.capture_inbound(
        {
            "session_id": "group-1",
            "message_id": "from-a",
            "raw_message": [{"type": "text", "data": "不要语音"}],
        },
        now=1.0,
    )
    correlator.capture_inbound(
        {
            "session_id": "group-1",
            "message_id": "from-b",
            "raw_message": [{"type": "text", "data": "please use voice"}],
        },
        now=2.0,
    )
    correlator.mark_reply("group-1", "from-a", "回复 A", now=3.0)

    context = correlator.accept_sent("group-1", "from-a", False, message_id="sent-a", now=4.0)

    assert context is not None
    assert context.user_text == "不要语音"


def test_turn_correlator_renews_window_after_each_accepted_segment(plugin_module: Any) -> None:
    """长分段回复按最近一次成功分段续期，不按整次回复绝对时长过期。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    correlator = policy_module.TurnCorrelator(300.0, 60.0, 16)
    correlator.mark_reply("stream-1", "incoming-1", "长回复", now=0.0)

    first = correlator.accept_sent("stream-1", "incoming-1", False, message_id="sent-1", now=59.0)
    second = correlator.accept_sent("stream-1", "sent-1", True, message_id="sent-2", now=118.0)

    assert first is not None
    assert second is not None
    assert second.turn_id == first.turn_id


def test_turn_correlator_rejects_unrelated_typing_send_after_first_segment(plugin_module: Any) -> None:
    """同流第三方 typing 文本未引用目标或上一分段时不能误入 Replyer 语音回合。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    correlator = policy_module.TurnCorrelator(300.0, 60.0, 16)
    correlator.mark_reply("stream-1", "incoming-1", "两段回复", now=1.0)

    first = correlator.accept_sent(
        "stream-1",
        "incoming-1",
        False,
        message_id="reply-segment-1",
        now=2.0,
    )
    unrelated = correlator.accept_sent(
        "stream-1",
        "unrelated-target",
        True,
        message_id="plugin-message",
        now=3.0,
    )
    second = correlator.accept_sent(
        "stream-1",
        "reply-segment-1",
        True,
        message_id="reply-segment-2",
        now=4.0,
    )

    assert first is not None
    assert unrelated is None
    assert second is not None and second.turn_id == first.turn_id


@pytest.mark.asyncio
async def test_requested_mode_handles_common_request_and_denial(plugin_module: Any, tmp_path: Path) -> None:
    """中英文语音请求需有明确动作，text-only 等拒绝表达始终优先。"""

    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    policy, config, _ = _make_policy(plugin_module, tmp_path, [])
    config.policy.mode = "requested"
    config.emotion.mode = "fixed"
    config.scene.mode = "fixed"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)

    for user_text in [
        "Please use voice",
        "请语音回复一下",
        "语音回复一下",
        "讲故事给我听",
        "read aloud",
    ]:
        assert (await policy.decide(_context(policy_module, user_text=user_text))).speak is True
    for user_text in ["No voice, please", "只用文字回复", "text only", "only typing please"]:
        assert (await policy.decide(_context(policy_module, user_text=user_text))).speak is False
    assert (await policy.decide(_context(policy_module, user_text="The voice model is local"))).speak is False

    config.policy.mode = "always"
    policy = policy_module.VoicePolicy(config.policy, config.emotion, policy.bundle, policy.llm_generate, config.scene)
    assert (await policy.decide(_context(policy_module, user_text="只用文字回复"))).speak is False


def test_auto_emotion_requires_auto_enabled_default_profile(plugin_module: Any, tmp_path: Path) -> None:
    """自动模式的低置信度默认项本身也必须是可自动选择的 profile。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    config.emotion.default_profile = "surprised"
    config.emotion.allowed_profiles = ["surprised"]

    with pytest.raises(policy_module.VoicePolicyError, match="auto_enabled=false"):
        policy_module.VoicePolicy(
            config.policy,
            config.emotion,
            _make_bundle(plugin_module, tmp_path),
            lambda: None,
            config.scene,
        )


def test_fixed_scene_ignores_unused_auto_list_but_auto_requires_bundle_support(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """fixed 只约束默认情景；auto 白名单必须完全落在 bundle 支持范围内。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    policy_module = __import__(f"{plugin_module.__name__}.voice_policy", fromlist=["voice_policy"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    bundle = replace(
        _make_bundle(plugin_module, tmp_path),
        rendering=bundle_module.VoiceRendering(
            scene_catalog="vdp-scene-v1",
            default_scene="speech",
            supported_scenes=("speech",),
            scene_reference_profiles={},
            profile_sampling_overrides={},
        ),
    )
    config.scene.mode = "fixed"

    policy_module.VoicePolicy(config.policy, config.emotion, bundle, lambda: None, config.scene)

    config.scene.mode = "auto"
    with pytest.raises(policy_module.VoicePolicyError, match="未支持的情景"):
        policy_module.VoicePolicy(config.policy, config.emotion, bundle, lambda: None, config.scene)
