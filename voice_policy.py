"""语音出现策略、会话轮次代次（turn_generation）跟踪与单次情感/场景分类。"""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
from typing import Any, Awaitable, Callable, Dict, List, Optional, Pattern, Tuple

import asyncio
import json
import re

from .config_models import EmotionConfig, SceneConfig, VoicePolicyConfig
from .voice_bundle import VoiceBundle
from .voice_rendering import EmotionSegment, emotion_sentences, parse_emotion_segments
from .voice_scenes import SCENE_ORDER, SceneName, scene_profile


LLMGenerate = Callable[..., Awaitable[Dict[str, Any]]]


class VoicePolicyError(RuntimeError):
    """语音策略配置或模型决策错误。"""


@dataclass(frozen=True)
class TurnContext:
    """一次逻辑回复的上下文快照与会话单调代次。"""

    turn_id: str
    stream_id: str
    turn_generation: int
    user_text: str
    reply_text: str
    chat_type: str
    is_mentioned: bool
    platform: str = ""


@dataclass(frozen=True)
class VoiceContext:
    turn_id: str
    stream_id: str
    message_id: str
    user_text: str
    reply_text: str
    chat_type: str = "unknown"
    is_mentioned: bool = False


@dataclass(frozen=True)
class VoiceDecision:
    speak: bool
    profile: str
    reason: str
    voice_confidence: float
    emotion_confidence: float
    scene: str = SceneName.SPEECH.value
    scene_confidence: float = 1.0
    warning: str = ""
    segments: Tuple[EmotionSegment, ...] = ()


@dataclass(frozen=True)
class _InboundMessage:
    message_id: str
    text: str
    captured_at: float
    chat_type: str
    is_mentioned: bool
    platform: str


def extract_inbound_text(message: Dict[str, Any]) -> str:
    """只读取入站消息顶层文本段，避免引用正文误触发语音请求正则。"""
    raw_message = message.get("raw_message")
    if not isinstance(raw_message, list):
        return ""
    text_parts: List[str] = []
    has_nested = False
    for comp in raw_message:
        if not isinstance(comp, dict):
            continue
        kind = str(comp.get("type") or "").strip().lower()
        if kind in {"reply", "forward"}:
            has_nested = True
            continue
        if kind == "text" and isinstance(comp.get("data"), str):
            text_parts.append(comp["data"])
    text = "".join(text_parts).strip()
    if text or has_nested:
        return text
    processed = message.get("processed_plain_text")
    return processed.strip() if isinstance(processed, str) else ""


class TurnCorrelator:
    """维护按会话隔离的入站消息快照、平台归属与单调递增 turn_generation。"""

    def __init__(self, context_ttl_seconds: float, reply_window_seconds: float, capacity: int) -> None:
        self.context_ttl_seconds = context_ttl_seconds
        self.reply_window_seconds = reply_window_seconds
        self.capacity = capacity
        self._inbound: OrderedDict[Tuple[str, str], _InboundMessage] = OrderedDict()
        self._latest_inbound_by_stream: OrderedDict[str, _InboundMessage] = OrderedDict()
        self._session_platforms: OrderedDict[str, str] = OrderedDict()
        self._turn_generations: OrderedDict[str, int] = OrderedDict()
        self._seq = 0

    def current_generation(self, stream_id: str) -> int:
        return self._turn_generations.get(stream_id.strip(), 0)

    def session_platform(self, stream_id: str) -> str:
        return self._session_platforms.get(stream_id.strip(), "")

    def capture_inbound(self, message: Dict[str, Any], now: Optional[float] = None) -> int:
        """记录入站消息并推进该会话的 turn_generation，使过期的在途语音合成可即时废止。"""
        stream_id = str(message.get("session_id") or "").strip()
        platform = str(message.get("platform") or "").strip().lower()
        if stream_id and platform:
            self._session_platforms[stream_id] = platform
            self._session_platforms.move_to_end(stream_id)
            self._trim(self._session_platforms)
        if bool(message.get("is_command")) or bool(message.get("is_notify")) or not stream_id:
            return self.current_generation(stream_id)

        next_gen = self._turn_generations.get(stream_id, 0) + 1
        self._turn_generations[stream_id] = next_gen
        self._turn_generations.move_to_end(stream_id)
        self._trim(self._turn_generations)

        message_id = str(message.get("message_id") or "").strip()
        text = extract_inbound_text(message)
        if not message_id or not text:
            return next_gen

        captured_at = monotonic() if now is None else now
        msg_info = message.get("message_info")
        group_info = msg_info.get("group_info") if isinstance(msg_info, dict) else None
        chat_type = "group" if isinstance(group_info, dict) and group_info.get("group_id") else "private"
        entry = _InboundMessage(
            message_id=message_id,
            text=text,
            captured_at=captured_at,
            chat_type=chat_type,
            is_mentioned=bool(message.get("is_mentioned") or message.get("is_at")),
            platform=platform,
        )
        key = (stream_id, message_id)
        self._inbound[key] = entry
        self._inbound.move_to_end(key)
        self._trim(self._inbound)
        self._latest_inbound_by_stream[stream_id] = entry
        self._latest_inbound_by_stream.move_to_end(stream_id)
        self._trim(self._latest_inbound_by_stream)
        return next_gen

    def discard_inbound(self, message: Dict[str, Any]) -> None:
        stream_id = str(message.get("session_id") or "").strip()
        message_id = str(message.get("message_id") or "").strip()
        if stream_id and message_id:
            self._inbound.pop((stream_id, message_id), None)

    def prepare_reply(
        self,
        stream_id: str,
        reply_message_id: str,
        reply_text: str = "",
        now: Optional[float] = None,
    ) -> TurnContext:
        """非破坏性读取目标消息快照（支持同目标重试），并绑定当前 turn_generation。"""
        normalized_stream = str(stream_id or "").strip()
        if not normalized_stream:
            raise VoicePolicyError("Replyer 缺少有效 session_id")
        current_time = monotonic() if now is None else now
        target_id = str(reply_message_id or "").strip()
        inbound = self._inbound.get((normalized_stream, target_id)) if target_id else None
        if inbound is None:
            inbound = self._latest_inbound_by_stream.get(normalized_stream)
        user_text = ""
        chat_type = "unknown"
        is_mentioned = False
        platform = self.session_platform(normalized_stream)
        if inbound is not None and current_time - inbound.captured_at <= self.context_ttl_seconds:
            user_text = inbound.text
            chat_type = inbound.chat_type
            is_mentioned = inbound.is_mentioned
            platform = inbound.platform or platform
        self._seq += 1
        gen = self.current_generation(normalized_stream)
        return TurnContext(
            turn_id=f"{normalized_stream}:{gen}:{self._seq}",
            stream_id=normalized_stream,
            turn_generation=gen,
            user_text=user_text,
            reply_text=str(reply_text or "").strip(),
            chat_type=chat_type,
            is_mentioned=is_mentioned,
            platform=platform,
        )

    def _trim(self, entries: OrderedDict[Any, Any]) -> None:
        while len(entries) > self.capacity:
            entries.popitem(last=False)


class VoicePolicy:
    """根据配置的媒介策略和单次 LLM 分类决定是否发声及逐句情绪/场景。"""

    def __init__(
        self,
        policy: VoicePolicyConfig,
        emotion: EmotionConfig,
        bundle: VoiceBundle,
        llm_generate: LLMGenerate,
        scene: Optional[SceneConfig] = None,
    ) -> None:
        self.policy = policy.model_copy(deep=True)
        self.emotion = emotion.model_copy(deep=True)
        self.scene = (scene or SceneConfig()).model_copy(deep=True)
        self.bundle = bundle
        self.llm_generate = llm_generate
        self._request_patterns = self._compile_patterns(self.policy.request_patterns, "request_patterns")
        self._deny_patterns = self._compile_patterns(self.policy.deny_patterns, "deny_patterns")
        self._allowed_profiles = self._validate_profiles()
        self._allowed_scenes = self._validate_scenes()

    async def decide(self, context: VoiceContext, *, force_speak_override: bool = False) -> VoiceDecision:
        default_profile = self.emotion.default_profile.strip()
        default_scene = self.scene.default_scene.strip()
        if not force_speak_override:
            if self.policy.mode == "never":
                return self._skip(default_profile, default_scene, "mode=never")
            if self._matches(self._deny_patterns, context.user_text):
                return self._skip(default_profile, default_scene, "用户明确要求不要语音")

        explicitly_requested = force_speak_override or self._matches(self._request_patterns, context.user_text)
        if self.policy.mode == "requested" and not explicitly_requested:
            return self._skip(default_profile, default_scene, "未检测到用户语音请求")
        if self.policy.mode == "frequency" and not explicitly_requested:
            draw = self._deterministic_draw(context)
            if draw >= self.policy.frequency_probability:
                return self._skip(default_profile, default_scene, f"frequency draw={draw:.6f}")

        needs_situation = self.policy.mode == "appropriate" and not explicitly_requested
        needs_emotion = self.emotion.mode == "auto"
        needs_scene = self.scene.mode == "auto"
        if not needs_situation and not needs_emotion and not needs_scene:
            return VoiceDecision(True, default_profile, "固定策略触发", 1.0, 1.0, default_scene, 1.0)

        classified = await self._classify(context, force_speak=not needs_situation)
        voice_conf = classified["voice_confidence"]
        if needs_situation:
            if not classified["speak"]:
                return self._skip(default_profile, default_scene, classified["reason"], voice_conf)
            if voice_conf < self.policy.minimum_voice_confidence:
                return self._skip(default_profile, default_scene, f"语音置信度不足: {voice_conf:.3f}", voice_conf)

        profile = default_profile
        emo_conf = classified["emotion_confidence"]
        if (
            needs_emotion
            and classified["profile"] in self._allowed_profiles
            and emo_conf >= self.emotion.minimum_confidence
        ):
            profile = classified["profile"]

        selected_scene = default_scene
        scene_conf = classified["scene_confidence"]
        if needs_scene and classified["scene"] in self._allowed_scenes and scene_conf >= self.scene.minimum_confidence:
            selected_scene = classified["scene"]

        segments: Tuple[EmotionSegment, ...] = ()
        if needs_emotion and emo_conf >= self.emotion.minimum_confidence and classified.get("segments") is not None:
            phrases = emotion_sentences(context.reply_text)
            raw_segments = classified["segments"]
            if not isinstance(raw_segments, list) or len(raw_segments) != len(phrases):
                raise VoicePolicyError("情绪分段数量与原文句数不一致")
            mapped: List[Dict[str, Any]] = []
            for idx, item in enumerate(raw_segments):
                if not isinstance(item, dict) or item.get("phrase") != idx or set(item) - {"phrase", "profile", "pace"}:
                    raise VoicePolicyError(f"第 {idx} 句情绪标注结构非法")
                mapped.append({"text": phrases[idx], "profile": item.get("profile"), "pace": item.get("pace", 1.0)})
            try:
                segments = parse_emotion_segments(mapped, context.reply_text, self._allowed_profiles)
            except ValueError as exc:
                raise VoicePolicyError(f"情绪片段无效: {exc}") from exc

        return VoiceDecision(
            speak=True,
            profile=profile,
            reason=classified["reason"],
            voice_confidence=voice_conf,
            emotion_confidence=emo_conf,
            scene=selected_scene,
            scene_confidence=scene_conf,
            warning=scene_profile(selected_scene).capability_note,
            segments=segments,
        )

    def _validate_profiles(self) -> List[str]:
        default_profile = self.emotion.default_profile.strip()
        if not default_profile:
            raise VoicePolicyError("emotion.default_profile 不能为空")
        default_ref = self.bundle.require_profile(default_profile)
        listed: List[str] = []
        allowed: List[str] = []
        for raw in self.emotion.allowed_profiles:
            name = raw.strip()
            if not name or name in listed:
                continue
            listed.append(name)
            if self.bundle.require_profile(name).auto_enabled:
                allowed.append(name)
        if self.emotion.mode == "auto":
            if default_profile not in listed or not default_ref.auto_enabled or not allowed:
                raise VoicePolicyError(f"auto 模式默认 profile 必须启用且在 allowed_profiles 中: {default_profile}")
        return allowed

    def _validate_scenes(self) -> List[str]:
        known = {s.value for s in SCENE_ORDER}
        bundle_scenes = set(self.bundle.supported_scenes)
        default_scene = self.scene.default_scene.strip().lower()
        if default_scene not in known or default_scene not in bundle_scenes:
            raise VoicePolicyError(f"默认情景不受支持: {default_scene}")
        allowed: List[str] = []
        for raw in self.scene.allowed_scenes:
            s = raw.strip().lower()
            if not s or s in allowed:
                continue
            if s not in known or (self.scene.mode == "auto" and s not in bundle_scenes):
                raise VoicePolicyError(f"allowed_scenes 包含未支持情景: {s}")
            allowed.append(s)
        if self.scene.mode == "auto" and (default_scene not in allowed or not allowed):
            raise VoicePolicyError(f"auto 模式默认情景必须在 allowed_scenes 中: {default_scene}")
        for raw_s, raw_p in self.scene.reference_profiles.items():
            if raw_s.strip().lower() not in known:
                raise VoicePolicyError(f"scene.reference_profiles 包含未知情景: {raw_s!r}")
            self.bundle.require_profile(raw_p.strip())
        return allowed

    @staticmethod
    def _compile_patterns(patterns: List[str], field_name: str) -> List[Pattern[str]]:
        compiled: List[Pattern[str]] = []
        for idx, pat in enumerate(patterns):
            try:
                compiled.append(re.compile(pat, flags=re.IGNORECASE))
            except re.error as exc:
                raise VoicePolicyError(f"policy.{field_name}[{idx}] 正则无效: {exc}") from exc
        return compiled

    @staticmethod
    def _matches(patterns: List[Pattern[str]], text: str) -> bool:
        return any(p.search(text) is not None for p in patterns)

    @staticmethod
    def _deterministic_draw(context: VoiceContext) -> float:
        parts = [context.turn_id, context.stream_id, context.message_id, context.reply_text]
        material = "\0".join(parts).encode("utf-8")
        return int.from_bytes(sha256(material).digest()[:8], "big") / float(2**64)

    async def _classify(self, context: VoiceContext, force_speak: bool) -> Dict[str, Any]:
        phrases = emotion_sentences(context.reply_text)
        emo_rule = (
            "开启（segments 必须按顺序逐条标注全部短语，pace 0.9~1.1）"
            if self.emotion.mode == "auto"
            else "关闭（省略 segments）"
        )
        speak_rule = "是（speak=true）" if force_speak else "否（仅当声音承载文字无法替代的信息时 speak=true）"
        prompt = "\n".join([
            "你是语音回复策略分类器。只输出单个 JSON 对象，不要解释或代码块。",
            '格式：{"speak":true,"voice_confidence":0.0,"profile":"neutral","emotion_confidence":0.0,'
            '"scene":"speech","scene_confidence":0.0,"reason":"不超过30字",'
            '"segments":[{"phrase":0,"profile":"neutral","pace":1.0}]}',
            f"自动情绪：{emo_rule}",
            "待标注句子：" + json.dumps([{"phrase": i, "text": p} for i, p in enumerate(phrases)], ensure_ascii=False),
            f"本次必须发声：{speak_rule}",
            f"语音预期：{self.policy.expectation}",
            f"情绪预期：{self.emotion.expectation}",
            f"情景预期：{self.scene.expectation}",
            "可选 profile：" + "；".join(f"{p}({self.bundle.profiles[p].description})" for p in self._allowed_profiles),
            "可选 scene：" + "；".join(f"{s}({scene_profile(s).description})" for s in self._allowed_scenes),
            f"用户消息：<user>{context.user_text}</user>",
            f"回复正文：<reply>{context.reply_text}</reply>",
        ])
        timeout = self.policy.decision_timeout_seconds
        try:
            result = await asyncio.wait_for(
                self.llm_generate(
                    prompt=prompt,
                    model=self.policy.decision_model,
                    temperature=self.policy.decision_temperature,
                    max_tokens=(
                        max(self.policy.decision_max_tokens, min(1000, 300 + len(context.reply_text) * 3))
                        if self.emotion.mode == "auto" else self.policy.decision_max_tokens
                    ),
                    timeout_ms=int(timeout * 1000),
                    response_format={"type": "json_object"},
                ),
                timeout=timeout + 1.0,
            )
        except TimeoutError as exc:
            raise VoicePolicyError(f"语音决策超时 ({timeout:.1f}s)") from exc
        except Exception as exc:
            raise VoicePolicyError(f"语音决策调用异常: {exc}") from exc
        if not isinstance(result, dict) or result.get("success") is not True:
            raise VoicePolicyError(f"语音决策调用失败: {result.get('error') if isinstance(result, dict) else result}")
        raw = str(result.get("response") or "").strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise VoicePolicyError("语音决策未返回 JSON 对象")
        try:
            payload = json.loads(raw[start : end + 1])
        except json.JSONDecodeError as exc:
            raise VoicePolicyError(f"语音决策 JSON 解析失败: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("speak"), bool):
            raise VoicePolicyError("语音决策缺少布尔 speak 字段")

        profile = str(payload.get("profile") or "").strip()
        if profile not in self._allowed_profiles:
            raise VoicePolicyError(f"语音决策返回了未授权的 profile={profile!r}")
        scene = str(payload.get("scene") or "").strip().lower()
        if scene not in self._allowed_scenes:
            raise VoicePolicyError(f"语音决策返回了未授权的 scene={scene!r}")

        return {
            "speak": True if force_speak else payload["speak"],
            "profile": profile,
            "reason": str(payload.get("reason") or "模型分类").strip()[:120],
            "voice_confidence": self._conf(payload.get("voice_confidence"), "voice_confidence"),
            "emotion_confidence": self._conf(payload.get("emotion_confidence"), "emotion_confidence"),
            "scene": scene,
            "scene_confidence": self._conf(payload.get("scene_confidence"), "scene_confidence"),
            "segments": payload.get("segments"),
        }

    @staticmethod
    def _conf(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise VoicePolicyError(f"语音决策 {name} 必须是 [0, 1] 数值")
        return float(value)

    @staticmethod
    def _skip(profile: str, scene: str, reason: str, confidence: float = 1.0) -> VoiceDecision:
        return VoiceDecision(False, profile, reason, confidence, 1.0, scene, 1.0)
