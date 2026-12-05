"""MaiBot 多模态语音插件：原生 ReplyExtension 单轮统一决策 + 策略回退 + turn_generation 防过期。"""

from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4

import asyncio
import base64
import json

from maibot_sdk import Command, HookHandler, MaiBotPlugin, ReplyExtension
from maibot_sdk.types import ErrorPolicy, HookMode, HookOrder

from .config_models import CUSTOM_VOICE_MODEL, GPTSoVITSVoicePluginConfig
from .voice_artifacts import ArtifactTrace, VoiceArtifact, VoiceArtifactStore
from .voice_bundle import VoiceBundle, load_voice_bundle
from .voice_language import extract_json_array, validate_voice_language, voice_language_prompt
from .voice_policy import TurnCorrelator, VoiceContext, VoicePolicy
from .voice_rendering import EmotionSegment, emotion_sentences
from .voice_scenes import SCENE_CATALOG_ID, SCENE_ORDER
from .voice_service import GPTSoVITSError, GPTSoVITSService, extract_text_segments


_PLUGIN_DIR = Path(__file__).resolve().parent
_CONTROL_TEXT_MARKER = "[dogtwomey.gpt-sovits-voice-plugin:control]"
_ARTIFACT_IDS_KEY = "gpt_sovits_voice_artifact_ids"
_MAX_RPC_BASE64_BYTES = 12_000_000

_VOICE_CAPABILITY_PROMPT = (
    "当前会话已接入本地多情感语音扩展，群聊与私聊均支持发送语音。"
    "需要发语音时，可在 reply 工具的 plugin_options 中启用本语音扩展并指定情景/情绪，"
    "或直接生成自然适合朗读的回复正文（不要声称无法发语音，不要夹带括号舞台指示或列表代码）。"
    "回复正文沿用当前对话语言；跨语种配音由合成链路自动转译。"
)


@dataclass(frozen=True)
class VoicePart:
    text: str
    artifact: VoiceArtifact
    audio_b64: str


@dataclass(frozen=True)
class ReadyVoiceBatch:
    id: str
    stream_id: str
    reply_message_id: str
    turn_generation: int
    config_epoch: int
    reply_text: str
    parts: Tuple[VoicePart, ...]
    created_at: float


class GPTSoVITSVoicePlugin(MaiBotPlugin):
    """通过原生 ReplyExtension 与按会话代次保护的批次替换输出角色语音。"""

    config_model = GPTSoVITSVoicePluginConfig

    def __init__(self) -> None:
        super().__init__()
        self._service: Optional[GPTSoVITSService] = None
        self._service_guard = asyncio.Lock()
        self._bundle: Optional[VoiceBundle] = None
        self._policy: Optional[VoicePolicy] = None
        self._correlator: Optional[TurnCorrelator] = None
        self._artifact_store: Optional[VoiceArtifactStore] = None
        self._ready_batches: OrderedDict[str, ReadyVoiceBatch] = OrderedDict()
        self._extension_active_replies: Set[str] = set()
        self._background_tasks: Set[asyncio.Task[Any]] = set()
        self._config_epoch = 0
        self._closing = False
        self._last_error = ""

    def get_webui_config_schema(self, **metadata: str) -> Dict[str, Any]:
        schema = super().get_webui_config_schema(**metadata)
        fields = schema["sections"]["bundle"]["fields"]
        fields["selected_model"].update(
            ui_type="select",
            choices=[CUSTOM_VOICE_MODEL, *(c.name for c in self.config.bundle.candidates)],
        )
        return schema

    # region Lifecycle
    async def on_load(self) -> None:
        self._closing = False
        self._artifact_store = VoiceArtifactStore(
            root_dir=self.ctx.paths.runtime_dir.resolve() / "voice_artifacts",
            retention_seconds=self.config.artifacts.retention_seconds,
            max_artifacts=self.config.artifacts.max_artifacts,
            max_total_bytes=self.config.artifacts.max_total_bytes,
            event_log_max_bytes=self.config.artifacts.event_log_max_bytes,
            napcat_protection_seconds=self.config.delivery.file_cleanup_delay_seconds,
            logger=self.ctx.logger,
        )
        await asyncio.to_thread(self._artifact_store.maintain)
        self._track_task(asyncio.create_task(self._maintenance_loop(), name="voice-artifact-maintenance"))

        if self.config.plugin.enabled:
            await self._rebuild_runtime(prewarm=self.config.provider.prewarm_on_load)
        self.ctx.logger.info(
            "语音插件已加载: policy=%s scene=%s sox=%s",
            self.config.policy.mode,
            self.config.scene.mode,
            self.config.postprocess.sox.enabled,
        )

    async def on_unload(self) -> None:
        self._closing = True
        for batch in list(self._ready_batches.values()):
            await self._mark_parts(batch.parts, "cancelled")
        self._ready_batches.clear()
        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()
        async with self._service_guard:
            if self._service is not None:
                await self._service.close()
                self._service = None
        self._bundle = None
        self._policy = None
        self._correlator = None
        self._artifact_store = None

    async def on_config_update(self, scope: str, config_data: Dict[str, Any], version: str) -> None:
        del config_data, version
        if scope != "self" or self._closing:
            return
        self._config_epoch += 1
        for batch in list(self._ready_batches.values()):
            await self._mark_parts(batch.parts, "skipped_stale")
        self._ready_batches.clear()
        if self._artifact_store is not None:
            await asyncio.to_thread(
                self._artifact_store.reconfigure,
                retention_seconds=self.config.artifacts.retention_seconds,
                max_artifacts=self.config.artifacts.max_artifacts,
                max_total_bytes=self.config.artifacts.max_total_bytes,
                event_log_max_bytes=self.config.artifacts.event_log_max_bytes,
                napcat_protection_seconds=self.config.delivery.file_cleanup_delay_seconds,
            )
        self._track_task(
            asyncio.create_task(
                self._rebuild_runtime(prewarm=self.config.provider.prewarm_on_load),
                name=f"voice-config-reload-{self._config_epoch}",
            )
        )

    async def _rebuild_runtime(self, *, prewarm: bool) -> None:
        try:
            if not self.config.plugin.enabled:
                async with self._service_guard:
                    if self._service is not None:
                        await self._service.close()
                    self._service = None
                    self._bundle = None
                    self._policy = None
                    self._correlator = None
                return
            bundle = await asyncio.to_thread(load_voice_bundle, self.config.bundle.resolve_manifest_path(), _PLUGIN_DIR)
            policy = VoicePolicy(
                policy=self.config.policy,
                emotion=self.config.emotion,
                bundle=bundle,
                llm_generate=self.ctx.llm.generate,
                scene=self.config.scene,
            )
            correlator = TurnCorrelator(
                context_ttl_seconds=self.config.policy.context_ttl_seconds,
                reply_window_seconds=self.config.policy.reply_window_seconds,
                capacity=self.config.policy.context_capacity,
            )
            new_service = await asyncio.to_thread(
                GPTSoVITSService,
                self.config.provider,
                bundle,
                self.config.inference,
                self.config.bundle.verify_hashes,
                self.ctx.paths.runtime_dir,
                self.ctx.paths.data_dir,
                self.ctx.logger,
                self.config.postprocess.sox,
            )
            async with self._service_guard:
                old_service = self._service
                self._bundle = bundle
                self._policy = policy
                self._correlator = correlator
                self._service = new_service
                if old_service is not None:
                    await old_service.close()
            self._last_error = ""
            if prewarm:
                self._track_task(asyncio.create_task(self._prewarm(new_service), name="voice-prewarm"))
        except Exception as exc:
            self._record_error("构建语音运行时失败", exc)

    async def _prewarm(self, service: GPTSoVITSService) -> None:
        try:
            await service.ensure_ready()
        except Exception as exc:
            self._record_error("语音服务后台预热失败", exc)

    async def _maintenance_loop(self) -> None:
        while not self._closing:
            await asyncio.sleep(max(15.0, min(60.0, self.config.artifacts.retention_seconds / 10.0)))
            now = monotonic()
            stale = [
                k for k, b in self._ready_batches.items()
                if now - b.created_at > self.config.policy.reply_window_seconds or b.config_epoch != self._config_epoch
            ]
            for key in stale:
                batch = self._ready_batches.pop(key, None)
                if batch is not None:
                    await self._mark_parts(batch.parts, "skipped_stale")
            if self._artifact_store is not None:
                await asyncio.to_thread(self._artifact_store.maintain)
    # endregion

    # region Native ReplyExtension (单轮统一决策首选通道)
    @ReplyExtension(
        name="voice",
        description="将本次回复以角色语音逐句发送（替代纯文字气泡）；适用于用户请求听语音、轻声安抚、朗读或声音演绎。",
        parameters={
            "type": "object",
            "properties": {
                "scene": {
                    "type": "string",
                    "enum": [s.value for s in SCENE_ORDER],
                    "description": "表达场景：speech 日常、asmr 耳语、audiobook 叙述、stage 舞台、singing 哼唱。",
                },
                "profile": {
                    "type": "string",
                    "description": "可选参考情绪名称（如 neutral/happy/sad/comfort/playful/firm）；留空自动按句匹配。",
                },
                "pace": {
                    "type": "number",
                    "minimum": 0.9,
                    "maximum": 1.1,
                    "description": "轻微语速倍率（0.9~1.1，默认 1.0）。",
                },
                "instruct": {
                    "type": "string",
                    "description": "可选自然语言语气指令（供 CosyVoice3 / IndexTTS2 后端使用）。",
                },
                "emotion_vector": {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "minItems": 8,
                    "maxItems": 8,
                    "description": "可选 8 维显式情感向量（喜/怒/哀/惧/厌/忧郁/惊/平静，供 IndexTTS2 解耦控制）。",
                },
            },
            "additionalProperties": False,
        },
        platforms="qq",
        timeout_ms=90000,
    )
    async def handle_voice_extension(
        self,
        *,
        phase: str,
        reply_id: str = "",
        session_id: str = "",
        reply_message_id: str = "",
        parameters: Optional[Dict[str, Any]] = None,
        text: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not self.config.plugin.enabled or self._closing or self._bundle is None:
            return {}
        params = parameters or {}
        if phase == "prepare":
            if reply_id:
                self._extension_active_replies.add(reply_id)
            return {"extra_prompt": _VOICE_CAPABILITY_PROMPT}

        if phase != "before_send":
            return {}
        try:
            body = text.strip()
            if not body or not messages:
                return {}
            correlator = self._correlator
            gen_snapshot = correlator.current_generation(session_id) if correlator else 0
            scene = str(params.get("scene") or self.config.scene.default_scene).strip().lower()
            explicit_profile = str(params.get("profile") or "").strip()
            pace = float(params.get("pace", 1.0))
            instruct = str(params.get("instruct") or "").strip()
            raw_vec = params.get("emotion_vector")
            emo_vec = tuple(float(x) for x in raw_vec) if isinstance(raw_vec, list) and len(raw_vec) == 8 else None

            if explicit_profile and explicit_profile in self._bundle.profiles:
                segments = tuple(
                    EmotionSegment(s, explicit_profile, pace=pace, emotion_vector=emo_vec, instruct_text=instruct)
                    for s in emotion_sentences(body)
                )
            elif self._policy is not None:
                turn_ctx = (
                    correlator.prepare_reply(session_id, reply_message_id, body)
                    if correlator else None
                )
                decision = await self._policy.decide(
                    VoiceContext(
                        turn_id=reply_id or uuid4().hex,
                        stream_id=session_id,
                        message_id=reply_message_id,
                        user_text=turn_ctx.user_text if turn_ctx else "",
                        reply_text=body,
                    ),
                    force_speak_override=True,
                )
                scene = str(params.get("scene") or decision.scene)
                base_segs = decision.segments or tuple(
                    EmotionSegment(s, decision.profile, pace=pace) for s in emotion_sentences(body)
                )
                segments = tuple(
                    replace(seg, emotion_vector=emo_vec, instruct_text=instruct) for seg in base_segs
                )
            else:
                default_prof = self._bundle.default_profile
                segments = tuple(
                    EmotionSegment(s, default_prof, pace=pace, emotion_vector=emo_vec, instruct_text=instruct)
                    for s in emotion_sentences(body)
                )

            parts = await self._synthesize_segments(
                stream_id=session_id,
                turn_id=reply_id or uuid4().hex,
                expected_generation=gen_snapshot,
                scene=scene,
                segments=segments,
                source="reply_extension",
            )
            if not parts:
                return {}
            for p in parts:
                await self._mark_outcome(p.artifact, "sent")
            return {
                "messages": [
                    {
                        "segments": [
                            {
                                "type": "voice",
                                "data": part.text,
                                "hash": part.artifact.hash,
                                "binary_data_base64": part.audio_b64,
                            }
                            for part in parts
                        ],
                        "quote_previous": False,
                    }
                ]
            }
        finally:
            if reply_id:
                self._extension_active_replies.discard(reply_id)
    # endregion

    # region Hooks (入站代次追踪与自动策略回退)
    @HookHandler(
        "chat.receive.after_process",
        name="gpt_sovits_voice_capture_inbound",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_inbound_context(self, message: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        del kwargs
        if self._closing or not self.config.plugin.enabled or not isinstance(message, dict):
            return None
        if self._correlator is not None:
            self._correlator.capture_inbound(message)
        return None

    @HookHandler(
        "chat.command.before_execute",
        name="gpt_sovits_voice_discard_command_context",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_command_before_execute(self, message: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        del kwargs
        if not self._closing and isinstance(message, dict) and self._correlator is not None:
            self._correlator.discard_inbound(message)
        return None

    def _can_advertise_for_session(self, session_id: str) -> bool:
        if (
            self._closing
            or not self.config.plugin.enabled
            or self.config.policy.mode == "never"
            or self._policy is None
        ):
            return False
        known_platform = self._correlator.session_platform(session_id) if self._correlator else ""
        if known_platform:
            return self._platform_enabled(known_platform)
        return False

    @HookHandler(
        "maisaka.planner.before_request",
        name="gpt_sovits_voice_planner_capability",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_before_planner_request(
        self, items: Optional[List[Dict[str, Any]]] = None, session_id: str = "", **kwargs: Any
    ) -> Optional[Dict[str, Any]]:
        if not session_id or not isinstance(items, list) or not self._can_advertise_for_session(session_id):
            return None
        cap_item = {
            "item_type": "SystemMessageItem",
            "meta": {"item_id": uuid4().hex, "logical_turn_id": None, "timestamp": datetime.now().isoformat()},
            "parts": [{"type": "text", "text": _VOICE_CAPABILITY_PROMPT}],
        }
        modified = dict(kwargs)
        modified.update(session_id=session_id, items=[cap_item, *items])
        return {"action": "continue", "modified_kwargs": modified}

    @HookHandler(
        "maisaka.replyer.before_request",
        name="gpt_sovits_voice_replyer_capability",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_before_replyer_request(
        self, extra_prompt: str = "", session_id: str = "", **kwargs: Any
    ) -> Optional[Dict[str, Any]]:
        if not session_id or not self._can_advertise_for_session(session_id):
            return None
        modified = dict(kwargs)
        modified.update(
            session_id=session_id,
            extra_prompt="\n\n".join(p for p in (extra_prompt, _VOICE_CAPABILITY_PROMPT) if p),
        )
        return {"action": "continue", "modified_kwargs": modified}

    @HookHandler(
        "maisaka.reply.before_post_process",
        name="gpt_sovits_voice_prepare_replacement",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        timeout_ms=310000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_before_reply_post_process(
        self,
        response: str = "",
        session_id: str = "",
        reply_message_id: str = "",
        reply_tool_args: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        if (
            self._closing
            or not self.config.plugin.enabled
            or self.config.policy.mode == "never"
            or self._correlator is None
            or self._policy is None
        ):
            return None
        tool_args = reply_tool_args if isinstance(reply_tool_args, dict) else {}
        plugin_opts = tool_args.get("plugin_options")
        if isinstance(plugin_opts, dict) and any("voice" in k for k in plugin_opts):
            return None
        if any(bool(tool_args.get(k)) for k in ("attach_pic", "attach_at")):
            return None
        if not self._can_advertise_for_session(session_id) and self._correlator.session_platform(session_id):
            return None

        text = response.strip()
        if not (self.config.delivery.min_text_length <= len(text) <= self.config.delivery.max_text_length):
            return None

        turn_ctx = self._correlator.prepare_reply(session_id, reply_message_id, text)
        epoch = self._config_epoch
        try:
            decision = await asyncio.wait_for(
                self._policy.decide(
                    VoiceContext(
                        turn_id=turn_ctx.turn_id,
                        stream_id=turn_ctx.stream_id,
                        message_id=reply_message_id,
                        user_text=turn_ctx.user_text,
                        reply_text=text,
                        chat_type=turn_ctx.chat_type,
                        is_mentioned=turn_ctx.is_mentioned,
                    )
                ),
                timeout=self.config.delivery.replacement_prepare_timeout_seconds,
            )
            if not decision.speak:
                return None
            segments = decision.segments or tuple(
                EmotionSegment(s, decision.profile) for s in emotion_sentences(text)
            )
            parts = await asyncio.wait_for(
                self._synthesize_segments(
                    stream_id=turn_ctx.stream_id,
                    turn_id=turn_ctx.turn_id,
                    expected_generation=turn_ctx.turn_generation,
                    scene=decision.scene,
                    segments=segments,
                    source="replyer_replacement",
                ),
                timeout=self.config.delivery.replacement_prepare_timeout_seconds,
            )
        except TimeoutError as exc:
            self._record_error(f"语音替换准备超时 stream={session_id}", exc)
            return None
        except asyncio.CancelledError:
            raise
        except (GPTSoVITSError, ValueError, RuntimeError) as exc:
            self._record_error(f"语音替换准备失败 stream={session_id}", exc)
            return None

        if not parts:
            return None
        if self._correlator.current_generation(session_id) != turn_ctx.turn_generation or epoch != self._config_epoch:
            await self._mark_parts(parts, "skipped_stale")
            return None

        batch_id = uuid4().hex
        self._ready_batches[batch_id] = ReadyVoiceBatch(
            id=batch_id,
            stream_id=turn_ctx.stream_id,
            reply_message_id=reply_message_id.strip(),
            turn_generation=turn_ctx.turn_generation,
            config_epoch=epoch,
            reply_text=text,
            parts=parts,
            created_at=monotonic(),
        )
        while len(self._ready_batches) > self.config.policy.context_capacity:
            _, evicted = self._ready_batches.popitem(last=False)
            await self._mark_parts(evicted.parts, "skipped_stale")

        modified = dict(kwargs)
        modified.update(
            response=text,
            session_id=session_id,
            reply_message_id=reply_message_id,
            reply_tool_args=dict(tool_args),
            skip_post_process=True,
            enable_splitter=False,
            enable_chinese_typo=False,
        )
        return {"action": "continue", "modified_kwargs": modified}

    @HookHandler(
        "send_service.after_build_message",
        name="gpt_sovits_voice_replace_batch",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        timeout_ms=10000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_after_build_message(
        self, message: Optional[Dict[str, Any]] = None, stream_id: str = "", **kwargs: Any
    ) -> Optional[Dict[str, Any]]:
        if self._closing or not self.config.plugin.enabled or not isinstance(message, dict):
            return None
        if str(message.get("processed_plain_text") or "") == _CONTROL_TEXT_MARKER:
            return None
        if not self._platform_enabled(str(message.get("platform") or "")):
            return None
        raw_message = message.get("raw_message")
        if not isinstance(raw_message, list) or not raw_message:
            return None
        allowed_types = {"text", "reply", "emoji"}
        if any(not isinstance(c, dict) or str(c.get("type") or "").lower() not in allowed_types for c in raw_message):
            return None
        outbound_text = extract_text_segments(message)
        if not outbound_text:
            return None

        norm_stream = str(stream_id or message.get("session_id") or "").strip()
        reply_to = str(message.get("reply_to") or "").strip()
        current_gen = self._correlator.current_generation(norm_stream) if self._correlator else 0

        matched_key: Optional[str] = None
        for key, batch in list(self._ready_batches.items()):
            if batch.stream_id != norm_stream:
                continue
            if batch.config_epoch != self._config_epoch or batch.turn_generation != current_gen:
                self._ready_batches.pop(key, None)
                await self._mark_parts(batch.parts, "skipped_stale")
                continue
            if (not batch.reply_message_id or not reply_to or batch.reply_message_id == reply_to) and (
                outbound_text == batch.reply_text or outbound_text.startswith(batch.reply_text)
            ):
                matched_key = key
                break

        if matched_key is None:
            return None
        batch = self._ready_batches.pop(matched_key)

        voice_components = [
            {
                "type": "voice",
                "data": p.text,
                "hash": p.artifact.hash,
                "binary_data_base64": p.audio_b64,
            }
            for p in batch.parts
        ]
        updated_message = dict(message)
        updated_message["raw_message"] = voice_components
        updated_message["processed_plain_text"] = batch.reply_text
        msg_info = dict(updated_message.get("message_info") or {})
        add_cfg = dict(msg_info.get("additional_config") or {})
        add_cfg[_ARTIFACT_IDS_KEY] = [p.artifact.id for p in batch.parts]
        msg_info["additional_config"] = add_cfg
        updated_message["message_info"] = msg_info

        modified = dict(kwargs)
        modified.update(
            message=updated_message,
            stream_id=norm_stream,
            processed_plain_text=batch.reply_text,
            set_reply=False,
        )
        return {"action": "continue", "modified_kwargs": modified}

    @HookHandler(
        "send_service.after_send",
        name="gpt_sovits_voice_after_send",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        timeout_ms=10000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_after_send(
        self, message: Optional[Dict[str, Any]] = None, sent: bool = False, **kwargs: Any
    ) -> None:
        del kwargs
        if not isinstance(message, dict):
            return None
        add_cfg = (message.get("message_info") or {}).get("additional_config") or {}
        ids = add_cfg.get(_ARTIFACT_IDS_KEY)
        if not isinstance(ids, list):
            return None
        status = "sent" if sent else ("interrupted" if len(ids) > 1 else "failed")
        err = "" if sent else "Platform IO 投递未成功"
        for aid in ids:
            if isinstance(aid, str) and aid.strip():
                await self._mark_outcome(aid, status, err)
        return None
    # endregion

    # region Synthesis Pipeline
    async def _synthesize_segments(
        self,
        *,
        stream_id: str,
        turn_id: str,
        expected_generation: int,
        scene: str,
        segments: Tuple[EmotionSegment, ...],
        source: str,
        check_generation: bool = True,
    ) -> Tuple[VoicePart, ...]:
        translated = await self._translate_segments(segments)
        parts: List[VoicePart] = []
        total_raw = 0
        total_b64 = 0
        try:
            for seg in translated:
                if check_generation and self._correlator is not None:
                    if self._correlator.current_generation(stream_id) != expected_generation:
                        await self._mark_parts(parts, "skipped_stale")
                        return ()
                artifact, audio_bytes, audio_b64 = await self._synthesize_one(
                    stream_id=stream_id,
                    turn_id=turn_id,
                    scene=scene,
                    segment=seg,
                    source=source,
                )
                total_raw += len(audio_bytes)
                total_b64 += len(audio_b64)
                if total_raw > self.config.delivery.max_audio_bytes or total_b64 > _MAX_RPC_BASE64_BYTES:
                    await self._mark_outcome(artifact, "failed", "批次音频总大小超过 RPC 帧预算")
                    raise GPTSoVITSError("按句语音总音频体积超过 RPC 安全上限")
                parts.append(VoicePart(seg.text, artifact, audio_b64))
            return tuple(parts)
        except BaseException:
            await self._mark_parts(parts, "cancelled")
            raise

    async def _synthesize_one(
        self,
        *,
        stream_id: str,
        turn_id: str,
        scene: str,
        segment: EmotionSegment,
        source: str,
    ) -> Tuple[VoiceArtifact, bytes, str]:
        async with self._service_guard:
            bundle = self._bundle
            service = self._service
            if bundle is None or service is None:
                raise GPTSoVITSError("语音服务尚未就绪")
            resolved_profile = bundle.resolve_profile(
                scene=scene,
                selected_profile=segment.profile,
                configured_profile=self.config.scene.reference_profiles.get(scene, ""),
            )
            audio_bytes = await service.synthesize(
                segment.text,
                self.config.delivery.max_audio_bytes,
                resolved_profile,
                scene,
                pace=segment.pace,
                emotion_vector=segment.emotion_vector,
                instruct_text=segment.instruct_text,
            )
            audit = service.last_rendering_plan.audit() if service.last_rendering_plan else None

        store = self._artifact_store
        if store is None:
            raise GPTSoVITSError("产物仓未初始化")
        transport = "base64" if source != "voice_test" else self.config.delivery.transport
        trace = ArtifactTrace(
            stream_id=stream_id,
            message_id=turn_id,
            turn_id=turn_id,
            source=source,
            config_epoch=self._config_epoch,
            text_chars=len(segment.text),
            selected_profile=segment.profile,
            resolved_profile=resolved_profile,
            scene=scene,
            transport=transport,
            sox_enabled=self.config.postprocess.sox.enabled,
            rendering=audit,
        )
        artifact = await asyncio.to_thread(store.stage, audio_bytes, trace)
        audio_b64 = (await asyncio.to_thread(base64.b64encode, audio_bytes)).decode("ascii")
        return artifact, audio_bytes, audio_b64

    async def _translate_segments(self, segments: Tuple[EmotionSegment, ...]) -> Tuple[EmotionSegment, ...]:
        bundle = self._bundle
        if bundle is None:
            raise GPTSoVITSError("语音包未加载")
        language = bundle.require_profile(bundle.default_profile).language
        prompt = voice_language_prompt(language)
        if not prompt:
            return segments
        timeout = self.config.policy.decision_timeout_seconds
        result = await asyncio.wait_for(
            self.ctx.llm.generate(
                prompt=(
                    "你是语音译者。只输出 JSON 字符串数组，逐项翻译输入，数量与顺序严格不变。\n"
                    + prompt
                    + "\n"
                    + json.dumps([s.text for s in segments], ensure_ascii=False)
                ),
                model=self.config.policy.decision_model,
                temperature=0.0,
                max_tokens=min(4000, 300 + sum(len(s.text) for s in segments) * 6),
                timeout_ms=int(timeout * 1000),
            ),
            timeout=timeout + 1.0,
        )
        if not isinstance(result, dict) or result.get("success") is not True:
            raise GPTSoVITSError("语音目标语言翻译失败")
        translated = extract_json_array(str(result.get("response") or ""))
        if len(translated) != len(segments):
            raise GPTSoVITSError("语音译文句数与原文不一致")
        updated: List[EmotionSegment] = []
        for seg, item in zip(segments, translated, strict=True):
            if not isinstance(item, str) or not item.strip():
                raise GPTSoVITSError("语音译文包含空句")
            validate_voice_language(item.strip(), language)
            updated.append(replace(seg, text=item.strip()))
        return tuple(updated)
    # endregion

    # region Operator Commands
    @Command(
        "voice_status",
        description="查看语音服务与模型状态",
        pattern=r"^/voice_status$",
        permission="operator",
        intercept_message_level=1,
    )
    async def handle_voice_status(self, stream_id: str = "", **kwargs: Any) -> Tuple[bool, Optional[str], bool]:
        del kwargs
        service = self._service
        ready = await service.probe_ready() if service is not None else False
        bundle = self._bundle
        snap = await asyncio.to_thread(self._artifact_store.snapshot) if self._artifact_store else None
        lines = [
            "多模态语音插件状态",
            f"- API：{'已就绪' if ready else '未就绪'}（{service.base_url if service else '未创建'}）",
            f"- 引擎：{bundle.engine_name if bundle else '未加载'} / {bundle.model.version if bundle else '未知'}",
            f"- 语音包：{bundle.bundle_id if bundle else '未加载'}（当前选型：{self.config.bundle.selected_model}）",
            f"- Rendering：{bundle.rendering.scene_catalog if bundle and bundle.rendering else SCENE_CATALOG_ID}",
            f"- 策略：{self.config.policy.mode} / 情绪 {self.config.emotion.mode} / 场景 {self.config.scene.mode}",
            f"- SoX：{'启用（含 85Hz 高通 + 150ms Silk 防截尾）' if self.config.postprocess.sox.enabled else '关闭'}",
            f"- 待发批次：{len(self._ready_batches)}",
        ]
        if snap is not None:
            lines.append(f"- 暂存产物：{snap.count}/{snap.max_artifacts}（{snap.total_bytes / 1048576:.2f} MiB）")
        if self._last_error:
            lines.append(f"- 最近错误：{self._last_error[:300]}")
        return await self._send_control_text("\n".join(lines), stream_id), None, True

    @Command(
        "voice_test",
        description="合成一条测试语音",
        pattern=r"^/voice_test(?:\s+(?P<voice_text>[\s\S]+))?$",
        permission="operator",
        intercept_message_level=1,
    )
    async def handle_voice_test(
        self, stream_id: str = "", matched_groups: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> Tuple[bool, Optional[str], bool]:
        del kwargs
        text = str((matched_groups or {}).get("voice_text") or "").strip()
        if not text:
            return await self._send_control_text("用法：/voice_test <要合成的文本>", stream_id), None, True
        max_len = self.config.delivery.max_text_length
        if len(text) > max_len:
            return await self._send_control_text(f"测试文本超过上限 {max_len} 字。", stream_id), None, True
        self._track_task(asyncio.create_task(self._run_voice_test(stream_id, text), name="voice-manual-test"))
        return await self._send_control_text("已提交测试合成任务，完成后自动发送。", stream_id), None, True

    async def _run_voice_test(self, stream_id: str, text: str) -> None:
        seg = EmotionSegment(text=text, profile=self.config.emotion.default_profile)
        parts = await self._synthesize_segments(
            stream_id=stream_id,
            turn_id=f"test-{uuid4().hex}",
            expected_generation=0,
            scene=self.config.scene.default_scene,
            segments=(seg,),
            source="voice_test",
            check_generation=False,
        )
        if not parts:
            return
        part = parts[0]
        if self.config.delivery.transport == "voiceurl":
            sent = bool(
                await self.ctx.send.custom(
                    "voiceurl", part.artifact.file_uri, stream_id,
                    processed_plain_text="[语音]", set_reply=False, storage_message=False,
                )
            )
        else:
            sent = bool(
                await self.ctx.call_capability(
                    "send.custom", message_type="voice", content=part.audio_b64,
                    stream_id=stream_id, processed_plain_text="[语音]", storage_message=False,
                )
            )
        await self._mark_outcome(part.artifact, "sent" if sent else "failed", "" if sent else "测试语音发送失败")

    @Command(
        "voice_reload",
        description="重载语音服务与权重",
        pattern=r"^/voice_reload$",
        permission="operator",
        intercept_message_level=1,
    )
    async def handle_voice_reload(self, stream_id: str = "", **kwargs: Any) -> Tuple[bool, Optional[str], bool]:
        del kwargs
        if self._closing or not self.config.plugin.enabled:
            return False, None, True
        self._track_task(asyncio.create_task(self._rebuild_runtime(prewarm=True), name="voice-manual-reload"))
        sent = await self._send_control_text("已触发后台重载，稍后可通过 /voice_status 查看状态。", stream_id)
        return sent, None, True
    # endregion

    # region Helpers
    async def _mark_parts(self, parts: List[VoicePart] | Tuple[VoicePart, ...], status: str) -> None:
        for p in parts:
            await self._mark_outcome(p.artifact, status)

    async def _mark_outcome(self, artifact: VoiceArtifact | str, status: str, error: str = "") -> None:
        if self._artifact_store is None:
            return
        try:
            await asyncio.to_thread(self._artifact_store.record_outcome, artifact, status, error)
        except Exception as exc:
            self.ctx.logger.warning("记录语音产物状态失败: %s", exc)

    async def _send_control_text(self, text: str, stream_id: str) -> bool:
        norm = stream_id.strip()
        if not norm:
            return False
        return bool(
            await self.ctx.call_capability(
                "send.custom", message_type="text", content=text,
                stream_id=norm, processed_plain_text=_CONTROL_TEXT_MARKER, storage_message=False,
            )
        )

    def _platform_enabled(self, platform: str) -> bool:
        allowed = {item.strip().lower() for item in self.config.delivery.platforms if item.strip()}
        return platform.strip().lower() in allowed

    def _track_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                self._record_error(f"语音后台任务异常 ({t.get_name()})", t.exception())  # type: ignore[arg-type]

        task.add_done_callback(_done)

    def _record_error(self, context: str, exc: BaseException) -> None:
        self._last_error = f"{context}: {exc}"
        self.ctx.logger.error("%s: %s", context, exc, exc_info=(type(exc), exc, exc.__traceback__))
    # endregion


def create_plugin() -> GPTSoVITSVoicePlugin:
    return GPTSoVITSVoicePlugin()
