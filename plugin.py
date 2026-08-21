"""MaiBot GPT-SoVITS QQ 语音插件入口。"""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set, Tuple
from uuid import uuid4

import asyncio
import base64

from maibot_sdk import Command, HookHandler, MaiBotPlugin
from maibot_sdk.types import ErrorPolicy, HookMode, HookOrder

from .config_models import GPTSoVITSVoicePluginConfig
from .voice_artifacts import ArtifactTrace, VoiceArtifact, VoiceArtifactStore
from .voice_bundle import VoiceBundle, load_voice_bundle
from .voice_policy import TurnCorrelator, VoiceContext, VoiceDecision, VoicePolicy
from .voice_scenes import SCENE_CATALOG_ID
from .voice_service import GPTSoVITSError, GPTSoVITSService, extract_text_segments, message_has_voice_component

_CONTROL_TEXT_MARKER = "[dogtwomey.gpt-sovits-voice-plugin:control]"


@dataclass(frozen=True)
class VoiceJob:
    """一条待合成并投递的语音任务。"""

    stream_id: str
    text: str
    message_id: str
    source: str
    config_epoch: int = 0
    turn_id: str = ""
    user_text: str = ""
    decision_text: str = ""
    chat_type: str = "unknown"
    is_mentioned: bool = False
    force_speak: bool = False
    forced_profile: str = ""
    forced_scene: str = ""


class GPTSoVITSVoicePlugin(MaiBotPlugin):
    """把 QQ 实际成功发送的文本异步补发为 GPT-SoVITS 语音。"""

    config_model = GPTSoVITSVoicePluginConfig

    def __init__(self) -> None:
        super().__init__()
        self._queue: Optional[asyncio.Queue[VoiceJob]] = None
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._service: Optional[GPTSoVITSService] = None
        self._service_guard: Optional[asyncio.Lock] = None
        self._bundle: Optional[VoiceBundle] = None
        self._policy: Optional[VoicePolicy] = None
        self._turn_correlator: Optional[TurnCorrelator] = None
        self._artifact_store: Optional[VoiceArtifactStore] = None
        self._artifact_config_guard = asyncio.Lock()
        self._background_tasks: Set[asyncio.Task[Any]] = set()
        self._prewarm_task: Optional[asyncio.Task[None]] = None
        self._config_reload_task: Optional[asyncio.Task[None]] = None
        self._dedupe: OrderedDict[str, None] = OrderedDict()
        self._turn_decisions: OrderedDict[Tuple[int, str], VoiceDecision] = OrderedDict()
        self._config_epoch = 0
        self._active_config_epoch = 0
        self._artifact_applied_epoch = 0
        self._config_reload_pending = False
        self._closing = False
        self._last_error = ""

    async def on_load(self) -> None:
        """创建后台队列；模型预热不占用插件加载 RPC。"""

        self._closing = False
        self._active_config_epoch = self._config_epoch
        self._config_reload_pending = False
        self._queue = asyncio.Queue()
        self._service_guard = asyncio.Lock()
        self._artifact_store = self._build_artifact_store()
        await self._run_artifact_io(
            self._artifact_store.maintain,
            task_name="gpt-sovits-voice-artifact-initial-maintenance",
        )
        self._artifact_applied_epoch = self._config_epoch
        if self.config.plugin.enabled:
            self._bundle = self._load_bundle()
            self._warn_legacy_bundle(self._bundle)
            self._policy = self._build_policy(self._bundle)
            self._turn_correlator = self._build_turn_correlator()
            self._service = self._build_service(self._bundle)
        else:
            self._bundle = None
            self._policy = None
            self._turn_correlator = None
            self._service = None
        self._schedule_artifact_maintenance()
        self._worker_task = asyncio.create_task(self._voice_worker(), name="gpt-sovits-voice-worker")
        if self.config.plugin.enabled and self.config.provider.prewarm_on_load:
            self._schedule_initial_prewarm()
        self.ctx.logger.info(
            "GPT-SoVITS QQ 语音插件已加载: transport=%s queue_capacity=%s policy=%s scene=%s sox=%s "
            "artifact_dir=%s retention_seconds=%s",
            self.config.delivery.transport,
            self.config.delivery.queue_capacity,
            self.config.policy.mode,
            self.config.scene.mode,
            self.config.postprocess.sox.enabled,
            self._artifact_store.root_dir,
            self.config.artifacts.retention_seconds,
        )

    async def on_unload(self) -> None:
        """停止后台任务并且只关闭插件自己创建的 API 进程。"""

        self._closing = True
        self._config_reload_pending = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            await asyncio.gather(self._worker_task, return_exceptions=True)
            self._worker_task = None

        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()
        self._prewarm_task = None
        self._config_reload_task = None

        guard = self._service_guard
        if guard is not None:
            async with guard:
                service = self._service
                self._service = None
                if service is not None:
                    await service.close()
        self._queue = None
        self._service_guard = None
        self._bundle = None
        self._policy = None
        self._turn_correlator = None
        self._artifact_store = None
        self._turn_decisions.clear()
        self.ctx.logger.info("GPT-SoVITS QQ 语音插件已卸载")

    async def on_config_update(self, scope: str, config_data: Dict[str, Any], version: str) -> None:
        """插件自身配置更新后在后台重建模型服务。"""

        del config_data, version
        if scope != "self" or self._closing:
            return
        self._config_epoch += 1
        target_epoch = self._config_epoch
        self._config_reload_pending = True
        artifact_settings = self._artifact_settings()
        discarded_jobs = self._discard_queued_jobs()
        if discarded_jobs:
            self.ctx.logger.info("配置更新已丢弃 %s 条旧代次 TTS 任务", discarded_jobs)
        await self._reconfigure_artifact_store(target_epoch, artifact_settings)
        await self._cancel_initial_prewarm()
        if self._closing or target_epoch != self._config_epoch:
            return
        self.ctx.logger.info("检测到语音插件配置更新，正在后台重建 GPT-SoVITS 服务")
        self._schedule_config_reload(target_epoch, f"gpt-sovits-voice-config-reload-{target_epoch}")

    @HookHandler(
        "chat.receive.after_process",
        name="gpt_sovits_voice_capture_inbound",
        description="捕获当前用户自己的文本，供 requested 与 appropriate 模式判断",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_inbound_context(
        self,
        message: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """只更新有界内存快照，不在入站链路执行模型调用。"""

        del kwargs
        if (
            self._closing
            or self._config_reload_pending
            or not self.config.plugin.enabled
            or not isinstance(message, dict)
        ):
            return None
        if not self._platform_enabled(str(message.get("platform") or "")):
            return None
        correlator = self._turn_correlator
        if correlator is not None:
            correlator.capture_inbound(message)
        return None

    @HookHandler(
        "chat.command.before_execute",
        name="gpt_sovits_voice_discard_command_context",
        description="命令匹配成功后移除同一入站消息，避免命令文本参与自然语音判断",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_command_before_execute(
        self,
        message: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """按真实消息 ID 精确移除命令快照，不影响同群其他用户消息。"""

        del kwargs
        if self._closing or not isinstance(message, dict):
            return None
        correlator = self._turn_correlator
        if correlator is not None:
            correlator.discard_inbound(message)
        return None

    @HookHandler(
        "maisaka.reply.before_post_process",
        name="gpt_sovits_voice_mark_replyer_turn",
        description="在 Replyer 最终候选进入文本后处理前建立逻辑回复窗口",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_before_reply_post_process(
        self,
        response: str = "",
        session_id: str = "",
        reply_message_id: str = "",
        **kwargs: Any,
    ) -> None:
        """标记 Replyer 来源；实际朗读内容仍以后续成功发送的文本为准。"""

        del kwargs
        if (
            self._closing
            or self._config_reload_pending
            or not self.config.plugin.enabled
            or self.config.policy.mode == "never"
        ):
            return None
        correlator = self._turn_correlator
        if correlator is not None:
            correlator.mark_reply(session_id, reply_message_id, response)
        return None

    @HookHandler(
        "send_service.after_send",
        name="gpt_sovits_voice_after_send",
        description="成功发送 QQ 文本后快速入队，由后台合成并补发 QQ 语音",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_after_send(
        self,
        message: Optional[Dict[str, Any]] = None,
        sent: bool = False,
        typing: bool = False,
        reply_message_id: str = "",
        **kwargs: Any,
    ) -> None:
        """阻塞回调只做同步过滤和无等待入队，以保证 Replyer 分段顺序且不拖慢发送。"""

        del kwargs
        if self._closing or self._config_reload_pending or not sent or not self.config.plugin.enabled:
            return None
        if self.config.policy.mode == "never" or not isinstance(message, dict):
            return None
        if str(message.get("processed_plain_text") or "") == _CONTROL_TEXT_MARKER:
            return None

        platform = str(message.get("platform") or "").strip().lower()
        if not self._platform_enabled(platform):
            return None

        stream_id = str(message.get("session_id") or "").strip()
        if not stream_id:
            return None
        if message_has_voice_component(message):
            return None

        text = extract_text_segments(message)
        if not text:
            return None
        text_length = len(text)
        if text_length < self.config.delivery.min_text_length:
            return None
        if text_length > self.config.delivery.max_text_length:
            self.ctx.logger.warning(
                "跳过过长的自动 TTS 文本: chars=%s max=%s stream=%s",
                text_length,
                self.config.delivery.max_text_length,
                stream_id,
            )
            return None

        message_id = str(message.get("message_id") or "").strip()
        correlator = self._turn_correlator
        turn_context = (
            correlator.accept_sent(stream_id, reply_message_id, typing, message_id=message_id)
            if correlator is not None
            else None
        )
        if turn_context is None:
            return None

        dedupe_key = f"{platform}\0{stream_id}\0{message_id}" if message_id else ""
        if dedupe_key and dedupe_key in self._dedupe:
            return None

        job = VoiceJob(
            stream_id=stream_id,
            text=text,
            message_id=message_id,
            source="replyer",
            config_epoch=self._active_config_epoch,
            turn_id=turn_context.turn_id,
            user_text=turn_context.user_text,
            decision_text=turn_context.reply_text,
            chat_type=turn_context.chat_type,
            is_mentioned=turn_context.is_mentioned,
        )
        if not self._enqueue_job(job):
            return None
        if dedupe_key:
            self._remember_dedupe_key(dedupe_key)
        return None

    @Command(
        "voice_status",
        description="查看 GPT-SoVITS 模型、API 和语音队列状态",
        pattern=r"^/voice_status$",
        permission="operator",
        intercept_message_level=1,
    )
    async def handle_voice_status(
        self,
        stream_id: str = "",
        **kwargs: Any,
    ) -> Tuple[bool, Optional[str], bool]:
        """发送插件状态，不把命令回执再次转成语音。"""

        del kwargs
        service = self._service
        api_ready = await service.probe_ready() if service is not None else False
        queue_size = self._queue.qsize() if self._queue is not None else 0
        artifact_snapshot = None
        artifact_store = self._artifact_store
        if artifact_store is not None:
            try:
                artifact_snapshot = await asyncio.to_thread(artifact_store.snapshot)
            except Exception as exc:
                self._record_error("读取语音产物状态失败", exc)
        bundle = self._bundle
        model_name = bundle.model.sovits_path.name if bundle is not None else "未加载"
        lines = [
            "GPT-SoVITS QQ 语音状态",
            f"- API：{'已就绪' if api_ready else '未就绪'}（{service.base_url if service else '未创建'}）",
            f"- 进程：{'插件独占' if service and service.owns_process else '未由插件持有'}",
            (
                f"- 语音包：{bundle.bundle_id} / "
                f"schema v{bundle.schema_version} {'strict' if bundle.strict_contract else 'legacy'}"
                if bundle
                else "- 语音包：未加载"
            ),
            f"- 模型：{model_name} / {bundle.model.version if bundle else '未知'}",
            (
                f"- Rendering：{bundle.rendering.scene_catalog} / {', '.join(bundle.supported_scenes)}"
                if bundle and bundle.rendering
                else f"- Rendering：插件内置 {SCENE_CATALOG_ID}（语音包未声明映射）"
            ),
            (
                f"- 策略：{self.config.policy.mode} / 情绪 {self.config.emotion.mode} / "
                f"情景 {self.config.scene.mode}（默认 {self.config.scene.default_scene}）"
            ),
            (
                f"- SoX：{'启用' if self.config.postprocess.sox.enabled else '关闭'}"
                f"（profile={self.config.postprocess.sox.profile_override}）"
            ),
            (
                f"- 配置代次：{self._active_config_epoch}（重建中，目标 {self._config_epoch}）"
                if self._config_reload_pending
                else f"- 配置代次：{self._active_config_epoch}（已生效）"
            ),
            f"- 传输：{self.config.delivery.transport}",
            f"- 队列：{queue_size}/{self.config.delivery.queue_capacity}",
        ]
        if artifact_snapshot is not None:
            lines.extend(
                [
                    (
                        f"- 产物暂存：{artifact_snapshot.count}/{artifact_snapshot.max_artifacts} 个，"
                        f"{artifact_snapshot.total_bytes / 1048576:.2f}/"
                        f"{artifact_snapshot.max_total_bytes / 1048576:.0f} MiB，"
                        f"保护中 {artifact_snapshot.protected_count}，"
                        f"保留 {artifact_snapshot.retention_seconds:.0f} 秒"
                    ),
                    f"- 产物目录：{artifact_snapshot.root_dir}",
                ]
            )
            if artifact_snapshot.artifacts:
                latest_artifact = max(
                    artifact_snapshot.artifacts,
                    key=lambda artifact: (artifact.created_at, artifact.id),
                )
                lines.append(f"- 最近产物：{latest_artifact.id} / {latest_artifact.outcome} / {latest_artifact.path}")
            else:
                lines.append("- 最近产物：暂无")
        if self._last_error:
            lines.append(f"- 最近错误：{self._last_error[:300]}")
        sent = await self._send_control_text("\n".join(lines), stream_id)
        return sent, None, True

    @Command(
        "voice_test",
        description="用当前 GPT-SoVITS 模型合成一条 QQ 测试语音",
        pattern=r"^/voice_test(?:\s+(?P<voice_text>[\s\S]+))?$",
        permission="operator",
        intercept_message_level=1,
    )
    async def handle_voice_test(
        self,
        stream_id: str = "",
        matched_groups: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[bool, Optional[str], bool]:
        """把测试文本加入同一后台队列，避免命令 RPC 等待模型推理。"""

        del kwargs
        if self._config_reload_pending:
            sent = await self._send_control_text("语音配置正在重建，请稍后重试。", stream_id)
            return sent, None, True
        groups = matched_groups if isinstance(matched_groups, dict) else {}
        text = str(groups.get("voice_text") or "").strip()
        if not text:
            sent = await self._send_control_text("用法：/voice_test <要合成的文本>", stream_id)
            return sent, None, True
        if len(text) > self.config.delivery.max_text_length:
            sent = await self._send_control_text(
                f"测试文本过长：{len(text)} 字，当前上限 {self.config.delivery.max_text_length} 字。",
                stream_id,
            )
            return sent, None, True

        job = VoiceJob(
            stream_id=stream_id,
            text=text,
            message_id=f"manual-{uuid4().hex}",
            source="voice_test",
            config_epoch=self._active_config_epoch,
            turn_id=f"manual-{uuid4().hex}",
            force_speak=True,
            forced_profile=self.config.emotion.default_profile,
            forced_scene=self.config.scene.default_scene,
        )
        if not self._enqueue_job(job):
            sent = await self._send_control_text("TTS 队列已满，请稍后重试。", stream_id)
            return sent, None, True
        sent = await self._send_control_text("已加入 TTS 队列，语音将在模型完成推理后发送。", stream_id)
        return sent, None, True

    @Command(
        "voice_reload",
        description="重启插件独占的 GPT-SoVITS API 或重新固定共享服务权重",
        pattern=r"^/voice_reload$",
        permission="operator",
        intercept_message_level=1,
    )
    async def handle_voice_reload(
        self,
        stream_id: str = "",
        **kwargs: Any,
    ) -> Tuple[bool, Optional[str], bool]:
        """后台重载服务并立即返回命令确认。"""

        del kwargs
        if self._closing or not self.config.plugin.enabled:
            return False, None, True
        if self._config_reload_pending:
            self._schedule_config_reload(
                self._config_epoch,
                f"gpt-sovits-voice-config-retry-{self._config_epoch}",
            )
        else:
            reload_task = asyncio.create_task(self._restart_service(), name="gpt-sovits-voice-manual-reload")
            self._track_background_task(reload_task)
        sent = await self._send_control_text("已请求重载 GPT-SoVITS 服务，请稍后用 /voice_status 查看状态。", stream_id)
        return sent, None, True

    def _load_bundle(self) -> VoiceBundle:
        """从训练管线清单加载不可变语音包快照。"""

        return load_voice_bundle(self.config.bundle.manifest_path, Path(__file__).resolve().parent)

    def _build_policy(self, bundle: VoiceBundle) -> VoicePolicy:
        """构造只依赖配置、语音包和 LLM 端口的策略模块。"""

        return VoicePolicy(
            policy=self.config.policy,
            emotion=self.config.emotion,
            bundle=bundle,
            llm_generate=self.ctx.llm.generate,
            scene=self.config.scene,
        )

    def _build_turn_correlator(self) -> TurnCorrelator:
        """构造按聊天流隔离的 Replyer 回合关联器。"""

        return TurnCorrelator(
            context_ttl_seconds=self.config.policy.context_ttl_seconds,
            reply_window_seconds=self.config.policy.reply_window_seconds,
            capacity=self.config.policy.context_capacity,
        )

    def _build_service(self, bundle: VoiceBundle) -> GPTSoVITSService:
        """从当前本机配置和语音包快照构造服务实例。"""

        return GPTSoVITSService(
            provider=self.config.provider,
            bundle=bundle,
            inference=self.config.inference,
            postprocess=self.config.postprocess.sox,
            verify_hashes=self.config.bundle.verify_hashes,
            runtime_dir=self.ctx.paths.runtime_dir,
            data_dir=self.ctx.paths.data_dir,
            logger=self.ctx.logger,
        )

    def _build_artifact_store(self) -> VoiceArtifactStore:
        """构造独立于模型热更新生命周期的短期语音产物仓。"""

        artifact_settings = self._artifact_settings()
        return VoiceArtifactStore(
            root_dir=self.ctx.paths.runtime_dir.resolve() / "voice_artifacts",
            **artifact_settings,
            logger=self.ctx.logger,
        )

    def _artifact_settings(self) -> Dict[str, Any]:
        """冻结当前配置中的产物参数，避免异步等待期间读取到混合代次。"""

        artifact_config = self.config.artifacts
        return {
            "retention_seconds": artifact_config.retention_seconds,
            "max_artifacts": artifact_config.max_artifacts,
            "max_total_bytes": artifact_config.max_total_bytes,
            "event_log_max_bytes": artifact_config.event_log_max_bytes,
            "napcat_protection_seconds": self.config.delivery.file_cleanup_delay_seconds,
        }

    async def _reconfigure_artifact_store(
        self,
        target_epoch: int,
        artifact_settings: Dict[str, Any],
    ) -> None:
        """按配置代次串行发布产物策略；过时更新在开始文件操作前退出。"""

        async with self._artifact_config_guard:
            if self._closing or target_epoch != self._config_epoch:
                return
            store = self._artifact_store
            if store is None:
                return
            await self._run_artifact_io(
                store.reconfigure,
                task_name=f"gpt-sovits-voice-artifact-reconfigure-{target_epoch}",
                **artifact_settings,
            )
            if not self._closing and target_epoch == self._config_epoch:
                self._artifact_applied_epoch = target_epoch

    async def _run_artifact_io(
        self,
        operation: Callable[..., Any],
        *args: Any,
        task_name: str,
        **kwargs: Any,
    ) -> Any:
        """取消时等待文件线程真正结束，避免快速重载的跨 Store 写入竞态。"""

        operation_task = asyncio.create_task(
            asyncio.to_thread(operation, *args, **kwargs),
            name=task_name,
        )
        try:
            return await asyncio.shield(operation_task)
        except asyncio.CancelledError:
            try:
                await operation_task
            except Exception as exc:
                self.ctx.logger.error("取消期间等待语音产物文件操作失败: task=%s error=%s", task_name, exc)
            raise

    def _schedule_artifact_maintenance(self) -> None:
        """启动唯一的周期维护任务，避免为每条 WAV 创建延迟任务。"""

        task = asyncio.create_task(self._artifact_maintenance_loop(), name="gpt-sovits-voice-artifact-maintenance")
        self._track_background_task(task)

    async def _artifact_maintenance_loop(self) -> None:
        """按当前保留时长推导维护间隔；单次失败留待下一轮重试。"""

        while True:
            interval_seconds = max(10.0, min(60.0, self.config.artifacts.retention_seconds / 10.0))
            await asyncio.sleep(interval_seconds)
            try:
                await self._maintain_artifacts_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_error("语音产物周期维护失败", exc)

    async def _maintain_artifacts_once(self) -> None:
        """只用已应用到 Store 的最新代次维护；模型重建失败不暂停清理。"""

        async with self._artifact_config_guard:
            if self._artifact_applied_epoch != self._config_epoch:
                return
            store = self._require_artifact_store()
            await self._run_artifact_io(
                store.maintain,
                task_name="gpt-sovits-voice-artifact-periodic-maintenance",
            )

    async def _prewarm_service(self) -> None:
        """在后台验证模型并等待 API 就绪。"""

        try:
            await self._with_service_ensure_ready()
            self._last_error = ""
        except Exception as exc:
            self._record_error("GPT-SoVITS 后台预热失败", exc)

    def _schedule_initial_prewarm(self) -> None:
        """单独跟踪加载期预热，使配置更新可以立即取消旧模型启动。"""

        task = asyncio.create_task(self._prewarm_service(), name="gpt-sovits-voice-prewarm")
        self._prewarm_task = task
        self._track_background_task(task)

        def _clear_prewarm(done_task: asyncio.Task[Any]) -> None:
            if self._prewarm_task is done_task:
                self._prewarm_task = None

        task.add_done_callback(_clear_prewarm)

    async def _cancel_initial_prewarm(self) -> None:
        """取消并确认加载期预热退出，避免它持锁阻塞新配置代次。"""

        task = self._prewarm_task
        if task is None:
            return
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if self._prewarm_task is task:
            self._prewarm_task = None

    async def _with_service_ensure_ready(self) -> None:
        """在插件服务锁内确保当前服务就绪。"""

        guard = self._require_service_guard()
        async with guard:
            service = self._service
            if service is None:
                raise GPTSoVITSError("GPT-SoVITS 服务尚未创建")
            await service.ensure_ready()

    async def _replace_service(self, target_epoch: int) -> None:
        """构建并验证指定配置代次，成功后才原子发布为活动运行时。"""

        if self._closing or not self._config_reload_pending or target_epoch != self._config_epoch:
            return
        guard = self._require_service_guard()
        new_service: Optional[GPTSoVITSService] = None
        try:
            enabled = self.config.plugin.enabled
            prewarm_new_service = enabled and self.config.provider.prewarm_on_load
            new_bundle = self._load_bundle() if enabled else None
            new_policy = self._build_policy(new_bundle) if new_bundle is not None else None
            new_correlator = self._build_turn_correlator() if new_bundle is not None else None
            new_service = self._build_service(new_bundle) if new_bundle is not None else None

            async with guard:
                try:
                    if self._closing or not self._config_reload_pending or target_epoch != self._config_epoch:
                        if new_service is not None:
                            await new_service.close()
                            new_service = None
                        return

                    old_service = self._service
                    if old_service is not None:
                        await old_service.close()
                        if self._service is old_service:
                            self._service = None
                    if self._closing or not self._config_reload_pending or target_epoch != self._config_epoch:
                        if new_service is not None:
                            await new_service.close()
                            new_service = None
                        return

                    if new_service is not None and prewarm_new_service:
                        await new_service.ensure_ready()
                    if self._closing or not self._config_reload_pending or target_epoch != self._config_epoch:
                        if new_service is not None:
                            await new_service.close()
                            new_service = None
                        return

                    if new_bundle is not None:
                        self._warn_legacy_bundle(new_bundle)
                    self._bundle = new_bundle
                    self._policy = new_policy
                    self._turn_correlator = new_correlator
                    self._service = new_service
                    new_service = None
                    self._turn_decisions.clear()
                    self._active_config_epoch = target_epoch
                    self._config_reload_pending = False
                except asyncio.CancelledError:
                    if new_service is not None:
                        await new_service.close()
                        new_service = None
                    raise
            self._last_error = ""
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._record_error("配置更新后的 GPT-SoVITS 服务重建失败", exc)
        finally:
            if new_service is not None:
                await new_service.close()

    async def _restart_service(self) -> None:
        """串行执行手动服务重载。"""

        if self._closing or self._config_reload_pending or not self.config.plugin.enabled:
            return
        await self._cancel_initial_prewarm()
        if self._closing or self._config_reload_pending or not self.config.plugin.enabled:
            return
        guard = self._require_service_guard()
        try:
            async with guard:
                if self._closing or self._config_reload_pending or not self.config.plugin.enabled:
                    return
                service = self._service
                if service is None:
                    bundle = self._bundle
                    if bundle is None:
                        bundle = self._load_bundle()
                        self._bundle = bundle
                        self._warn_legacy_bundle(bundle)
                        self._policy = self._build_policy(bundle)
                        self._turn_correlator = self._build_turn_correlator()
                    self._service = self._build_service(bundle)
                    service = self._service
                await service.restart()
            self._last_error = ""
        except Exception as exc:
            self._record_error("GPT-SoVITS 服务重载失败", exc)

    def _warn_legacy_bundle(self, bundle: VoiceBundle) -> None:
        """明确暴露兼容包缺少训练管线严格审计字段的事实。"""

        if bundle.strict_contract:
            return
        self.ctx.logger.warning(
            "正在加载 legacy voice-bundle schema v%s；资产哈希仍会校验，"
            "但不具备 strict v2 的 rights、provenance 与文件白名单契约: %s",
            bundle.schema_version,
            bundle.manifest_path,
        )

    def _enqueue_job(self, job: VoiceJob) -> bool:
        """无等待地入队；满载时保留原文本并明确记录丢弃。"""

        queue = self._queue
        if queue is None or self._closing or not self._job_is_current(job):
            return False
        if queue.qsize() >= self.config.delivery.queue_capacity:
            self.ctx.logger.warning(
                "TTS 队列已满，跳过语音任务: stream=%s message_id=%s chars=%s",
                job.stream_id,
                job.message_id,
                len(job.text),
            )
            return False
        queue.put_nowait(job)
        return True

    def _discard_queued_jobs(self) -> int:
        """配置代次变化时同步清空尚未开始的旧任务。"""

        queue = self._queue
        if queue is None:
            return 0
        discarded_jobs = 0
        while True:
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                return discarded_jobs
            queue.task_done()
            discarded_jobs += 1

    def _job_is_current(self, job: VoiceJob) -> bool:
        """只允许当前配置代次的已启用任务继续决策、推理或投递。"""

        if (
            self._closing
            or self._config_reload_pending
            or not self.config.plugin.enabled
            or job.config_epoch != self._active_config_epoch
        ):
            return False
        return job.force_speak or self.config.policy.mode != "never"

    async def _voice_worker(self) -> None:
        """单 worker 保证同一模型和所有会话的推理、发送顺序稳定。"""

        queue = self._queue
        if queue is None:
            raise RuntimeError("TTS 队列尚未初始化")
        while True:
            job = await queue.get()
            try:
                if not self._job_is_current(job):
                    continue
                decision = await self._decision_for_job(job)
                if decision.speak and self._job_is_current(job):
                    await self._synthesize_and_send(job, decision)
                else:
                    self.ctx.logger.debug(
                        "语音策略跳过回复: stream=%s turn=%s reason=%s",
                        job.stream_id,
                        job.turn_id,
                        decision.reason,
                    )
                self._last_error = ""
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_error(
                    f"TTS 任务失败 stream={job.stream_id} message_id={job.message_id}",
                    exc,
                )
            finally:
                queue.task_done()

    async def _decision_for_job(self, job: VoiceJob) -> VoiceDecision:
        """每个 Replyer 逻辑回合只决策一次，所有后处理分段复用结果。"""

        if job.force_speak:
            profile = job.forced_profile.strip()
            bundle = self._bundle
            if bundle is None:
                raise GPTSoVITSError("语音包尚未加载")
            bundle.require_profile(profile)
            scene = job.forced_scene.strip() or self.config.scene.default_scene
            return VoiceDecision(True, profile, "管理员测试", 1.0, 1.0, scene, 1.0)

        cache_key = (job.config_epoch, job.turn_id)
        cached = self._turn_decisions.get(cache_key)
        if cached is not None:
            self._turn_decisions.move_to_end(cache_key)
            return cached
        policy = self._policy
        if policy is None:
            raise GPTSoVITSError("语音策略尚未创建")
        decision = await policy.decide(
            VoiceContext(
                turn_id=job.turn_id,
                stream_id=job.stream_id,
                message_id=job.message_id,
                user_text=job.user_text,
                reply_text=job.decision_text or job.text,
                chat_type=job.chat_type,
                is_mentioned=job.is_mentioned,
            )
        )
        if decision.warning:
            self.ctx.logger.warning(
                "语音策略提示: stream=%s turn=%s warning=%s",
                job.stream_id,
                job.turn_id,
                decision.warning,
            )
        if not self._job_is_current(job):
            return decision
        self._turn_decisions[cache_key] = decision
        self._turn_decisions.move_to_end(cache_key)
        while len(self._turn_decisions) > self.config.delivery.dedupe_capacity:
            self._turn_decisions.popitem(last=False)
        return decision

    async def _synthesize_and_send(self, job: VoiceJob, decision: VoiceDecision) -> None:
        """完成一次推理，先暂存最终 WAV，再按配置投递并记录结果。"""

        if not self._job_is_current(job):
            return
        transport = self.config.delivery.transport
        sox_enabled = self.config.postprocess.sox.enabled
        guard = self._require_service_guard()
        async with guard:
            if not self._job_is_current(job):
                return
            service = self._service
            if service is None:
                bundle = self._bundle
                if bundle is None:
                    raise GPTSoVITSError("语音包尚未加载")
                self._service = self._build_service(bundle)
                service = self._service
            bundle = self._bundle
            if bundle is None:
                raise GPTSoVITSError("语音包尚未加载")
            profile_name = bundle.resolve_profile(
                scene=decision.scene,
                selected_profile=decision.profile,
                configured_profile=self.config.scene.reference_profiles.get(decision.scene, ""),
            )
            audio_bytes = await service.synthesize(
                job.text,
                self.config.delivery.max_audio_bytes,
                profile_name,
                decision.scene,
            )

        artifact = await self._stage_voice_artifact(
            audio_bytes=audio_bytes,
            job=job,
            decision=decision,
            resolved_profile=profile_name,
            transport=transport,
            sox_enabled=sox_enabled,
        )
        if not self._job_is_current(job):
            await self._record_artifact_outcome_reliably(artifact, "skipped_stale")
            self.ctx.logger.info(
                "TTS 推理完成后配置已变化，保留产物并跳过旧代次语音投递: artifact_id=%s stream=%s message_id=%s",
                artifact.id,
                job.stream_id,
                job.message_id,
            )
            return
        try:
            if transport == "voiceurl":
                sent = await self._send_voiceurl(artifact, job)
            else:
                sent = await self.ctx.call_capability(
                    "send.custom",
                    message_type="voice",
                    content=base64.b64encode(audio_bytes).decode("ascii"),
                    stream_id=job.stream_id,
                    processed_plain_text="[语音]",
                    storage_message=False,
                )
        except asyncio.CancelledError:
            await self._record_artifact_outcome_after_cancellation(artifact)
            raise
        except Exception as exc:
            await self._record_artifact_failure_without_masking(artifact, exc)
            raise
        if not sent:
            failure = GPTSoVITSError(f"QQ 语音发送失败: stream={job.stream_id} source={job.source}")
            await self._record_artifact_outcome_reliably(artifact, "failed", str(failure))
            if self._job_is_current(job):
                raise failure
            return
        await self._record_artifact_outcome_reliably(artifact, "sent")

    async def _stage_voice_artifact(
        self,
        audio_bytes: bytes,
        job: VoiceJob,
        decision: VoiceDecision,
        resolved_profile: str,
        transport: str,
        sox_enabled: bool,
    ) -> VoiceArtifact:
        """在线程中提交最终 WAV；取消竞态下仍尽力留下可审计状态。"""

        store = self._require_artifact_store()
        trace = ArtifactTrace(
            stream_id=job.stream_id,
            message_id=job.message_id,
            turn_id=job.turn_id or job.message_id,
            source=job.source,
            config_epoch=job.config_epoch,
            text_chars=len(job.text),
            selected_profile=decision.profile,
            resolved_profile=resolved_profile,
            scene=decision.scene,
            transport=transport,
            sox_enabled=sox_enabled,
        )
        stage_task = asyncio.create_task(
            asyncio.to_thread(store.stage, audio_bytes, trace),
            name=f"gpt-sovits-voice-artifact-stage-{job.message_id}",
        )
        try:
            return await asyncio.shield(stage_task)
        except asyncio.CancelledError:
            try:
                artifact = await stage_task
                await self._record_artifact_outcome_reliably(artifact, "cancelled")
            except Exception as exc:
                self.ctx.logger.error("取消期间提交语音产物失败: message_id=%s error=%s", job.message_id, exc)
            raise

    async def _record_artifact_outcome(
        self,
        artifact: VoiceArtifact,
        status: str,
        error: str = "",
    ) -> None:
        """原子更新 sidecar 和事件日志，不改变 WAV 身份与摘要。"""

        store = self._require_artifact_store()
        await self._run_artifact_io(
            store.record_outcome,
            artifact,
            status,
            error,
            task_name=f"gpt-sovits-voice-artifact-record-{artifact.id}",
        )

    async def _record_artifact_outcome_reliably(
        self,
        artifact: VoiceArtifact,
        status: str,
        error: str = "",
    ) -> None:
        """终态提交遭遇外层取消时等待原子写结束，避免把已发送语音留为 staged。"""

        outcome_task = asyncio.create_task(
            self._record_artifact_outcome(artifact, status, error),
            name=f"gpt-sovits-voice-artifact-outcome-{artifact.id}",
        )
        try:
            await asyncio.shield(outcome_task)
        except asyncio.CancelledError:
            try:
                await outcome_task
            except Exception as exc:
                self.ctx.logger.error(
                    "取消期间等待语音产物终态失败: artifact_id=%s status=%s error=%s",
                    artifact.id,
                    status,
                    exc,
                )
            raise

    async def _record_artifact_outcome_after_cancellation(self, artifact: VoiceArtifact) -> None:
        """任务取消时尽力刷入 cancelled，同时不吞掉原始 CancelledError。"""

        try:
            await self._record_artifact_outcome_reliably(artifact, "cancelled")
        except Exception as exc:
            self.ctx.logger.error(
                "取消期间更新语音产物状态失败: artifact_id=%s error=%s",
                artifact.id,
                exc,
            )

    async def _record_artifact_failure_without_masking(
        self,
        artifact: VoiceArtifact,
        delivery_error: Exception,
    ) -> None:
        """投递异常时保留原异常，sidecar 更新失败只作为观测错误。"""

        error_summary = f"{type(delivery_error).__name__}: {delivery_error}"[:300]
        try:
            await self._record_artifact_outcome_reliably(artifact, "failed", error_summary)
        except Exception as exc:
            self._record_error(
                f"语音投递失败后更新产物状态失败 artifact_id={artifact.id}",
                exc,
            )

    async def _send_voiceurl(self, artifact: VoiceArtifact, job: VoiceJob) -> bool:
        """把同一份已提交 WAV 的 file URI 交给本机 NapCat。"""

        return bool(
            await self.ctx.send.custom(
                "voiceurl",
                artifact.file_uri,
                job.stream_id,
                processed_plain_text="[语音]",
                set_reply=False,
                storage_message=False,
            )
        )

    async def _send_control_text(self, text: str, stream_id: str) -> bool:
        """发送带稳定内部标记的命令回执，供延迟到达的 Hook 过滤。"""

        normalized_stream_id = stream_id.strip()
        if not normalized_stream_id:
            return False
        return bool(
            await self.ctx.call_capability(
                "send.custom",
                message_type="text",
                content=text,
                stream_id=normalized_stream_id,
                processed_plain_text=_CONTROL_TEXT_MARKER,
                storage_message=False,
            )
        )

    def _platform_enabled(self, platform: str) -> bool:
        """判断平台是否在自然语音投递白名单内。"""

        normalized_platform = platform.strip().lower()
        allowed_platforms = {item.strip().lower() for item in self.config.delivery.platforms if item.strip()}
        return normalized_platform in allowed_platforms

    def _remember_dedupe_key(self, key: str) -> None:
        """以固定容量记录已入队消息 ID。"""

        self._dedupe[key] = None
        self._dedupe.move_to_end(key)
        while len(self._dedupe) > self.config.delivery.dedupe_capacity:
            self._dedupe.popitem(last=False)

    def _require_service_guard(self) -> asyncio.Lock:
        """返回已初始化的服务锁。"""

        if self._service_guard is None:
            raise RuntimeError("GPT-SoVITS 服务锁尚未初始化")
        return self._service_guard

    def _require_artifact_store(self) -> VoiceArtifactStore:
        """返回已初始化的短期语音产物仓。"""

        if self._artifact_store is None:
            raise RuntimeError("语音产物仓尚未初始化")
        return self._artifact_store

    def _track_background_task(self, task: asyncio.Task[Any]) -> None:
        """持有后台 Task 强引用并消费未处理异常。"""

        if self._closing:
            task.cancel()
            return
        self._background_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(done_task)
            if done_task.cancelled():
                return
            exception = done_task.exception()
            if exception is not None:
                self._record_error(f"后台任务异常 task={done_task.get_name()}", exception)

        task.add_done_callback(_on_done)

    def _schedule_config_reload(self, target_epoch: int, task_name: str) -> None:
        """取消已过时的配置重建，并仅保留最新配置代次任务。"""

        previous_task = self._config_reload_task
        if previous_task is not None and not previous_task.done():
            previous_task.cancel()
        task = asyncio.create_task(self._replace_service(target_epoch), name=task_name)
        self._config_reload_task = task
        self._track_background_task(task)

        def _clear_current_reload(done_task: asyncio.Task[Any]) -> None:
            if self._config_reload_task is done_task:
                self._config_reload_task = None

        task.add_done_callback(_clear_current_reload)

    def _record_error(self, context: str, exc: BaseException) -> None:
        """记录可通过状态命令查看的最近错误。"""

        self._last_error = f"{context}: {exc}"
        self.ctx.logger.error("%s: %s", context, exc, exc_info=(type(exc), exc, exc.__traceback__))


def create_plugin() -> GPTSoVITSVoicePlugin:
    """创建插件实例。"""

    return GPTSoVITSVoicePlugin()
