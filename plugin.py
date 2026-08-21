"""MaiBot GPT-SoVITS QQ 语音插件入口。"""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Any, Dict, Optional, Set, Tuple
from uuid import uuid4

import asyncio
import base64

from maibot_sdk import Command, HookHandler, MaiBotPlugin
from maibot_sdk.types import HookMode

from .config_models import GPTSoVITSVoicePluginConfig
from .voice_service import GPTSoVITSError, GPTSoVITSService, extract_text_segments, message_has_voice_component

_CONTROL_TEXT_MARKER = "[dogtwomey.gpt-sovits-voice-plugin:control]"


@dataclass(frozen=True)
class VoiceJob:
    """一条待合成并投递的语音任务。"""

    stream_id: str
    text: str
    message_id: str
    source: str


class GPTSoVITSVoicePlugin(MaiBotPlugin):
    """把 QQ 实际成功发送的文本异步补发为 GPT-SoVITS 语音。"""

    config_model = GPTSoVITSVoicePluginConfig

    def __init__(self) -> None:
        super().__init__()
        self._queue: Optional[asyncio.Queue[VoiceJob]] = None
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._service: Optional[GPTSoVITSService] = None
        self._service_guard: Optional[asyncio.Lock] = None
        self._background_tasks: Set[asyncio.Task[Any]] = set()
        self._dedupe: OrderedDict[str, None] = OrderedDict()
        self._closing = False
        self._last_error = ""

    async def on_load(self) -> None:
        """创建后台队列；模型预热不占用插件加载 RPC。"""

        self._closing = False
        self._queue = asyncio.Queue()
        self._service_guard = asyncio.Lock()
        self._service = self._build_service() if self.config.plugin.enabled else None
        self._schedule_existing_audio_cleanup()
        self._worker_task = asyncio.create_task(self._voice_worker(), name="gpt-sovits-voice-worker")
        if self.config.plugin.enabled and self.config.provider.prewarm_on_load:
            self._track_background_task(
                asyncio.create_task(self._prewarm_service(), name="gpt-sovits-voice-prewarm")
            )
        self.ctx.logger.info(
            "GPT-SoVITS QQ 语音插件已加载: transport=%s queue_capacity=%s auto_voice=%s",
            self.config.delivery.transport,
            self.config.delivery.queue_capacity,
            self.config.delivery.auto_voice,
        )

    async def on_unload(self) -> None:
        """停止后台任务并且只关闭插件自己创建的 API 进程。"""

        self._closing = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            await asyncio.gather(self._worker_task, return_exceptions=True)
            self._worker_task = None

        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()

        guard = self._service_guard
        if guard is not None:
            async with guard:
                service = self._service
                self._service = None
                if service is not None:
                    await service.close()
        self._queue = None
        self._service_guard = None
        self.ctx.logger.info("GPT-SoVITS QQ 语音插件已卸载")

    async def on_config_update(self, scope: str, config_data: Dict[str, Any], version: str) -> None:
        """插件自身配置更新后在后台重建模型服务。"""

        del config_data, version
        if scope != "self" or self._closing:
            return
        self.ctx.logger.info("检测到语音插件配置更新，正在后台重建 GPT-SoVITS 服务")
        self._track_background_task(
            asyncio.create_task(self._replace_service(), name="gpt-sovits-voice-config-reload")
        )

    @HookHandler(
        "send_service.after_send",
        name="gpt_sovits_voice_after_send",
        description="成功发送 QQ 文本后快速入队，由后台合成并补发 QQ 语音",
        mode=HookMode.OBSERVE,
        timeout_ms=1000,
    )
    async def handle_after_send(
        self,
        message: Optional[Dict[str, Any]] = None,
        sent: bool = False,
        typing: bool = False,
        **kwargs: Any,
    ) -> None:
        """只做同步过滤和无等待入队，避免触发宿主 5 秒 Hook 超时。"""

        del kwargs, typing
        if self._closing or not sent or not self.config.plugin.enabled:
            return None
        if not self.config.delivery.auto_voice or not isinstance(message, dict):
            return None
        if str(message.get("processed_plain_text") or "") == _CONTROL_TEXT_MARKER:
            return None

        platform = str(message.get("platform") or "").strip().lower()
        allowed_platforms = {item.strip().lower() for item in self.config.delivery.platforms if item.strip()}
        if platform not in allowed_platforms:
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
        dedupe_key = f"{platform}\0{stream_id}\0{message_id}" if message_id else ""
        if dedupe_key and dedupe_key in self._dedupe:
            return None

        job = VoiceJob(stream_id=stream_id, text=text, message_id=message_id, source="after_send")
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
        model_name = Path(self.config.model.sovits_weights_path).name
        lines = [
            "GPT-SoVITS QQ 语音状态",
            f"- API：{'已就绪' if api_ready else '未就绪'}（{service.base_url if service else '未创建'}）",
            f"- 进程：{'插件独占' if service and service.owns_process else '未由插件持有'}",
            f"- 模型：{model_name} / {self.config.model.version}",
            f"- 传输：{self.config.delivery.transport}",
            f"- 队列：{queue_size}/{self.config.delivery.queue_capacity}",
        ]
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
        self._track_background_task(
            asyncio.create_task(self._restart_service(), name="gpt-sovits-voice-manual-reload")
        )
        sent = await self._send_control_text("已请求重载 GPT-SoVITS 服务，请稍后用 /voice_status 查看状态。", stream_id)
        return sent, None, True

    def _build_service(self) -> GPTSoVITSService:
        """从当前强类型配置构造服务实例。"""

        return GPTSoVITSService(
            provider=self.config.provider,
            model=self.config.model,
            reference=self.config.reference,
            inference=self.config.inference,
            runtime_dir=self.ctx.paths.runtime_dir,
            data_dir=self.ctx.paths.data_dir,
            logger=self.ctx.logger,
        )

    async def _prewarm_service(self) -> None:
        """在后台验证模型并等待 API 就绪。"""

        try:
            await self._with_service_ensure_ready()
            self._last_error = ""
        except Exception as exc:
            self._record_error("GPT-SoVITS 后台预热失败", exc)

    async def _with_service_ensure_ready(self) -> None:
        """在插件服务锁内确保当前服务就绪。"""

        guard = self._require_service_guard()
        async with guard:
            service = self._service
            if service is None:
                raise GPTSoVITSError("GPT-SoVITS 服务尚未创建")
            await service.ensure_ready()

    async def _replace_service(self) -> None:
        """配置更新后关闭旧服务并创建配置快照对应的新服务。"""

        guard = self._require_service_guard()
        try:
            async with guard:
                old_service = self._service
                if old_service is not None:
                    await old_service.close()
                if self._closing or not self.config.plugin.enabled:
                    self._service = None
                else:
                    self._service = self._build_service()
                    if self.config.provider.prewarm_on_load:
                        await self._service.ensure_ready()
            self._last_error = ""
        except Exception as exc:
            self._record_error("配置更新后的 GPT-SoVITS 服务重建失败", exc)

    async def _restart_service(self) -> None:
        """串行执行手动服务重载。"""

        if self._closing or not self.config.plugin.enabled:
            return
        guard = self._require_service_guard()
        try:
            async with guard:
                if self._closing or not self.config.plugin.enabled:
                    return
                service = self._service
                if service is None:
                    self._service = self._build_service()
                    service = self._service
                await service.restart()
            self._last_error = ""
        except Exception as exc:
            self._record_error("GPT-SoVITS 服务重载失败", exc)

    def _enqueue_job(self, job: VoiceJob) -> bool:
        """无等待地入队；满载时保留原文本并明确记录丢弃。"""

        queue = self._queue
        if queue is None or self._closing or not self.config.plugin.enabled:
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

    async def _voice_worker(self) -> None:
        """单 worker 保证同一模型和所有会话的推理、发送顺序稳定。"""

        queue = self._queue
        if queue is None:
            raise RuntimeError("TTS 队列尚未初始化")
        while True:
            job = await queue.get()
            try:
                await self._synthesize_and_send(job)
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

    async def _synthesize_and_send(self, job: VoiceJob) -> None:
        """完成一次推理，并按配置通过本地文件或 Base64 投递。"""

        guard = self._require_service_guard()
        async with guard:
            service = self._service
            if service is None:
                self._service = self._build_service()
                service = self._service
            audio_bytes = await service.synthesize(job.text, self.config.delivery.max_audio_bytes)

        if self.config.delivery.transport == "voiceurl":
            sent = await self._send_voiceurl(audio_bytes, job)
        else:
            sent = await self.ctx.call_capability(
                "send.custom",
                message_type="voice",
                content=base64.b64encode(audio_bytes).decode("ascii"),
                stream_id=job.stream_id,
                processed_plain_text="[语音]",
                storage_message=False,
            )
        if not sent:
            raise GPTSoVITSError(f"QQ 语音发送失败: stream={job.stream_id} source={job.source}")

    async def _send_voiceurl(self, audio_bytes: bytes, job: VoiceJob) -> bool:
        """把 WAV 放入共享运行时目录，以 file URI 交给本机 NapCat。"""

        audio_dir = self.ctx.paths.runtime_dir.resolve() / "audio"
        await asyncio.to_thread(audio_dir.mkdir, parents=True, exist_ok=True)
        audio_path = audio_dir / f"tts-{uuid4().hex}.wav"
        await asyncio.to_thread(audio_path.write_bytes, audio_bytes)
        try:
            sent = await self.ctx.send.custom(
                "voiceurl",
                audio_path.resolve().as_uri(),
                job.stream_id,
                processed_plain_text="[语音]",
                set_reply=False,
                storage_message=False,
            )
        except Exception:
            await asyncio.to_thread(audio_path.unlink, missing_ok=True)
            raise
        self._track_background_task(
            asyncio.create_task(
                self._delete_audio_later(audio_path),
                name=f"gpt-sovits-voice-cleanup-{audio_path.stem}",
            )
        )
        return bool(sent)

    async def _delete_audio_later(self, audio_path: Path, delay_seconds: Optional[float] = None) -> None:
        """给 NapCat 留出读取/转码窗口后删除临时 WAV。"""

        cleanup_delay = self.config.delivery.file_cleanup_delay_seconds if delay_seconds is None else delay_seconds
        await asyncio.sleep(max(0.0, cleanup_delay))
        await asyncio.to_thread(audio_path.unlink, missing_ok=True)

    def _schedule_existing_audio_cleanup(self) -> None:
        """重启后续接管遗留 WAV，并按原创建时间补足延迟清理窗口。"""

        audio_dir = self.ctx.paths.runtime_dir.resolve() / "audio"
        if not audio_dir.is_dir():
            return
        current_time = time()
        for audio_path in audio_dir.glob("tts-*.wav"):
            try:
                age_seconds = max(0.0, current_time - audio_path.stat().st_mtime)
            except OSError as exc:
                self.ctx.logger.warning("读取临时语音状态失败: path=%s error=%s", audio_path, exc)
                continue
            remaining_delay = max(0.0, self.config.delivery.file_cleanup_delay_seconds - age_seconds)
            self._track_background_task(
                asyncio.create_task(
                    self._delete_audio_later(audio_path, remaining_delay),
                    name=f"gpt-sovits-voice-cleanup-existing-{audio_path.stem}",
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

    def _record_error(self, context: str, exc: BaseException) -> None:
        """记录可通过状态命令查看的最近错误。"""

        self._last_error = f"{context}: {exc}"
        self.ctx.logger.error("%s: %s", context, exc, exc_info=(type(exc), exc, exc.__traceback__))


def create_plugin() -> GPTSoVITSVoicePlugin:
    """创建插件实例。"""

    return GPTSoVITSVoicePlugin()
