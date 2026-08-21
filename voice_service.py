"""GPT-SoVITS 独占 API 进程与推理客户端。"""

from contextlib import suppress
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import asyncio
import json
import logging
import os
import subprocess
import wave

from aiohttp import ClientError, ClientSession, ClientTimeout

from .config_models import InferenceConfig, ProviderConfig, SoXConfig
from .voice_bundle import VoiceBundle, VoiceReference
from .voice_postprocess import SoXPostprocessor
from .voice_scenes import apply_scene


class GPTSoVITSError(RuntimeError):
    """GPT-SoVITS 配置、启动或推理错误。"""


def extract_text_segments(message: Dict[str, Any]) -> str:
    """只提取实际出站 TextComponent，避免朗读引用消息正文。"""

    raw_message = message.get("raw_message")
    if not isinstance(raw_message, list):
        return ""

    text_parts: List[str] = []
    for component in raw_message:
        if not isinstance(component, dict) or str(component.get("type") or "").lower() != "text":
            continue
        data = component.get("data")
        if isinstance(data, str):
            text_parts.append(data)
    return "".join(text_parts).strip()


def message_has_voice_component(message: Dict[str, Any]) -> bool:
    """判断消息是否已经包含语音组件，防止语音补发递归。"""

    raw_message = message.get("raw_message")
    if not isinstance(raw_message, list):
        return False
    voice_types = {"voice", "voiceurl", "record"}
    return any(
        isinstance(component, dict) and str(component.get("type") or "").lower() in voice_types
        for component in raw_message
    )


def build_tts_request(
    text: str,
    reference: VoiceReference,
    inference: InferenceConfig,
) -> Dict[str, Any]:
    """构造 api_v2.py 的确定性 WAV 推理请求。"""

    return {
        "text": text,
        "text_lang": inference.text_language,
        "ref_audio_path": str(reference.audio_path),
        "aux_ref_audio_paths": [],
        "prompt_text": reference.prompt_text,
        "prompt_lang": reference.language,
        "top_k": inference.top_k,
        "top_p": inference.top_p,
        "temperature": inference.temperature,
        "text_split_method": inference.text_split_method,
        "batch_size": inference.batch_size,
        "batch_threshold": inference.batch_threshold,
        "split_bucket": inference.split_bucket,
        "speed_factor": inference.speed_factor,
        "fragment_interval": inference.fragment_interval,
        "seed": inference.seed,
        "media_type": "wav",
        "streaming_mode": False,
        "parallel_infer": inference.parallel_infer,
        "repetition_penalty": inference.repetition_penalty,
        "sample_steps": 32,
        "super_sampling": False,
    }


def validate_wav_bytes(audio_bytes: bytes, max_audio_bytes: int) -> Tuple[int, int, int]:
    """校验 API 返回的是有限大小、包含有效采样帧的 WAV。"""

    if not audio_bytes:
        raise GPTSoVITSError("GPT-SoVITS 返回了空音频")
    if len(audio_bytes) > max_audio_bytes:
        raise GPTSoVITSError(f"WAV 体积 {len(audio_bytes)} 字节，超过上限 {max_audio_bytes} 字节")
    if len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        raise GPTSoVITSError("GPT-SoVITS 返回的内容不是有效 RIFF/WAVE")

    try:
        with wave.open(BytesIO(audio_bytes), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            compression_type = wav_file.getcomptype()
            frame_bytes = wav_file.readframes(frame_count)
    except (EOFError, wave.Error) as exc:
        raise GPTSoVITSError(f"WAV 结构校验失败: {exc}") from exc

    if channels <= 0 or sample_rate <= 0 or sample_width <= 0 or frame_count <= 0:
        raise GPTSoVITSError("WAV 不包含有效音频帧")
    if compression_type != "NONE":
        raise GPTSoVITSError(f"WAV 使用了不支持的压缩类型: {compression_type}")
    expected_frame_bytes = channels * sample_width * frame_count
    if len(frame_bytes) != expected_frame_bytes:
        raise GPTSoVITSError(f"WAV 帧数据被截断: expected={expected_frame_bytes}, actual={len(frame_bytes)}")
    return channels, sample_rate, frame_count


async def read_limited_stream(stream: Any, max_bytes: int) -> bytes:
    """分块读取完整 HTTP 响应，超过上限时立即失败。"""

    payload = bytearray()
    async for chunk in stream.iter_chunked(64 * 1024):
        if len(payload) + len(chunk) > max_bytes:
            raise GPTSoVITSError(f"WAV 体积超过上限 {max_bytes} 字节")
        payload.extend(chunk)
    return bytes(payload)


def _file_sha256(path: Path) -> str:
    """流式计算文件 SHA-256。"""

    digest = sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_file(
    path_value: str | Path,
    label: str,
    expected_sha256: str = "",
    expected_bytes: int = 0,
) -> Path:
    """校验必需文件及可选 SHA-256。"""

    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise GPTSoVITSError(f"{label}不存在或不是文件: {path}")

    if expected_bytes > 0:
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise GPTSoVITSError(f"{label}大小不匹配: expected={expected_bytes}, actual={actual_bytes}, path={path}")

    normalized_hash = expected_sha256.strip().lower()
    if normalized_hash:
        actual_hash = _file_sha256(path)
        if actual_hash != normalized_hash:
            raise GPTSoVITSError(
                f"{label} SHA-256 不匹配: expected={normalized_hash}, actual={actual_hash}, path={path}"
            )
    return path


def validate_assets(
    provider: ProviderConfig,
    bundle: VoiceBundle,
    verify_hashes: bool,
) -> Dict[str, Path]:
    """在启动 API 前验证仓库、运行时、模型与参考音频。"""

    if provider.bind_host not in {"127.0.0.1", "localhost", "::1"}:
        raise GPTSoVITSError("GPT-SoVITS API 只能绑定本机回环地址")

    repository_path = Path(provider.repository_path).expanduser().resolve()
    if not repository_path.is_dir():
        raise GPTSoVITSError(f"GPT-SoVITS 仓库不存在: {repository_path}")

    python_path = _validate_file(provider.python_path, "GPT-SoVITS Python")
    api_script = _validate_file(provider.api_script, "GPT-SoVITS api_v2.py")
    model = bundle.model
    gpt_path = _validate_file(
        model.gpt_path,
        "GPT 权重",
        model.gpt_sha256 if verify_hashes else "",
        model.gpt_bytes,
    )
    sovits_path = _validate_file(
        model.sovits_path,
        "SoVITS 权重",
        model.sovits_sha256 if verify_hashes else "",
        model.sovits_bytes,
    )

    bert_path = Path(provider.bert_base_path).expanduser().resolve()
    hubert_path = Path(provider.cnhuhbert_base_path).expanduser().resolve()
    if not bert_path.is_dir():
        raise GPTSoVITSError(f"BERT 模型目录不存在: {bert_path}")
    if not hubert_path.is_dir():
        raise GPTSoVITSError(f"HuBERT 模型目录不存在: {hubert_path}")

    assets = {
        "repository": repository_path,
        "python": python_path,
        "api_script": api_script,
        "gpt": gpt_path,
        "sovits": sovits_path,
        "bert": bert_path,
        "hubert": hubert_path,
    }
    for profile_name, reference in bundle.profiles.items():
        assets[f"reference:{profile_name}"] = _validate_file(
            reference.audio_path,
            f"参考音频 profile={profile_name}",
            reference.audio_sha256 if verify_hashes else "",
            reference.audio_bytes,
        )
    return assets


class GPTSoVITSService:
    """管理专用 api_v2.py，并串行提供 TTS 请求。"""

    def __init__(
        self,
        provider: ProviderConfig,
        bundle: VoiceBundle,
        inference: InferenceConfig,
        verify_hashes: bool,
        runtime_dir: Path,
        data_dir: Path,
        logger: logging.Logger,
        postprocess: Optional[SoXConfig] = None,
    ) -> None:
        self.provider = provider.model_copy(deep=True)
        self.bundle = bundle
        self.inference = inference.model_copy(deep=True)
        self.verify_hashes = verify_hashes or bundle.strict_contract
        self.runtime_dir = runtime_dir.resolve()
        self.data_dir = data_dir.resolve()
        self.logger = logger
        self.postprocess = (postprocess or SoXConfig()).model_copy(deep=True)
        self._postprocessor = (
            SoXPostprocessor(self.postprocess, self.runtime_dir, self.logger) if self.postprocess.enabled else None
        )
        self._session: Optional[ClientSession] = None
        self._process: Optional[asyncio.subprocess.Process] = None
        self._process_log: Optional[BinaryIO] = None
        self._startup_lock = asyncio.Lock()
        self._inference_lock = asyncio.Lock()
        self._assets: Optional[Dict[str, Path]] = None
        self._reused_service_configured = False

    @property
    def base_url(self) -> str:
        """返回本机 API 基础地址。"""

        host = "[::1]" if self.provider.bind_host == "::1" else self.provider.bind_host
        return f"http://{host}:{self.provider.port}"

    @property
    def owns_process(self) -> bool:
        """当前服务进程是否由本实例创建且仍在运行。"""

        return self._process is not None and self._process.returncode is None

    async def _get_session(self) -> ClientSession:
        """按需创建 HTTP 会话。"""

        if self._session is None or self._session.closed:
            self._session = ClientSession()
        return self._session

    async def probe_ready(self) -> bool:
        """确认 OpenAPI 可访问且包含 /tts。"""

        session = await self._get_session()
        timeout = ClientTimeout(total=self.provider.health_timeout_seconds)
        try:
            async with session.get(f"{self.base_url}/openapi.json", timeout=timeout) as response:
                if response.status != 200:
                    return False
                payload = await response.json(content_type=None)
        except (ClientError, TimeoutError, ValueError):
            return False
        return isinstance(payload, dict) and "/tts" in payload.get("paths", {})

    async def ensure_ready(self) -> None:
        """验证资产并确保正确权重的 API 已就绪。"""

        async with self._startup_lock:
            if self._assets is None:
                self._assets = await asyncio.to_thread(
                    validate_assets,
                    self.provider,
                    self.bundle,
                    self.verify_hashes,
                )

            if await self.probe_ready():
                if self.owns_process:
                    return
                if not self.provider.reuse_existing_service:
                    raise GPTSoVITSError(
                        f"{self.base_url} 已存在 GPT-SoVITS 服务，但配置禁止复用；"
                        "请关闭该服务、修改端口或显式开启 reuse_existing_service"
                    )
                if not self._reused_service_configured:
                    await self._configure_reused_service()
                    self._reused_service_configured = True
                return

            self._reused_service_configured = False

            if not self.provider.manage_process:
                raise GPTSoVITSError(f"GPT-SoVITS API 未就绪且 manage_process=false: {self.base_url}")

            if self._process is not None and self._process.returncode is not None:
                self.logger.warning("检测到 GPT-SoVITS API 已退出，准备重启: returncode=%s", self._process.returncode)
                self._process = None
                self._close_process_log()
            if not self.owns_process:
                await self._start_process()
            await self._wait_until_ready()

    def _write_runtime_config(self) -> Path:
        """写入本插件独占的推理配置，不修改 GPT-SoVITS 工作树。"""

        if self._assets is None:
            raise GPTSoVITSError("模型资产尚未验证")
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.runtime_dir / "gpt-sovits-tts-infer.yaml"
        payload = {
            "custom": {
                "bert_base_path": self._assets["bert"].as_posix(),
                "cnhuhbert_base_path": self._assets["hubert"].as_posix(),
                "device": self.provider.device,
                "is_half": self.provider.is_half,
                "t2s_weights_path": self._assets["gpt"].as_posix(),
                "version": self.bundle.model.version,
                "vits_weights_path": self._assets["sovits"].as_posix(),
            }
        }
        config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return config_path

    async def _start_process(self) -> None:
        """无 shell 启动独占 api_v2.py 进程。"""

        if self._assets is None:
            raise GPTSoVITSError("模型资产尚未验证")

        runtime_config = self._write_runtime_config()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.data_dir / "gpt-sovits-api.log"
        self._process_log = log_path.open("ab", buffering=0)
        command = [
            str(self._assets["python"]),
            str(self._assets["api_script"]),
            "-a",
            self.provider.bind_host,
            "-p",
            str(self.provider.port),
            "-c",
            str(runtime_config),
        ]
        process_kwargs: Dict[str, Any] = {
            "cwd": str(self._assets["repository"]),
            "env": {**os.environ, "PYTHONUTF8": "1"},
            "stderr": asyncio.subprocess.STDOUT,
            "stdout": self._process_log,
        }
        if os.name == "nt":
            process_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            self._process = await asyncio.create_subprocess_exec(*command, **process_kwargs)
        except Exception:
            self._close_process_log()
            raise
        self.logger.info(
            "已启动专用 GPT-SoVITS API: pid=%s url=%s log=%s",
            self._process.pid,
            self.base_url,
            log_path,
        )
        self._reused_service_configured = False

    async def _wait_until_ready(self) -> None:
        """等待模型加载完成，并在进程提前退出时立即报错。"""

        deadline = monotonic() + self.provider.startup_timeout_seconds
        while monotonic() < deadline:
            if self._process is not None and self._process.returncode is not None:
                exit_code = self._process.returncode
                self._process = None
                self._close_process_log()
                raise GPTSoVITSError(f"GPT-SoVITS API 启动失败，退出码 {exit_code}；请检查插件数据目录日志")
            if await self.probe_ready():
                self.logger.info("GPT-SoVITS API 已就绪: %s", self.base_url)
                return
            await asyncio.sleep(0.5)
        await self._stop_owned_process()
        raise GPTSoVITSError(
            f"GPT-SoVITS API 在 {self.provider.startup_timeout_seconds:.1f} 秒内未就绪: {self.base_url}"
        )

    async def _configure_reused_service(self) -> None:
        """显式复用服务时，将其进程级全局权重切换为当前配置。"""

        if self._assets is None:
            raise GPTSoVITSError("模型资产尚未验证")
        session = await self._get_session()
        timeout = ClientTimeout(total=self.provider.request_timeout_seconds)
        endpoints = [
            ("set_sovits_weights", "weights_path", str(self._assets["sovits"])),
            ("set_gpt_weights", "weights_path", str(self._assets["gpt"])),
        ]
        for endpoint, parameter, value in endpoints:
            async with session.get(
                f"{self.base_url}/{endpoint}",
                params={parameter: value},
                timeout=timeout,
            ) as response:
                body = await response.text()
                if response.status != 200:
                    raise GPTSoVITSError(f"复用服务切换权重失败: {endpoint} HTTP {response.status}: {body[:500]}")
        self.logger.warning("正在复用共享 GPT-SoVITS API，已将其全局权重切换为本插件模型: %s", self.base_url)

    async def synthesize(
        self,
        text: str,
        max_audio_bytes: int,
        profile_name: str,
        scene: str = "speech",
    ) -> bytes:
        """串行调用 /tts 并返回已校验的 WAV。"""

        normalized_text = text.strip()
        if not normalized_text:
            raise GPTSoVITSError("待合成文本为空")
        reference = self.bundle.require_profile(profile_name)

        async with self._inference_lock:
            await self.ensure_ready()
            session = await self._get_session()
            timeout = ClientTimeout(total=self.provider.request_timeout_seconds)
            inference = self.bundle.apply_profile_sampling(self.inference, profile_name)
            inference = apply_scene(inference, scene)
            request_payload = build_tts_request(normalized_text, reference, inference)
            try:
                async with session.post(
                    f"{self.base_url}/tts",
                    json=request_payload,
                    timeout=timeout,
                ) as response:
                    if response.status != 200:
                        error_body = (await response.content.read(4096)).decode("utf-8", errors="replace")
                        raise GPTSoVITSError(f"GPT-SoVITS /tts HTTP {response.status}: {error_body}")
                    content_type = response.headers.get("Content-Type", "").lower()
                    if "audio" not in content_type and "wav" not in content_type:
                        raise GPTSoVITSError(f"GPT-SoVITS /tts 返回了意外 Content-Type: {content_type or '缺失'}")
                    audio_bytes = await read_limited_stream(response.content, max_audio_bytes)
            except (ClientError, TimeoutError) as exc:
                raise GPTSoVITSError(f"GPT-SoVITS /tts 请求失败: {exc}") from exc

            channels, sample_rate, frame_count = validate_wav_bytes(audio_bytes, max_audio_bytes)
            mastering_scene = self.postprocess.profile_override
            if self._postprocessor is not None:
                audio_bytes = await self._postprocessor.process(
                    audio_bytes,
                    scene if mastering_scene == "auto" else mastering_scene,
                    max_audio_bytes,
                )
                channels, sample_rate, frame_count = validate_wav_bytes(audio_bytes, max_audio_bytes)
            self.logger.info(
                "TTS 合成完成: profile=%s scene=%s sox=%s chars=%s bytes=%s channels=%s sample_rate=%s frames=%s",
                reference.name,
                scene,
                self._postprocessor is not None,
                len(normalized_text),
                len(audio_bytes),
                channels,
                sample_rate,
                frame_count,
            )
            return audio_bytes

    async def restart(self) -> None:
        """重启自有服务，或重新固定显式复用服务的权重。"""

        async with self._startup_lock:
            if self.owns_process:
                await self._stop_owned_process()
            elif await self.probe_ready() and self.provider.reuse_existing_service:
                if self._assets is None:
                    self._assets = await asyncio.to_thread(
                        validate_assets,
                        self.provider,
                        self.bundle,
                        self.verify_hashes,
                    )
                await self._configure_reused_service()
                self._reused_service_configured = True
                return
        await self.ensure_ready()

    async def close(self) -> None:
        """仅关闭本实例创建的进程与 HTTP 会话。"""

        await self._stop_owned_process()
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        self._reused_service_configured = False

    async def _stop_owned_process(self) -> None:
        """终止并回收自有 API 进程。"""

        process = self._process
        self._reused_service_configured = False
        if process is None:
            self._close_process_log()
            return

        cleanup_task = asyncio.create_task(self._terminate_owned_process(process))
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            # Host 取消卸载任务时，继续等待已启动的回收流程，避免遗留占用端口/CUDA 的子进程。
            try:
                await cleanup_task
            except Exception:
                self.logger.exception("卸载取消期间 GPT-SoVITS API 回收失败，保留进程句柄供后续重试")
            raise
        finally:
            if process.returncode is not None and self._process is process:
                self._process = None
                self.logger.info(
                    "已关闭专用 GPT-SoVITS API: pid=%s returncode=%s",
                    process.pid,
                    process.returncode,
                )
                self._close_process_log()

    async def _terminate_owned_process(self, process: asyncio.subprocess.Process) -> None:
        """请求进程退出，超时后强制结束，并等待操作系统确认退出。"""

        if process.returncode is None:
            process.terminate()
            try:
                # Host 只给 Runner 约 5 秒完成 shutdown；必须在此之前升级为强制结束，
                # 否则模型仍在 CUDA 初始化时可能被 Host 先杀掉 Runner，留下占用端口的子进程。
                await asyncio.wait_for(process.wait(), 2.0)
            except TimeoutError:
                if process.returncode is None:
                    process.kill()
                    await asyncio.wait_for(process.wait(), 1.0)
        if process.returncode is None:
            raise GPTSoVITSError(f"GPT-SoVITS API 退出状态未确认: pid={process.pid}")

    def _close_process_log(self) -> None:
        """关闭子进程日志文件句柄。"""

        if self._process_log is not None:
            with suppress(OSError):
                self._process_log.close()
        self._process_log = None
