"""多后端语音合成服务（GPT-SoVITS v2ProPlus/v4、IndexTTS2、CosyVoice 3.0）。"""

from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import asyncio
import json
import logging
import os
import subprocess

from aiohttp import ClientError, ClientSession, ClientTimeout

from .config_models import InferenceConfig, ProviderConfig, SoXConfig
from .voice_bundle import VoiceBundle
from .voice_postprocess import SoXPostprocessError, SoXPostprocessor, inspect_pcm_wav
from .voice_rendering import RenderingPlan, build_rendering_plan
from .voice_rendering import build_tts_request as build_tts_request
from .voice_rendering import normalize_synthesis_text as normalize_synthesis_text


_PORT_ACTIVE_WEIGHTS: Dict[str, Tuple[str, str]] = {}


class GPTSoVITSError(RuntimeError):
    """语音后端配置、启动或推理错误。"""


class _CudaContextError(GPTSoVITSError):
    pass


def extract_text_segments(message: Dict[str, Any]) -> str:
    """只提取出站消息顶层 TextComponent，避免朗读引用正文。"""
    raw_message = message.get("raw_message")
    if not isinstance(raw_message, list):
        return ""
    parts: List[str] = []
    for comp in raw_message:
        if isinstance(comp, dict) and str(comp.get("type") or "").lower() == "text":
            data = comp.get("data")
            if isinstance(data, str):
                parts.append(data)
    return "".join(parts).strip()


def validate_wav_bytes(audio_bytes: bytes, max_audio_bytes: int) -> Tuple[int, int, int]:
    """校验返回音频为未压缩且帧数完整的 PCM WAV。"""
    try:
        info = inspect_pcm_wav(audio_bytes, max_audio_bytes, "TTS 输出")
    except SoXPostprocessError as exc:
        raise GPTSoVITSError(str(exc)) from exc
    return info.channels, info.sample_rate, info.frame_count


async def read_limited_stream(stream: Any, max_bytes: int) -> bytes:
    payload = bytearray()
    async for chunk in stream.iter_chunked(64 * 1024):
        if len(payload) + len(chunk) > max_bytes:
            raise GPTSoVITSError(f"WAV 体积超过上限 {max_bytes} 字节")
        payload.extend(chunk)
    return bytes(payload)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_file(path_value: str | Path, label: str, expected_sha256: str = "", expected_bytes: int = 0) -> Path:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise GPTSoVITSError(f"{label}不存在或不是文件: {path}")
    if expected_bytes > 0:
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise GPTSoVITSError(f"{label}大小不匹配: expected={expected_bytes}, actual={actual_bytes}, path={path}")
    normalized_hash = expected_sha256.strip().lower()
    if normalized_hash and _file_sha256(path) != normalized_hash:
        raise GPTSoVITSError(f"{label} SHA-256 不匹配: expected={normalized_hash}, path={path}")
    return path


def validate_assets(provider: ProviderConfig, bundle: VoiceBundle, verify_hashes: bool) -> Dict[str, Path]:
    """启动或推理前在工作线程校验模型权重与参考音频完整性。"""
    if provider.bind_host not in {"127.0.0.1", "localhost", "::1"}:
        raise GPTSoVITSError("TTS API 只能绑定本机回环地址")
    assets: Dict[str, Path] = {}
    if bundle.engine_name == "gpt-sovits":
        if provider.manage_process:
            repo = Path(provider.repository_path).expanduser().resolve()
            if not repo.is_dir():
                raise GPTSoVITSError(f"GPT-SoVITS 仓库不存在: {repo}")
            bert = Path(provider.bert_base_path).expanduser().resolve()
            hubert = Path(provider.cnhuhbert_base_path).expanduser().resolve()
            if not bert.is_dir() or not hubert.is_dir():
                raise GPTSoVITSError("BERT 或 HuBERT 预训练目录不存在")
            assets["repository"] = repo
            assets["python"] = _validate_file(provider.python_path, "GPT-SoVITS Python")
            assets["api_script"] = _validate_file(provider.api_script, "GPT-SoVITS api_v2.py")
            assets["bert"] = bert
            assets["hubert"] = hubert
        model = bundle.model
        if model.gpt_path is None or model.sovits_path is None:
            raise GPTSoVITSError("GPT-SoVITS 语音包缺少权重路径")
        assets["gpt"] = _validate_file(
            model.gpt_path, "GPT 权重", model.gpt_sha256 if verify_hashes else "", model.gpt_bytes
        )
        assets["sovits"] = _validate_file(
            model.sovits_path, "SoVITS 权重", model.sovits_sha256 if verify_hashes else "", model.sovits_bytes
        )

    for profile_name, ref in bundle.profiles.items():
        assets[f"reference:{profile_name}"] = _validate_file(
            ref.audio_path,
            f"参考音频 profile={profile_name}",
            ref.audio_sha256 if verify_hashes else "",
            ref.audio_bytes,
        )
    return assets


class GPTSoVITSService:
    """管理本机 TTS 服务进程并提供串行安全的多后端 WAV 合成。"""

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
        self.last_rendering_plan: Optional[RenderingPlan] = None

    @property
    def base_url(self) -> str:
        host = "[::1]" if self.provider.bind_host == "::1" else self.provider.bind_host
        return f"http://{host}:{self.provider.port}"

    @property
    def owns_process(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def _get_session(self) -> ClientSession:
        if self._session is None or self._session.closed:
            self._session = ClientSession()
        return self._session

    async def probe_ready(self) -> bool:
        session = await self._get_session()
        timeout = ClientTimeout(total=self.provider.health_timeout_seconds)
        try:
            async with session.get(f"{self.base_url}/openapi.json", timeout=timeout) as response:
                if response.status != 200:
                    return False
                payload = await response.json(content_type=None)
        except (ClientError, TimeoutError, ValueError):
            return False
        paths = payload.get("paths", {}) if isinstance(payload, dict) else {}
        return any(ep in paths for ep in ("/tts", "/synthesize"))

    async def ensure_ready(self) -> None:
        async with self._startup_lock:
            if self._assets is None:
                self._assets = await asyncio.to_thread(
                    validate_assets, self.provider, self.bundle, self.verify_hashes
                )
            if await self.probe_ready():
                if self.owns_process:
                    return
                if not self.provider.reuse_existing_service:
                    raise GPTSoVITSError(
                        f"{self.base_url} 已存在 TTS 服务，但 reuse_existing_service=false"
                    )
                if self.bundle.engine_name == "gpt-sovits":
                    desired = (str(self._assets["gpt"]), str(self._assets["sovits"]))
                    if _PORT_ACTIVE_WEIGHTS.get(self.base_url) != desired:
                        await self._configure_reused_service()
                        _PORT_ACTIVE_WEIGHTS[self.base_url] = desired
                return

            _PORT_ACTIVE_WEIGHTS.pop(self.base_url, None)
            if not self.provider.manage_process or self.bundle.engine_name != "gpt-sovits":
                raise GPTSoVITSError(f"TTS 服务未就绪且不由插件托管启动: {self.base_url}")

            if self._process is not None and self._process.returncode is not None:
                self._process = None
                self._close_process_log()
            if not self.owns_process:
                await self._start_process()
            try:
                await self._wait_until_ready()
            except BaseException:
                # NOTE: 启动超时或外层取消时立即回收刚拉起的子进程，防止遗留无主 CUDA 进程。
                await self._stop_owned_process()
                raise

    def _prepare_launch_files(self) -> Tuple[Path, Path]:
        if self._assets is None:
            raise GPTSoVITSError("模型资产尚未验证")
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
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
        return config_path, self.data_dir / "gpt-sovits-api.log"

    async def _start_process(self) -> None:
        if self._assets is None:
            raise GPTSoVITSError("模型资产尚未验证")
        runtime_config, log_path = await asyncio.to_thread(self._prepare_launch_files)
        self._process_log = await asyncio.to_thread(log_path.open, "ab", 0)
        command = [
            str(self._assets["python"]),
            str(self._assets["api_script"]),
            "-a", self.provider.bind_host,
            "-p", str(self.provider.port),
            "-c", str(runtime_config),
        ]
        kwargs: Dict[str, Any] = {
            "cwd": str(self._assets["repository"]),
            "env": {**os.environ, "PYTHONUTF8": "1"},
            "stderr": asyncio.subprocess.STDOUT,
            "stdout": self._process_log,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            self._process = await asyncio.create_subprocess_exec(*command, **kwargs)
        except Exception:
            self._close_process_log()
            raise
        self.logger.info("已启动专用 GPT-SoVITS API: pid=%s url=%s", self._process.pid, self.base_url)

    async def _wait_until_ready(self) -> None:
        deadline = monotonic() + self.provider.startup_timeout_seconds
        while monotonic() < deadline:
            if self._process is not None and self._process.returncode is not None:
                code = self._process.returncode
                self._process = None
                self._close_process_log()
                raise GPTSoVITSError(f"GPT-SoVITS API 启动失败，退出码 {code}")
            if await self.probe_ready():
                if self._assets and "gpt" in self._assets and "sovits" in self._assets:
                    _PORT_ACTIVE_WEIGHTS[self.base_url] = (str(self._assets["gpt"]), str(self._assets["sovits"]))
                return
            await asyncio.sleep(0.5)
        raise GPTSoVITSError(f"GPT-SoVITS API 在 {self.provider.startup_timeout_seconds:.1f}s 内未就绪")

    async def _configure_reused_service(self) -> None:
        if self._assets is None:
            raise GPTSoVITSError("模型资产尚未验证")
        session = await self._get_session()
        timeout = ClientTimeout(total=self.provider.request_timeout_seconds)
        for endpoint, key in (("set_sovits_weights", "sovits"), ("set_gpt_weights", "gpt")):
            async with session.get(
                f"{self.base_url}/{endpoint}",
                params={"weights_path": str(self._assets[key])},
                timeout=timeout,
            ) as response:
                if response.status != 200:
                    body = (await response.text())[:500]
                    raise GPTSoVITSError(f"复用服务切换权重失败: {endpoint} HTTP {response.status}: {body}")

    async def synthesize(
        self,
        text: str,
        max_audio_bytes: int,
        profile_name: str,
        scene: str = "speech",
        *,
        pace: float = 1.0,
        emotion_vector: Optional[Tuple[float, ...]] = None,
        instruct_text: str = "",
    ) -> bytes:
        """串行调用 TTS 端点并在工作线程完成 WAV 校验与可选 SoX 母带。"""
        reference = self.bundle.require_profile(profile_name)
        mastering_scene = scene if self.postprocess.profile_override == "auto" else self.postprocess.profile_override
        plan = build_rendering_plan(
            text,
            self.bundle,
            self.inference,
            profile_name,
            scene,
            sox_scene=mastering_scene if self._postprocessor is not None else None,
            sox_bits=self.postprocess.output_bits if self._postprocessor is not None else None,
            pace=pace,
            emotion_vector=emotion_vector,
            instruct_text=instruct_text,
        )
        request_payload = plan.request()

        async with self._inference_lock:
            self.last_rendering_plan = None
            await self.ensure_ready()
            session = await self._get_session()
            timeout = ClientTimeout(total=self.provider.request_timeout_seconds)
            audio_bytes = b""
            for attempt in range(2):
                try:
                    async with session.post(f"{self.base_url}/tts", json=request_payload, timeout=timeout) as response:
                        if response.status != 200:
                            body = (await response.content.read(4096)).decode("utf-8", errors="replace")
                            is_cuda = any(
                                m in body.lower()
                                for m in (
                                    "cuda error: unknown error",
                                    "cuda error: device-side assert triggered",
                                    "cuda error: an illegal memory access was encountered",
                                )
                            )
                            raise (_CudaContextError if is_cuda else GPTSoVITSError)(
                                f"TTS /tts HTTP {response.status}: {body}"
                            )
                        ctype = response.headers.get("Content-Type", "").lower()
                        if "audio" not in ctype and "wav" not in ctype:
                            raise GPTSoVITSError(f"TTS /tts 返回了意外 Content-Type: {ctype or '缺失'}")
                        audio_bytes = await read_limited_stream(response.content, max_audio_bytes)
                except _CudaContextError:
                    if attempt or not self.owns_process:
                        raise
                    self.logger.exception("CUDA 上下文失效，重建自有进程并重试一次")
                    await self.restart()
                    continue
                except (ClientError, TimeoutError) as exc:
                    raise GPTSoVITSError(f"TTS /tts 请求失败: {exc}") from exc
                break

            if self._postprocessor is not None:
                audio_bytes = await self._postprocessor.process(audio_bytes, mastering_scene, max_audio_bytes)
                channels, sample_rate, frame_count = await asyncio.to_thread(
                    validate_wav_bytes, audio_bytes, max_audio_bytes
                )
            else:
                channels, sample_rate, frame_count = await asyncio.to_thread(
                    validate_wav_bytes, audio_bytes, max_audio_bytes
                )

            self.logger.info(
                "TTS 合成完成: engine=%s profile=%s scene=%s sox=%s bytes=%s sample_rate=%s frames=%s",
                self.bundle.engine_name,
                reference.name,
                scene,
                self._postprocessor is not None,
                len(audio_bytes),
                sample_rate,
                frame_count,
            )
            self.last_rendering_plan = plan
            return audio_bytes

    async def restart(self) -> None:
        async with self._startup_lock:
            _PORT_ACTIVE_WEIGHTS.pop(self.base_url, None)
            if self.owns_process:
                await self._stop_owned_process()
        await self.ensure_ready()

    async def close(self) -> None:
        await self._stop_owned_process()
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _stop_owned_process(self) -> None:
        process = self._process
        _PORT_ACTIVE_WEIGHTS.pop(self.base_url, None)
        if process is None:
            self._close_process_log()
            return
        cleanup = asyncio.create_task(self._terminate_owned_process(process))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            with suppress(Exception):
                await cleanup
            raise
        finally:
            if process.returncode is not None and self._process is process:
                self._process = None
                self._close_process_log()

    async def _terminate_owned_process(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is None and os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill.exe", "/PID", str(process.pid), "/T", "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            code = await asyncio.wait_for(killer.wait(), 2.0)
            # NOTE: 子进程若在 taskkill 执行瞬间已自行退出，taskkill 返回 128，等待 returncode 刷新即可。
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), 1.0)
            if code not in {0, 128} and process.returncode is None:
                raise GPTSoVITSError(f"GPT-SoVITS 进程树回收失败: pid={process.pid} exit_code={code}")
        elif process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 2.0)
            except TimeoutError:
                if process.returncode is None:
                    process.kill()
                    await asyncio.wait_for(process.wait(), 1.0)

    def _close_process_log(self) -> None:
        if self._process_log is not None:
            with suppress(OSError):
                self._process_log.close()
        self._process_log = None
