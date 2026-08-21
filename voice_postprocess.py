"""使用固定 SoX allowlist 对 GPT-SoVITS WAV 做最终母带处理。"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

import asyncio
import logging
import os
import re
import shutil
import subprocess
import tempfile
import wave

from .voice_scenes import SceneName, scene_profile


class SoXPostprocessError(RuntimeError):
    """SoX 配置、执行或输出完整性校验失败。"""


class SoXConfig(Protocol):
    """SoX 后处理所需的最小配置接口。"""

    binary: str
    output_bits: int


@dataclass(frozen=True, slots=True)
class _WavInfo:
    channels: int
    sample_rate: int
    sample_width: int
    frame_count: int
    peak: float


_SOX_EFFECTS: dict[SceneName, tuple[str, ...]] = {
    SceneName.SPEECH: ("gain", "-n", "-3"),
    SceneName.SINGING: ("highpass", "30", "0.707q", "gain", "-n", "-4"),
    SceneName.AUDIOBOOK: (
        "highpass",
        "40",
        "0.707q",
        "equalizer",
        "180",
        "0.8q",
        "0.5",
        "equalizer",
        "6500",
        "1.1q",
        "-0.5",
        "gain",
        "-n",
        "-3.5",
    ),
    SceneName.ASMR: ("gain", "-n", "-6"),
    SceneName.STAGE: (
        "highpass",
        "65",
        "0.707q",
        "equalizer",
        "2800",
        "1.0q",
        "0.8",
        "gain",
        "-n",
        "-2.5",
    ),
}

_CLIPPED_SAMPLES = re.compile(
    r"(?:(\d+)\s+samples?\s+clipped|clipped\s+(\d+)\s+samples?)",
    flags=re.IGNORECASE,
)


class SoXPostprocessor:
    """隐藏临时文件、子进程和 WAV 复验，只暴露 bytes 到 bytes 的接口。"""

    def __init__(
        self,
        config: SoXConfig,
        runtime_dir: Path,
        logger: logging.Logger,
    ) -> None:
        self.binary = _resolve_executable(config.binary)
        if isinstance(config.output_bits, bool) or config.output_bits not in {16, 24}:
            raise SoXPostprocessError("SoX output_bits 必须是 16 或 24")
        self.output_bits = config.output_bits
        self.runtime_dir = runtime_dir.expanduser().resolve()
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def effects(self, scene: SceneName | str) -> tuple[str, ...]:
        """返回当前输出位深下的固定场景效果链。"""

        name = scene_profile(scene).name
        effects = ("gain", "-h", *_SOX_EFFECTS[name])
        return (*effects, "dither") if self.output_bits == 16 else effects

    async def process(
        self,
        audio_bytes: bytes,
        scene: SceneName | str,
        max_audio_bytes: int,
    ) -> bytes:
        """异步执行 SoX，并且只在全部复验通过后发布结果 bytes。"""

        if isinstance(max_audio_bytes, bool) or not isinstance(max_audio_bytes, int):
            raise SoXPostprocessError("max_audio_bytes 必须是整数")
        if max_audio_bytes <= 44:
            raise SoXPostprocessError("max_audio_bytes 必须大于 WAV 头长度")
        source_info = _inspect_pcm_wav(audio_bytes, max_audio_bytes, "SoX 输入")
        name = scene_profile(scene).name

        with tempfile.TemporaryDirectory(
            prefix="gpt-sovits-sox-",
            dir=self.runtime_dir,
        ) as temporary_dir:
            temporary_root = Path(temporary_dir)
            source = temporary_root / "source.wav"
            output = temporary_root / "mastered.wav"
            await asyncio.to_thread(source.write_bytes, audio_bytes)

            command = [
                str(self.binary),
                "-R",
                "-D",
                "-V1",
                str(source),
                "-b",
                str(self.output_bits),
                str(output),
                *self.effects(name),
            ]
            process_kwargs: dict[str, Any] = {
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
            }
            if os.name == "nt":
                process_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            try:
                process = await asyncio.create_subprocess_exec(*command, **process_kwargs)
            except OSError as exc:
                raise SoXPostprocessError(f"无法启动 SoX: {self.binary}: {exc}") from exc

            try:
                stdout, stderr = await process.communicate()
            except asyncio.CancelledError:
                cleanup_task = asyncio.create_task(_stop_process(process))
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    await cleanup_task
                except Exception:
                    self.logger.exception("取消 SoX 后处理时未能确认子进程退出")
                raise

            return_code = process.returncode
            if return_code is None:
                return_code = await process.wait()
            diagnostics = "\n".join(part.decode("utf-8", errors="replace") for part in (stdout, stderr) if part)
            if return_code != 0:
                raise SoXPostprocessError(f"SoX 母带处理失败 ({return_code}): {diagnostics[-4000:]}")
            clipped = [int(before or after) for before, after in _CLIPPED_SAMPLES.findall(diagnostics)]
            if any(value > 0 for value in clipped):
                raise SoXPostprocessError(f"SoX 报告采样削波: {diagnostics[-4000:]}")

            mastered = await asyncio.to_thread(
                _read_limited_file,
                output,
                max_audio_bytes,
            )
            output_info = _inspect_pcm_wav(mastered, max_audio_bytes, "SoX 输出")
            _validate_mastered_audio(source_info, output_info, self.output_bits)
            self.logger.info(
                "SoX 母带处理完成: scene=%s bytes=%s sample_rate=%s frames=%s",
                name.value,
                len(mastered),
                output_info.sample_rate,
                output_info.frame_count,
            )
            return mastered


def _resolve_executable(binary: str | Path) -> Path:
    value = str(binary).strip()
    if not value:
        raise SoXPostprocessError("SoX binary 不能为空")
    explicit = Path(value).expanduser()
    if explicit.is_absolute() or explicit.parent != Path("."):
        resolved = explicit.resolve()
        if not resolved.is_file():
            raise SoXPostprocessError(f"SoX binary 不存在: {resolved}")
        return resolved
    discovered = shutil.which(value)
    if not discovered:
        raise SoXPostprocessError(f"找不到 SoX binary={value!r}；请安装 SoX/SoX_ng 或配置绝对路径")
    return Path(discovered).resolve()


async def _stop_process(process: asyncio.subprocess.Process) -> None:
    """取消调用方时仍完成 terminate/kill 回收。"""

    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 2.0)
    except TimeoutError:
        if process.returncode is None:
            process.kill()
        await asyncio.wait_for(process.wait(), 1.0)


def _read_limited_file(path: Path, max_audio_bytes: int) -> bytes:
    if not path.is_file() or path.stat().st_size <= 44:
        raise SoXPostprocessError("SoX 未生成有效 WAV")
    size = path.stat().st_size
    if size > max_audio_bytes:
        raise SoXPostprocessError(f"SoX 输出体积 {size} 字节，超过上限 {max_audio_bytes} 字节")
    return path.read_bytes()


def _inspect_pcm_wav(payload: bytes, max_audio_bytes: int, label: str) -> _WavInfo:
    if not payload:
        raise SoXPostprocessError(f"{label}为空")
    if len(payload) > max_audio_bytes:
        raise SoXPostprocessError(f"{label}体积 {len(payload)} 字节，超过上限 {max_audio_bytes} 字节")
    if len(payload) < 44 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise SoXPostprocessError(f"{label}不是有效 RIFF/WAVE")
    try:
        with wave.open(BytesIO(payload), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            compression_type = wav_file.getcomptype()
            frame_bytes = wav_file.readframes(frame_count)
    except (EOFError, wave.Error) as exc:
        raise SoXPostprocessError(f"{label}必须为结构完整的 PCM WAV: {exc}") from exc
    if channels <= 0 or sample_rate <= 0 or frame_count <= 0:
        raise SoXPostprocessError(f"{label}不包含有效音频帧")
    if compression_type != "NONE" or sample_width not in {1, 2, 3, 4}:
        raise SoXPostprocessError(f"{label}必须为 8/16/24/32-bit 未压缩 PCM WAV")
    expected_size = channels * sample_width * frame_count
    if len(frame_bytes) != expected_size:
        raise SoXPostprocessError(f"{label}帧数据被截断: expected={expected_size}, actual={len(frame_bytes)}")
    return _WavInfo(
        channels=channels,
        sample_rate=sample_rate,
        sample_width=sample_width,
        frame_count=frame_count,
        peak=_pcm_peak(frame_bytes, sample_width),
    )


def _pcm_peak(frame_bytes: bytes, sample_width: int) -> float:
    """PCM 整数天然没有 NaN/Inf；同时计算归一化绝对峰值。"""

    if sample_width == 1:
        peak = max((abs(value - 128) for value in frame_bytes), default=0)
        return peak / 128.0
    peak = max(
        (
            abs(int.from_bytes(frame_bytes[offset : offset + sample_width], "little", signed=True))
            for offset in range(0, len(frame_bytes), sample_width)
        ),
        default=0,
    )
    return peak / float(1 << (sample_width * 8 - 1))


def _validate_mastered_audio(
    source: _WavInfo,
    output: _WavInfo,
    output_bits: int,
) -> None:
    if output.sample_width != output_bits // 8:
        raise SoXPostprocessError(f"SoX 输出位深错误: expected={output_bits}, actual={output.sample_width * 8}")
    if output.sample_rate != source.sample_rate:
        raise SoXPostprocessError(f"SoX 改变了采样率: {source.sample_rate} -> {output.sample_rate}")
    if output.channels != source.channels:
        raise SoXPostprocessError(f"SoX 改变了声道数: {source.channels} -> {output.channels}")
    tolerance = max(1, round(source.sample_rate * 0.01))
    if abs(output.frame_count - source.frame_count) > tolerance:
        raise SoXPostprocessError(f"SoX 改变了音频时长: {source.frame_count} -> {output.frame_count} frames")
    if output.peak >= 1.0:
        raise SoXPostprocessError(f"SoX 输出发生削波: peak={output.peak:.6f}")
