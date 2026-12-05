"""使用固定 SoX allowlist 做音频母带与 QQ Silk 窄带防截尾补偿（全阻塞工作下沉线程）。"""

from array import array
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
import sys
import tempfile
import wave

from .voice_scenes import SceneName, scene_profile


TAIL_PAD_SECONDS = 0.15


class SoXPostprocessError(RuntimeError):
    """SoX 配置、执行或输出完整性校验失败。"""


class SoXConfig(Protocol):
    binary: str
    output_bits: int


@dataclass(frozen=True, slots=True)
class WavInfo:
    channels: int
    sample_rate: int
    sample_width: int
    frame_count: int
    peak: float


# NOTE: QQ Silk 窄带转码会削弱高频并吞掉末尾约 100ms 尾音，故补充 85Hz 高通、存在感提亮与 150ms 末尾静音垫片。
_SOX_EFFECTS: dict[SceneName, tuple[str, ...]] = {
    SceneName.SPEECH: (
        "highpass", "85", "0.707q",
        "equalizer", "3200", "1.0q", "0.8",
        "gain", "-n", "-3",
        "pad", "0", f"{TAIL_PAD_SECONDS:.2f}",
    ),
    SceneName.SINGING: (
        "highpass", "30", "0.707q",
        "gain", "-n", "-4",
        "pad", "0", f"{TAIL_PAD_SECONDS:.2f}",
    ),
    SceneName.AUDIOBOOK: (
        "highpass", "65", "0.707q",
        "equalizer", "180", "0.8q", "0.5",
        "equalizer", "6500", "1.1q", "-0.5",
        "gain", "-n", "-3.5",
        "pad", "0", f"{TAIL_PAD_SECONDS:.2f}",
    ),
    SceneName.ASMR: (
        "highpass", "60", "0.707q",
        "gain", "-n", "-6",
        "pad", "0", f"{TAIL_PAD_SECONDS:.2f}",
    ),
    SceneName.STAGE: (
        "highpass", "85", "0.707q",
        "equalizer", "2800", "1.0q", "0.8",
        "gain", "-n", "-2.5",
        "pad", "0", f"{TAIL_PAD_SECONDS:.2f}",
    ),
}

_CLIPPED_SAMPLES = re.compile(r"(?:(\d+)\s+samples?\s+clipped|clipped\s+(\d+)\s+samples?)", flags=re.IGNORECASE)


class SoXPostprocessor:
    """隐藏临时文件、子进程与 WAV 复验，确保不阻塞异步事件循环。"""

    def __init__(self, config: SoXConfig, runtime_dir: Path, logger: logging.Logger) -> None:
        self.binary = _resolve_executable(config.binary)
        if config.output_bits not in {16, 24}:
            raise SoXPostprocessError("SoX output_bits 必须是 16 或 24")
        self.output_bits = config.output_bits
        self.runtime_dir = runtime_dir.expanduser().resolve()
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def effects(self, scene: SceneName | str) -> tuple[str, ...]:
        name = scene_profile(scene).name
        effects = ("gain", "-h", *_SOX_EFFECTS[name])
        return (*effects, "dither") if self.output_bits == 16 else effects

    async def process(self, audio_bytes: bytes, scene: SceneName | str, max_audio_bytes: int) -> bytes:
        """异步运行 SoX 母带与静音补偿，并在工作线程内完成 WAV 结构与峰值校验。"""
        if max_audio_bytes <= 44:
            raise SoXPostprocessError("max_audio_bytes 必须大于 WAV 头长度")
        name = scene_profile(scene).name
        source_info = await asyncio.to_thread(inspect_pcm_wav, audio_bytes, max_audio_bytes, "SoX 输入")
        temp_dir = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="voice-sox-", dir=self.runtime_dir))
        try:
            source = temp_dir / "source.wav"
            output = temp_dir / "mastered.wav"
            await asyncio.to_thread(source.write_bytes, audio_bytes)

            command = [
                str(self.binary), "-R", "-D", "-V1", str(source),
                "-b", str(self.output_bits), str(output), *self.effects(name),
            ]
            kwargs: dict[str, Any] = {"stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            try:
                process = await asyncio.create_subprocess_exec(*command, **kwargs)
            except OSError as exc:
                raise SoXPostprocessError(f"无法启动 SoX: {self.binary}: {exc}") from exc

            try:
                stdout, stderr = await process.communicate()
            except asyncio.CancelledError:
                await _stop_process(process)
                raise

            return_code = process.returncode if process.returncode is not None else await process.wait()
            diagnostics = "\n".join(p.decode("utf-8", errors="replace") for p in (stdout, stderr) if p)
            if return_code != 0:
                raise SoXPostprocessError(f"SoX 母带处理失败 ({return_code}): {diagnostics[-4000:]}")
            if any(int(a or b) > 0 for a, b in _CLIPPED_SAMPLES.findall(diagnostics)):
                raise SoXPostprocessError(f"SoX 报告采样削波: {diagnostics[-4000:]}")

            mastered, output_info = await asyncio.to_thread(
                _read_and_validate_output, output, source_info, self.output_bits, max_audio_bytes
            )
            self.logger.info(
                "SoX 母带处理完成: scene=%s bytes=%s sample_rate=%s frames=%s",
                name.value, len(mastered), output_info.sample_rate, output_info.frame_count,
            )
            return mastered
        finally:
            await asyncio.to_thread(shutil.rmtree, temp_dir, True)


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
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 2.0)
    except TimeoutError:
        if process.returncode is None:
            process.kill()
        await asyncio.wait_for(process.wait(), 1.0)


def _read_and_validate_output(
    path: Path, source: WavInfo, output_bits: int, max_audio_bytes: int
) -> tuple[bytes, WavInfo]:
    if not path.is_file() or path.stat().st_size <= 44:
        raise SoXPostprocessError("SoX 未生成有效 WAV")
    size = path.stat().st_size
    if size > max_audio_bytes:
        raise SoXPostprocessError(f"SoX 输出体积 {size} 字节，超过上限 {max_audio_bytes} 字节")
    mastered = path.read_bytes()
    output = inspect_pcm_wav(mastered, max_audio_bytes, "SoX 输出", compute_peak=True)
    if output.sample_width != output_bits // 8:
        raise SoXPostprocessError(f"SoX 输出位深错误: expected={output_bits}, actual={output.sample_width * 8}")
    if output.sample_rate != source.sample_rate or output.channels != source.channels:
        raise SoXPostprocessError("SoX 改变了采样率或声道数")
    expected_frames = source.frame_count + round(source.sample_rate * TAIL_PAD_SECONDS)
    tolerance = max(2, round(source.sample_rate * 0.02))
    if abs(output.frame_count - expected_frames) > tolerance:
        raise SoXPostprocessError(
            f"SoX 输出帧数异常: expected≈{expected_frames}, actual={output.frame_count} (source={source.frame_count})"
        )
    if output.peak >= 1.0:
        raise SoXPostprocessError(f"SoX 输出发生削波: peak={output.peak:.6f}")
    return mastered, output


def inspect_pcm_wav(
    payload: bytes, max_audio_bytes: int, label: str = "WAV", *, compute_peak: bool = False
) -> WavInfo:
    """校验未压缩 PCM WAV 完整性；仅在需要母带防削波审计时计算采样峰值。"""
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
    peak = _fast_pcm_peak(frame_bytes, sample_width) if compute_peak else 0.0
    return WavInfo(channels, sample_rate, sample_width, frame_count, peak)


def _fast_pcm_peak(frame_bytes: bytes, sample_width: int) -> float:
    """利用 C 层 array 快速计算 16/32-bit 峰值，24-bit 回退步进读取（始终在工作线程调用）。"""
    if not frame_bytes:
        return 0.0
    if sample_width == 1:
        return max(abs(b - 128) for b in frame_bytes) / 128.0
    if sample_width == 2 and sys.byteorder == "little":
        samples = array("h")
        samples.frombytes(frame_bytes)
        peak = max(abs(min(samples)), abs(max(samples)))
        return peak / 32768.0
    if sample_width == 4 and sys.byteorder == "little":
        samples_i = array("i")
        samples_i.frombytes(frame_bytes)
        peak = max(abs(min(samples_i)), abs(max(samples_i)))
        return peak / float(1 << 31)
    peak = max(
        abs(int.from_bytes(frame_bytes[i : i + sample_width], "little", signed=True))
        for i in range(0, len(frame_bytes), sample_width)
    )
    return peak / float(1 << (sample_width * 8 - 1))
