"""SoX allowlist 后处理模块测试。"""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import asyncio
import logging
import struct
import wave

import pytest


def _make_wav(
    samples: list[int] | None = None,
    *,
    sample_rate: int = 32000,
    channels: int = 1,
) -> bytes:
    values = samples if samples is not None else [0] * 320
    frame_bytes = b"".join(value.to_bytes(2, "little", signed=True) for value in values)
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(frame_bytes)
    return output.getvalue()


def _make_float_wav_with_nan() -> bytes:
    """构造标准库 wave 会拒绝的 IEEE-float NaN WAV。"""

    frame_bytes = struct.pack("<f", float("nan"))
    format_chunk = struct.pack("<HHIIHH", 3, 1, 32000, 128000, 4, 32)
    riff_payload = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(format_chunk))
        + format_chunk
        + b"data"
        + struct.pack("<I", len(frame_bytes))
        + frame_bytes
    )
    return b"RIFF" + struct.pack("<I", len(riff_payload)) + riff_payload


class _FakeProcess:
    def __init__(
        self,
        source: Path,
        output: Path,
        transform: Callable[[bytes], bytes],
        *,
        returncode: int = 0,
        stderr: bytes = b"",
    ) -> None:
        self.source = source
        self.output = output
        self.transform = transform
        self.returncode: int | None = None
        self.final_returncode = returncode
        self.stderr = stderr
        self.terminated = False
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        self.output.write_bytes(self.transform(self.source.read_bytes()))
        self.returncode = self.final_returncode
        return b"", self.stderr

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = self.final_returncode
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def _processor(postprocess_module: Any, tmp_path: Path, *, output_bits: int = 16) -> Any:
    binary = tmp_path / "sox_ng.exe"
    binary.write_bytes(b"binary")
    config = SimpleNamespace(binary=str(binary), output_bits=output_bits)
    return postprocess_module.SoXPostprocessor(
        config,
        tmp_path / "runtime",
        logging.getLogger("test.voice_postprocess"),
    )


def _install_fake_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    postprocess_module: Any,
    captured: dict[str, Any],
    transform: Callable[[bytes], bytes] = lambda value: value,
    *,
    returncode: int = 0,
    stderr: bytes = b"",
) -> None:
    async def create_subprocess_exec(*args: str, **kwargs: Any) -> _FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        bit_index = args.index("-b")
        source = Path(args[4])
        output = Path(args[bit_index + 2])
        captured["temporary_root"] = source.parent
        process = _FakeProcess(
            source,
            output,
            transform,
            returncode=returncode,
            stderr=stderr,
        )
        captured["process"] = process
        return process

    monkeypatch.setattr(postprocess_module.asyncio, "create_subprocess_exec", create_subprocess_exec)


def test_sox_effect_allowlist_matches_pipeline(plugin_module: Any, tmp_path: Path) -> None:
    postprocess_module = __import__(
        f"{plugin_module.__name__}.voice_postprocess",
        fromlist=["voice_postprocess"],
    )
    processor = _processor(postprocess_module, tmp_path)

    assert processor.effects("speech") == ("gain", "-h", "gain", "-n", "-3", "dither")
    assert processor.effects("singing") == (
        "gain",
        "-h",
        "highpass",
        "30",
        "0.707q",
        "gain",
        "-n",
        "-4",
        "dither",
    )
    assert processor.effects("audiobook")[-15:] == (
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
        "dither",
    )
    assert processor.effects("asmr") == ("gain", "-h", "gain", "-n", "-6", "dither")
    assert processor.effects("stage")[-11:] == (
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
        "dither",
    )
    assert "dither" not in _processor(postprocess_module, tmp_path, output_bits=24).effects("speech")


@pytest.mark.asyncio
async def test_process_is_async_shell_free_and_cleans_temporary_files(
    plugin_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    postprocess_module = __import__(
        f"{plugin_module.__name__}.voice_postprocess",
        fromlist=["voice_postprocess"],
    )
    captured: dict[str, Any] = {}
    _install_fake_subprocess(monkeypatch, postprocess_module, captured)
    processor = _processor(postprocess_module, tmp_path)
    source = _make_wav()

    result = await processor.process(source, "speech", 1_000_000)

    assert result == source
    assert captured["args"][0] == str(processor.binary)
    assert captured["args"][-6:] == ("gain", "-h", "gain", "-n", "-3", "dither")
    assert "shell" not in captured["kwargs"]
    assert captured["temporary_root"].exists() is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transform", "expected_error"),
    [
        (lambda _value: _make_wav([-32768] + [0] * 319), "削波"),
        (lambda _value: _make_wav(sample_rate=44100), "采样率"),
        (lambda _value: _make_wav([0] * 640, channels=2), "声道数"),
        (lambda _value: _make_wav([0] * 1000), "音频时长"),
        (lambda _value: _make_float_wav_with_nan(), "PCM"),
        (lambda _value: b"not-a-wave", "有效 WAV"),
    ],
)
async def test_process_rejects_invalid_mastered_output(
    plugin_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transform: Callable[[bytes], bytes],
    expected_error: str,
) -> None:
    postprocess_module = __import__(
        f"{plugin_module.__name__}.voice_postprocess",
        fromlist=["voice_postprocess"],
    )
    captured: dict[str, Any] = {}
    _install_fake_subprocess(monkeypatch, postprocess_module, captured, transform)
    processor = _processor(postprocess_module, tmp_path)

    with pytest.raises(postprocess_module.SoXPostprocessError, match=expected_error):
        await processor.process(_make_wav(), "asmr", 1_000_000)

    assert captured["temporary_root"].exists() is False


@pytest.mark.asyncio
async def test_process_rejects_sox_warning_and_oversized_output(
    plugin_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    postprocess_module = __import__(
        f"{plugin_module.__name__}.voice_postprocess",
        fromlist=["voice_postprocess"],
    )
    captured: dict[str, Any] = {}
    _install_fake_subprocess(
        monkeypatch,
        postprocess_module,
        captured,
        stderr=b"sox WARN gain: gain clipped 4 samples",
    )
    processor = _processor(postprocess_module, tmp_path)

    with pytest.raises(postprocess_module.SoXPostprocessError, match="采样削波"):
        await processor.process(_make_wav(), "speech", 1_000_000)

    _install_fake_subprocess(
        monkeypatch,
        postprocess_module,
        captured,
        transform=lambda value: value + b"0" * 10_000,
    )
    with pytest.raises(postprocess_module.SoXPostprocessError, match="超过上限"):
        await processor.process(_make_wav(), "speech", 1_000)


@pytest.mark.asyncio
async def test_process_rejects_nonzero_sox_exit(
    plugin_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    postprocess_module = __import__(
        f"{plugin_module.__name__}.voice_postprocess",
        fromlist=["voice_postprocess"],
    )
    captured: dict[str, Any] = {}
    _install_fake_subprocess(
        monkeypatch,
        postprocess_module,
        captured,
        returncode=2,
        stderr=b"invalid effect",
    )
    processor = _processor(postprocess_module, tmp_path)

    with pytest.raises(postprocess_module.SoXPostprocessError, match="invalid effect"):
        await processor.process(_make_wav(), "speech", 1_000_000)

    assert captured["temporary_root"].exists() is False


@pytest.mark.asyncio
async def test_process_cancellation_terminates_sox_and_cleans_files(
    plugin_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    postprocess_module = __import__(
        f"{plugin_module.__name__}.voice_postprocess",
        fromlist=["voice_postprocess"],
    )
    started = asyncio.Event()
    captured: dict[str, Any] = {}

    class WaitingProcess(_FakeProcess):
        async def communicate(self) -> tuple[bytes, bytes]:
            started.set()
            await asyncio.Future()
            raise AssertionError("unreachable")

    async def create_subprocess_exec(*args: str, **_kwargs: Any) -> WaitingProcess:
        source = Path(args[4])
        output = Path(args[args.index("-b") + 2])
        process = WaitingProcess(source, output, lambda value: value)
        captured["process"] = process
        captured["temporary_root"] = source.parent
        return process

    monkeypatch.setattr(postprocess_module.asyncio, "create_subprocess_exec", create_subprocess_exec)
    processor = _processor(postprocess_module, tmp_path)
    task = asyncio.create_task(processor.process(_make_wav(), "stage", 1_000_000))
    await started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert captured["process"].terminated is True
    assert captured["temporary_root"].exists() is False
