"""GPT-SoVITS 请求、文本提取与 WAV 校验测试。"""

from io import BytesIO
from typing import Any, AsyncIterator, Dict, List

import wave

import pytest


def _make_wav() -> bytes:
    """生成最小有效的单声道 PCM16 WAV。"""

    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(32000)
        wav_file.writeframes(b"\x00\x00" * 320)
    return output.getvalue()


class ChunkedStream:
    """模拟 aiohttp 分多次到达的响应体。"""

    def __init__(self, chunks: List[bytes]) -> None:
        self.chunks = chunks

    async def iter_chunked(self, chunk_size: int) -> AsyncIterator[bytes]:
        """保留测试指定的网络分块，并遵守最大块尺寸。"""

        for source_chunk in self.chunks:
            for offset in range(0, len(source_chunk), chunk_size):
                yield source_chunk[offset : offset + chunk_size]


def test_extract_text_ignores_quoted_processed_plain_text(plugin_module: Any) -> None:
    """只朗读当前 TextComponent，不朗读 processed_plain_text 中的引用正文。"""

    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    message: Dict[str, Any] = {
        "processed_plain_text": "被引用的长正文\n德蕾琪娜自己的回答",
        "raw_message": [
            {"type": "reply", "data": {"target_message_content": "被引用的长正文"}},
            {"type": "text", "data": "德蕾琪娜自己的回答"},
        ],
    }

    assert service_module.extract_text_segments(message) == "德蕾琪娜自己的回答"


def test_tts_request_uses_selected_evaluation_parameters(plugin_module: Any) -> None:
    """评测里的 pace 必须映射为 API 的 speed_factor。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()

    request = service_module.build_tts_request("测试语音", config.reference, config.inference)

    assert request["text_lang"] == "zh"
    assert request["text_split_method"] == "cut0"
    assert request["top_k"] == 20
    assert request["top_p"] == pytest.approx(0.96)
    assert request["speed_factor"] == pytest.approx(1.04)
    assert request["seed"] == 2333
    assert request["split_bucket"] is False
    assert "pace" not in request


def test_validate_wav_bytes_accepts_real_pcm_wav(plugin_module: Any) -> None:
    """有效 WAV 会返回通道数、采样率和帧数。"""

    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])

    assert service_module.validate_wav_bytes(_make_wav(), 1_000_000) == (1, 32000, 320)


def test_validate_wav_bytes_rejects_truncated_frame_data(plugin_module: Any) -> None:
    """RIFF 头声称的采样帧未完整返回时必须失败。"""

    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])

    with pytest.raises(service_module.GPTSoVITSError, match="被截断"):
        service_module.validate_wav_bytes(_make_wav()[:-10], 1_000_000)


@pytest.mark.asyncio
async def test_read_limited_stream_reads_all_network_chunks(plugin_module: Any) -> None:
    """HTTP 响应分多次到达时仍必须读到 EOF。"""

    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    audio = _make_wav()

    result = await service_module.read_limited_stream(
        ChunkedStream([audio[:31], audio[31:177], audio[177:]]),
        1_000_000,
    )

    assert result == audio


@pytest.mark.asyncio
async def test_read_limited_stream_rejects_oversized_response(plugin_module: Any) -> None:
    """分块累计超过配置上限后应立即失败。"""

    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])

    with pytest.raises(service_module.GPTSoVITSError, match="超过上限"):
        await service_module.read_limited_stream(ChunkedStream([b"1234", b"5678"]), 7)


@pytest.mark.parametrize("audio", [b"", b"not-a-wave", b"RIFF" + b"\x00" * 64])
def test_validate_wav_bytes_rejects_invalid_payload(plugin_module: Any, audio: bytes) -> None:
    """空响应、非 WAV 和损坏 WAV 必须显式失败。"""

    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])

    with pytest.raises(service_module.GPTSoVITSError):
        service_module.validate_wav_bytes(audio, 1_000_000)


def test_runtime_config_pins_exact_model_paths(plugin_module: Any, tmp_path: Any) -> None:
    """独占 API 配置必须使用 custom 段固定 GPT 与 SoVITS 权重。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    service = service_module.GPTSoVITSService(
        config.provider,
        config.model,
        config.reference,
        config.inference,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
    )
    fake_paths = {
        name: tmp_path / name
        for name in ["repository", "python", "api_script", "gpt", "sovits", "reference", "bert", "hubert"]
    }
    service._assets = fake_paths

    config_path = service._write_runtime_config()
    payload = __import__("json").loads(config_path.read_text(encoding="utf-8"))

    assert payload["custom"]["version"] == "v2ProPlus"
    assert payload["custom"]["t2s_weights_path"] == fake_paths["gpt"].as_posix()
    assert payload["custom"]["vits_weights_path"] == fake_paths["sovits"].as_posix()
    assert payload["custom"]["device"] == "cuda"


@pytest.mark.asyncio
async def test_reused_service_configures_weights_only_once(plugin_module: Any, tmp_path: Any) -> None:
    """共享 API 的权重只在首次接管时固定，不应每条语音重载模型。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    config.provider.reuse_existing_service = True
    service = service_module.GPTSoVITSService(
        config.provider,
        config.model,
        config.reference,
        config.inference,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
    )
    service._assets = {
        name: tmp_path / name
        for name in ["repository", "python", "api_script", "gpt", "sovits", "reference", "bert", "hubert"]
    }
    configure_calls = 0

    async def ready() -> bool:
        return True

    async def configure() -> None:
        nonlocal configure_calls
        configure_calls += 1

    service.probe_ready = ready
    service._configure_reused_service = configure

    await service.ensure_ready()
    await service.ensure_ready()

    assert configure_calls == 1
