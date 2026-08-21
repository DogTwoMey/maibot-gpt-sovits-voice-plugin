"""GPT-SoVITS 请求、文本提取与 WAV 校验测试。"""

from dataclasses import replace
from io import BytesIO
from typing import Any, AsyncIterator, Dict, List

import asyncio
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


class FakeHTTPResponse:
    """提供 aiohttp async context manager 所需的最小成功响应。"""

    def __init__(self, audio: bytes) -> None:
        self.status = 200
        self.headers = {"Content-Type": "audio/wav"}
        self.content = ChunkedStream([audio[:31], audio[31:]])

    async def __aenter__(self) -> "FakeHTTPResponse":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None


class FakeHTTPSession:
    """记录 /tts JSON，并返回指定 WAV。"""

    def __init__(self, audio: bytes) -> None:
        self.audio = audio
        self.payload: Dict[str, Any] = {}

    def post(self, _url: str, *, json: Dict[str, Any], timeout: Any) -> FakeHTTPResponse:
        del timeout
        self.payload = json
        return FakeHTTPResponse(self.audio)


def _make_bundle(bundle_module: Any, tmp_path: Any) -> Any:
    """构造服务测试所需的最小语音包。"""

    reference = bundle_module.VoiceReference(
        name="neutral",
        description="默认",
        auto_enabled=True,
        audio_path=tmp_path / "reference.wav",
        audio_sha256="0" * 64,
        audio_bytes=1,
        prompt_text="参考文本",
        language="zh",
    )
    return bundle_module.VoiceBundle(
        bundle_id="test",
        display_name="test",
        manifest_path=tmp_path / "voice-bundle.json",
        model=bundle_module.VoiceModel(
            version="v2ProPlus",
            gpt_path=tmp_path / "gpt.ckpt",
            gpt_sha256="0" * 64,
            gpt_bytes=1,
            sovits_path=tmp_path / "sovits.pth",
            sovits_sha256="0" * 64,
            sovits_bytes=1,
        ),
        default_profile="neutral",
        profiles={"neutral": reference},
    )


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
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    reference = _make_bundle(bundle_module, __import__("pathlib").Path(".")).profiles["neutral"]

    request = service_module.build_tts_request("测试语音", reference, config.inference)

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
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    bundle = _make_bundle(bundle_module, tmp_path)
    service = service_module.GPTSoVITSService(
        config.provider,
        bundle,
        config.inference,
        True,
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


def test_strict_bundle_cannot_disable_asset_hash_verification(plugin_module: Any, tmp_path: Any) -> None:
    """strict v2 的审计身份依赖内容哈希，不能被 legacy 性能开关降级。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    strict_bundle = replace(
        _make_bundle(bundle_module, tmp_path),
        schema_version=2,
        strict_contract=True,
    )

    service = service_module.GPTSoVITSService(
        config.provider,
        strict_bundle,
        config.inference,
        False,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
    )

    assert service.verify_hashes is True


@pytest.mark.asyncio
async def test_synthesize_applies_profile_override_before_scene_transform(
    plugin_module: Any,
    tmp_path: Any,
) -> None:
    """训练评测的 profile 覆盖先应用，随后才执行 vdp-scene-v1 变换。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    bundle = replace(
        _make_bundle(bundle_module, tmp_path),
        rendering=bundle_module.VoiceRendering(
            scene_catalog="vdp-scene-v1",
            default_scene="speech",
            supported_scenes=("speech", "asmr"),
            scene_reference_profiles={},
            profile_sampling_overrides={
                "neutral": bundle_module.ProfileSamplingOverride(
                    top_k=40,
                    top_p=0.80,
                    temperature=0.70,
                    pace=1.04,
                )
            },
        ),
    )
    service = service_module.GPTSoVITSService(
        config.provider,
        bundle,
        config.inference,
        True,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
    )
    session = FakeHTTPSession(_make_wav())

    async def ensure_ready() -> None:
        return None

    async def get_session() -> FakeHTTPSession:
        return session

    service.ensure_ready = ensure_ready
    service._get_session = get_session

    result = await service.synthesize("轻声说", 1_000_000, "neutral", "asmr")

    assert result == _make_wav()
    assert session.payload["top_k"] == 36
    assert session.payload["top_p"] == pytest.approx(0.78)
    assert session.payload["temperature"] == pytest.approx(0.644)
    assert session.payload["speed_factor"] == pytest.approx(0.97)


@pytest.mark.asyncio
async def test_synthesize_runs_configured_sox_profile_after_tts(
    plugin_module: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SoX 位于 TTS 成功复验之后，profile_override 可用于诊断固定母带。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    calls: List[Dict[str, Any]] = []

    class FakeSoXPostprocessor:
        def __init__(self, config: Any, runtime_dir: Any, logger: Any) -> None:
            calls.append({"config": config, "runtime_dir": runtime_dir, "logger": logger})

        async def process(self, audio: bytes, scene: str, max_audio_bytes: int) -> bytes:
            calls.append({"audio": audio, "scene": scene, "max_audio_bytes": max_audio_bytes})
            return audio

    monkeypatch.setattr(service_module, "SoXPostprocessor", FakeSoXPostprocessor)
    config = config_module.GPTSoVITSVoicePluginConfig()
    config.postprocess.sox.enabled = True
    config.postprocess.sox.profile_override = "stage"
    service = service_module.GPTSoVITSService(
        config.provider,
        _make_bundle(bundle_module, tmp_path),
        config.inference,
        True,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
        config.postprocess.sox,
    )
    session = FakeHTTPSession(_make_wav())

    async def ensure_ready() -> None:
        return None

    async def get_session() -> FakeHTTPSession:
        return session

    service.ensure_ready = ensure_ready
    service._get_session = get_session

    await service.synthesize("舞台测试", 1_000_000, "neutral", "speech")

    assert calls[1]["scene"] == "stage"
    assert calls[1]["audio"] == _make_wav()


@pytest.mark.asyncio
async def test_reused_service_configures_weights_only_once(plugin_module: Any, tmp_path: Any) -> None:
    """共享 API 的权重只在首次接管时固定，不应每条语音重载模型。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    config.provider.reuse_existing_service = True
    bundle = _make_bundle(bundle_module, tmp_path)
    service = service_module.GPTSoVITSService(
        config.provider,
        bundle,
        config.inference,
        True,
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


@pytest.mark.asyncio
async def test_owned_process_shutdown_escalates_before_host_deadline(
    plugin_module: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模型进程忽略 terminate 时要在 Host 的 5 秒 Runner 时限前强制结束。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    service = service_module.GPTSoVITSService(
        config.provider,
        _make_bundle(bundle_module, tmp_path),
        config.inference,
        True,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
    )

    class FakeProcess:
        pid = 1234
        returncode = None
        terminated = False
        killed = False

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        async def wait(self) -> int:
            self.returncode = -9
            return self.returncode

    fake_process = FakeProcess()
    service._process = fake_process
    timeouts: List[float] = []

    async def fake_wait_for(awaitable: Any, deadline_seconds: float) -> Any:
        timeouts.append(deadline_seconds)
        if len(timeouts) == 1:
            awaitable.close()
            raise TimeoutError
        return await awaitable

    monkeypatch.setattr(service_module.asyncio, "wait_for", fake_wait_for)

    await service._stop_owned_process()

    assert fake_process.terminated is True
    assert fake_process.killed is True
    assert timeouts == [2.0, 1.0]
    assert service._process is None


@pytest.mark.asyncio
async def test_owned_process_shutdown_defers_cancellation_until_killed(
    plugin_module: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """外层取消不得打断 terminate 到 kill 的回收链。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    service = service_module.GPTSoVITSService(
        config.provider,
        _make_bundle(bundle_module, tmp_path),
        config.inference,
        True,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
    )
    killed = asyncio.Event()
    allow_exit = asyncio.Event()

    class FakeProcess:
        pid = 2345
        returncode = None
        terminated = False
        killed = False

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True
            killed.set()

        async def wait(self) -> int:
            await allow_exit.wait()
            self.returncode = -9
            return self.returncode

    fake_process = FakeProcess()
    service._process = fake_process
    wait_calls = 0

    async def fake_wait_for(awaitable: Any, deadline_seconds: float) -> Any:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls == 1:
            assert deadline_seconds == 2.0
            awaitable.close()
            raise TimeoutError
        assert deadline_seconds == 1.0
        return await awaitable

    monkeypatch.setattr(service_module.asyncio, "wait_for", fake_wait_for)

    stop_task = asyncio.create_task(service._stop_owned_process())
    await killed.wait()
    stop_task.cancel()
    await asyncio.sleep(0)

    assert stop_task.done() is False
    assert service._process is fake_process

    allow_exit.set()
    with pytest.raises(asyncio.CancelledError):
        await stop_task

    assert fake_process.terminated is True
    assert fake_process.killed is True
    assert service._process is None


@pytest.mark.asyncio
async def test_owned_process_shutdown_retains_handle_after_kill_timeout(
    plugin_module: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """kill 后仍超时必须保留句柄，使下一次 close 可以继续等待。"""

    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    service_module = __import__(f"{plugin_module.__name__}.voice_service", fromlist=["voice_service"])
    config = config_module.GPTSoVITSVoicePluginConfig()
    service = service_module.GPTSoVITSService(
        config.provider,
        _make_bundle(bundle_module, tmp_path),
        config.inference,
        True,
        tmp_path / "runtime",
        tmp_path / "data",
        __import__("logging").getLogger("test"),
    )

    class FakeProcess:
        pid = 3456
        returncode = None
        terminate_calls = 0
        killed = False

        def terminate(self) -> None:
            self.terminate_calls += 1

        def kill(self) -> None:
            self.killed = True

        async def wait(self) -> int:
            self.returncode = -9
            return self.returncode

    fake_process = FakeProcess()
    service._process = fake_process
    wait_calls = 0

    async def fake_wait_for(awaitable: Any, deadline_seconds: float) -> Any:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls <= 2:
            awaitable.close()
            raise TimeoutError
        return await awaitable

    monkeypatch.setattr(service_module.asyncio, "wait_for", fake_wait_for)

    with pytest.raises(TimeoutError):
        await service._stop_owned_process()

    assert fake_process.killed is True
    assert service._process is fake_process

    await service._stop_owned_process()

    assert fake_process.terminate_calls == 2
    assert service._process is None
