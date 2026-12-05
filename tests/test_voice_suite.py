"""多模态语音插件核心测试套件（无本机硬编码路径耦合）。"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import importlib.util
import json
import struct
import sys
import unittest
import wave


def _load_voice_package(root: Path):
    pkg_name = "voice_plugin_test_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    pkg = type(sys)(pkg_name)
    pkg.__path__ = [str(root)]
    sys.modules[pkg_name] = pkg
    for mod in (
        "config_models",
        "voice_scenes",
        "voice_language",
        "voice_rendering",
        "voice_bundle",
        "voice_artifacts",
        "voice_postprocess",
        "voice_service",
        "voice_policy",
        "plugin",
    ):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod}", root / f"{mod}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        setattr(pkg, mod, module)
        spec.loader.exec_module(module)
    return pkg


def _make_pcm_wav(sample_rate: int = 32000, frames: int = 3200, peak_val: int = 4000) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * frames, *([peak_val] + [0] * (frames - 1))))
    return buf.getvalue()


def _write_asset(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": path.name, "sha256": sha256(data).hexdigest(), "bytes": len(data)}


class VoiceSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.pkg = _load_voice_package(cls.root)

    def _create_v2_bundle(self, folder: Path, engine: str = "gpt-sovits") -> Path:
        wav_bytes = _make_pcm_wav()
        ref = _write_asset(folder / "references" / "neutral.wav", wav_bytes)
        assets = {}
        if engine == "gpt-sovits":
            gpt = _write_asset(folder / "models" / "g.ckpt", b"gpt")
            sovits = _write_asset(folder / "models" / "s.pth", b"sovits")
            assets = {
                "gpt": {**gpt, "path": "models/g.ckpt"},
                "sovits": {**sovits, "path": "models/s.pth"},
            }
        manifest = {
            "schema_version": 2,
            "bundle_id": f"bundle-{engine}",
            "display_name": "测试包",
            "engine": {"name": engine, "model_version": "v4" if engine == "gpt-sovits" else "v2", "api": "api_v2"},
            "assets": assets,
            "references": {
                "default": "neutral",
                "items": {
                    "neutral": {
                        "audio": "references/neutral.wav",
                        "sha256": ref["sha256"],
                        "bytes": ref["bytes"],
                        "description": "日常平稳",
                        "auto_enabled": True,
                        "prompt_text": "你好呀",
                        "prompt_lang": "zh",
                    }
                },
            },
            "rights": {"local_inference_allowed": True},
            "rendering": {
                "scene_catalog": "vdp-scene-v1",
                "default_scene": "speech",
                "supported_scenes": ["speech", "asmr", "audiobook", "stage"],
                "scene_reference_profiles": {"asmr": {"neutral": "neutral"}},
                "profile_sampling_overrides": {"neutral": {"pace": 0.98}},
            },
        }
        mpath = folder / "voice-bundle.json"
        mpath.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        return mpath

    def test_bundle_loads_v2_and_zero_shot_backends(self) -> None:
        vb = self.pkg.voice_bundle
        with TemporaryDirectory() as tmp:
            p_gpt = self._create_v2_bundle(Path(tmp) / "gpt", "gpt-sovits")
            b_gpt = vb.load_voice_bundle(str(p_gpt), self.root)
            self.assertEqual(b_gpt.engine_name, "gpt-sovits")
            self.assertTrue(b_gpt.strict_contract)
            self.assertEqual(b_gpt.resolve_profile("asmr", "neutral"), "neutral")

            p_idx = self._create_v2_bundle(Path(tmp) / "idx", "indextts2")
            b_idx = vb.load_voice_bundle(str(p_idx), self.root)
            self.assertEqual(b_idx.engine_name, "indextts2")
            self.assertIsNone(b_idx.model.gpt_path)

            p_cosy = self._create_v2_bundle(Path(tmp) / "cosy", "cosyvoice3")
            b_cosy = vb.load_voice_bundle(str(p_cosy), self.root)
            self.assertEqual(b_cosy.engine_name, "cosyvoice3")

    def test_rendering_multi_backend_and_sentence_splitter(self) -> None:
        vr = self.pkg.voice_rendering
        vb = self.pkg.voice_bundle
        cfg = self.pkg.config_models.InferenceConfig()

        sentences = vr.emotion_sentences("嗯……先别急，听我把 3.4 号监测点算完呀！然后再出发。")
        self.assertEqual(len(sentences), 2)

        with TemporaryDirectory() as tmp:
            b_idx = vb.load_voice_bundle(str(self._create_v2_bundle(Path(tmp) / "idx", "indextts2")), self.root)
            plan = vr.build_rendering_plan(
                "德蕾琪娜·挽昼已经算好啦。",
                b_idx,
                cfg,
                "neutral",
                "speech",
                emotion_vector=(0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4),
                instruct_text="温柔轻快",
            )
            req = plan.request()
            self.assertEqual(req["text"], "德蕾琪娜挽昼已经算好啦。")
            self.assertEqual(len(req["emo_vector"]), 8)
            self.assertEqual(req["emo_text"], "温柔轻快")

    def test_language_validation_and_fenced_json_extraction(self) -> None:
        vl = self.pkg.voice_language
        vl.validate_voice_language("OK！QQでも大丈夫だよ。", "ja")
        vl.validate_voice_language("了解。", "ja")
        arr = vl.extract_json_array("```json\n[\"こんにちは\", \"ありがとう\"]\n```")
        self.assertEqual(arr, ["こんにちは", "ありがとう"])

    def test_sox_effects_include_silk_tail_padding_and_peak_scan(self) -> None:
        vp = self.pkg.voice_postprocess
        vs = self.pkg.voice_scenes
        speech_fx = vp._SOX_EFFECTS[vs.SceneName.SPEECH]
        self.assertIn("highpass", speech_fx)
        self.assertIn("85", speech_fx)
        self.assertEqual(speech_fx[-3:], ("pad", "0", "0.15"))

        src_wav = _make_pcm_wav(sample_rate=32000, frames=3200, peak_val=8192)
        src_info = vp.inspect_pcm_wav(src_wav, 1_000_000, compute_peak=True)
        self.assertAlmostEqual(src_info.peak, 8192 / 32768.0, places=4)

        padded_wav = _make_pcm_wav(sample_rate=32000, frames=3200 + int(32000 * 0.15), peak_val=8192)
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "out.wav"
            out_path.write_bytes(padded_wav)
            mastered, out_info = vp._read_and_validate_output(out_path, src_info, 16, 1_000_000)
            self.assertEqual(len(mastered), len(padded_wav))
            self.assertEqual(out_info.frame_count, 3200 + 4800)

    def test_artifact_store_lifecycle_and_eviction(self) -> None:
        va = self.pkg.voice_artifacts
        now = [1000.0]
        with TemporaryDirectory() as tmp:
            store = va.VoiceArtifactStore(
                tmp, retention_seconds=60.0, max_artifacts=2, napcat_protection_seconds=30.0, clock=lambda: now[0]
            )
            trace = va.ArtifactTrace(
                stream_id="s1", message_id="m1", turn_id="t1", source="test", config_epoch=0,
                text_chars=5, selected_profile="neutral", resolved_profile="neutral",
                scene="speech", transport="base64", sox_enabled=True,
            )
            a1 = store.stage(b"wav1", trace)
            store.record_outcome(a1, "sent")
            now[0] += 1.0
            a2 = store.stage(b"wav2", trace)
            store.record_outcome(a2, "sent")
            now[0] += 1.0
            a3 = store.stage(b"wav3", trace)
            snap = store.snapshot()
            self.assertEqual(snap.count, 2)
            self.assertEqual({a.id for a in snap.artifacts}, {a2.id, a3.id})

    def test_turn_correlator_nondestructive_and_turn_generation(self) -> None:
        vp = self.pkg.voice_policy
        corr = vp.TurnCorrelator(300.0, 60.0, 64)
        gen1 = corr.capture_inbound({
            "session_id": "qq-session-1",
            "message_id": "msg-1",
            "platform": "qq",
            "raw_message": [{"type": "text", "data": "用语音回答我"}],
        })
        self.assertEqual(gen1, 1)
        ctx_first = corr.prepare_reply("qq-session-1", "msg-1", "好呀")
        ctx_retry = corr.prepare_reply("qq-session-1", "msg-1", "好呀")
        self.assertEqual(ctx_first.user_text, "用语音回答我")
        self.assertEqual(ctx_retry.user_text, "用语音回答我")
        self.assertEqual(ctx_retry.turn_generation, 1)

        gen2 = corr.capture_inbound({
            "session_id": "qq-session-1",
            "message_id": "msg-2",
            "platform": "qq",
            "raw_message": [{"type": "text", "data": "算了换个话题"}],
        })
        self.assertEqual(gen2, 2)
        self.assertNotEqual(corr.current_generation("qq-session-1"), ctx_first.turn_generation)

    def test_plugin_registers_reply_extension_and_isolates_platform(self) -> None:
        plug = self.pkg.plugin.create_plugin()
        plug.set_plugin_config({})
        info = getattr(plug.handle_voice_extension, "__maibot_component_info__", None)
        self.assertIsNotNone(info)
        self.assertEqual(info.name, "voice")
        self.assertEqual(info.platforms, ["qq"])

        plug._policy = SimpleNamespace()
        plug._correlator = self.pkg.voice_policy.TurnCorrelator(300.0, 60.0, 16)
        self.assertFalse(plug._can_advertise_for_session("webui-session"))
        plug._correlator.capture_inbound({
            "session_id": "cli-session", "message_id": "m1", "platform": "cli",
            "raw_message": [{"type": "text", "data": "hi"}],
        })
        self.assertFalse(plug._can_advertise_for_session("cli-session"))
        plug._correlator.capture_inbound({
            "session_id": "qq-session", "message_id": "m2", "platform": "qq",
            "raw_message": [{"type": "text", "data": "hi"}],
        })
        self.assertTrue(plug._can_advertise_for_session("qq-session"))


if __name__ == "__main__":
    unittest.main()
