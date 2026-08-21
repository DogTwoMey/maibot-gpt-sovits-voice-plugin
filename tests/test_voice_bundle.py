"""训练管线语音包清单契约测试。"""

from hashlib import sha256
from pathlib import Path
from typing import Any, Dict

import json

import pytest


def _asset(path: Path, content: bytes) -> Dict[str, Any]:
    """写入测试资产并生成清单条目。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {
        "path": path.name,
        "sha256": sha256(content).hexdigest(),
        "bytes": len(content),
    }


def _write_bundle(tmp_path: Path) -> Path:
    """创建用于现有部署兼容的 legacy v1 bundle。"""

    models = tmp_path / "models"
    references = tmp_path / "references"
    gpt = _asset(models / "model.ckpt", b"gpt")
    sovits = _asset(models / "model.pth", b"sovits")
    reference = _asset(references / "neutral.wav", b"wav")
    manifest = {
        "schema_version": 1,
        "bundle_id": "test-bundle",
        "display_name": "测试语音包",
        "engine": {"name": "gpt-sovits", "model_version": "v2ProPlus", "api": "api_v2"},
        "assets": {
            "gpt": {**gpt, "path": "models/model.ckpt"},
            "sovits": {**sovits, "path": "models/model.pth"},
        },
        "references": {
            "default": "neutral",
            "items": {
                "neutral": {
                    **reference,
                    "audio": "references/neutral.wav",
                    "description": "默认",
                    "auto_enabled": True,
                    "prompt_text": "参考文本",
                    "prompt_lang": "zh",
                }
            },
        },
    }
    manifest_path = tmp_path / "voice-bundle.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def _upgrade_to_strict_v2(manifest_path: Path) -> Dict[str, Any]:
    """把测试 v1 清单升级为训练管线输出的严格 v2 契约。"""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 2
    manifest["references"]["items"]["neutral"].pop("path")
    manifest["provenance"] = {
        "provider": {
            "repository": "https://github.com/RVC-Boss/GPT-SoVITS",
            "commit": "a" * 40,
            "dirty_diff_sha256": None,
            "source_snapshot_sha256": "a" * 64,
        },
        "pipeline": {
            "repository": "https://github.com/example/voice-dataset-pipeline",
            "commit": "b" * 40,
            "dirty_diff_sha256": None,
            "source_snapshot_sha256": "b" * 64,
        },
        "dataset": {
            "fingerprint": "1" * 64,
            "metadata_sha256": "3" * 64,
            "manifest_sha256": "4" * 64,
            "dataset_list_sha256": "5" * 64,
            "included_items": 1,
            "reviewed_only": True,
        },
        "training": {
            "plan_fingerprint": "2" * 64,
            "plan_sha256": "6" * 64,
            "result_sha256": None,
            "artifacts_sha256": None,
        },
        "selection": {
            "source_sha256": "7" * 64,
            "method": "人工与固定参数评估后显式选择",
            "training_plan_fingerprint": "2" * 64,
            "gpt_sha256": manifest["assets"]["gpt"]["sha256"],
            "sovits_sha256": manifest["assets"]["sovits"]["sha256"],
            "evaluation_fingerprint": None,
        },
    }
    manifest["rights"] = {
        "attestation_id": "local-test-001",
        "attestation_sha256": "8" * 64,
        "dataset_fingerprint": "1" * 64,
        "training_plan_fingerprint": "2" * 64,
        "rights_basis": "self_recorded",
        "voice_subject_authorization": "self",
        "training_allowed": True,
        "local_inference_allowed": True,
        "model_distribution_allowed": False,
        "reference_audio_distribution_allowed": False,
        "source_dataset_included": False,
    }
    manifest["distribution"] = {
        "model_allowed": False,
        "reference_audio_allowed": False,
        "source_dataset_included": False,
    }
    manifest["files"] = [
        manifest["assets"]["gpt"],
        manifest["assets"]["sovits"],
        {
            "path": manifest["references"]["items"]["neutral"]["audio"],
            "sha256": manifest["references"]["items"]["neutral"]["sha256"],
            "bytes": manifest["references"]["items"]["neutral"]["bytes"],
        },
    ]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest


def _add_rendering(manifest: Dict[str, Any]) -> None:
    """添加与训练管线 vdp-scene-v1 一致的可选渲染声明。"""

    manifest["rendering"] = {
        "scene_catalog": "vdp-scene-v1",
        "default_scene": "speech",
        "supported_scenes": ["speech", "audiobook", "asmr", "stage"],
        "scene_reference_profiles": {"asmr": {"neutral": "neutral"}},
        "profile_sampling_overrides": {"neutral": {"top_k": 20, "top_p": 0.8, "temperature": 0.7, "pace": 0.95}},
    }


def _nested_mapping(document: Dict[str, Any], path: tuple[str, ...]) -> Dict[str, Any]:
    """返回测试清单中的嵌套对象。"""

    current = document
    for field in path:
        current = current[field]
    return current


def test_load_voice_bundle_resolves_relative_assets(plugin_module: Any, tmp_path: Path) -> None:
    """bundle 相对路径统一从清单目录解析。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)

    bundle = bundle_module.load_voice_bundle(str(manifest_path), tmp_path)

    assert bundle.bundle_id == "test-bundle"
    assert bundle.model.gpt_path == (tmp_path / "models/model.ckpt").resolve()
    assert bundle.require_profile("neutral").audio_path == (tmp_path / "references/neutral.wav").resolve()


def test_load_voice_bundle_rejects_relative_path_escape(plugin_module: Any, tmp_path: Path) -> None:
    """管线产出的相对资产不能通过 .. 逃出 bundle 根目录。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["assets"]["gpt"]["path"] = "../outside.ckpt"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match="不安全路径段|逃出 bundle 根目录"):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


def test_load_voice_bundle_rejects_unknown_default_profile(plugin_module: Any, tmp_path: Path) -> None:
    """默认 profile 拼写错误必须在加载阶段暴露。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["references"]["default"] = "missing"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match="默认 profile 不存在"):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


def test_load_strict_v2_enforces_pipeline_contract(plugin_module: Any, tmp_path: Path) -> None:
    """训练管线 v2 的 rights、inventory 和相对资产共同构成运行时契约。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    _upgrade_to_strict_v2(manifest_path)

    bundle = bundle_module.load_voice_bundle(str(manifest_path), tmp_path)

    assert bundle.schema_version == 2
    assert bundle.strict_contract is True
    assert bundle.rendering is None


def test_load_strict_v2_consumes_optional_safe_rendering_contract(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """运行时消费场景、参考映射与采样提示，但不会接收任意 SoX 参数。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    _add_rendering(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    bundle = bundle_module.load_voice_bundle(str(manifest_path), tmp_path)
    inference = bundle.apply_profile_sampling(config_module.InferenceConfig(), "neutral")

    assert bundle.supported_scenes == ("speech", "audiobook", "asmr", "stage")
    assert bundle.resolve_profile("asmr", "neutral") == "neutral"
    assert inference.top_k == 20
    assert inference.top_p == pytest.approx(0.8)
    assert inference.temperature == pytest.approx(0.7)
    assert inference.speed_factor == pytest.approx(0.95)


@pytest.mark.parametrize("forbidden_field", ["sox", "binary", "enabled", "effects"])
def test_load_strict_v2_rejects_machine_local_rendering_fields(
    plugin_module: Any,
    tmp_path: Path,
    forbidden_field: str,
) -> None:
    """语音包不得把任意本机命令或 SoX effect argv 带入插件。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    _add_rendering(manifest)
    manifest["rendering"][forbidden_field] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match=forbidden_field):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


def test_load_strict_v2_accepts_omitted_optional_provenance_hashes(plugin_module: Any, tmp_path: Path) -> None:
    """生产端带默认值的 Optional 哈希可省略，但其余 strict 字段仍为必需。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    for section, field in (
        (("provenance", "provider"), "dirty_diff_sha256"),
        (("provenance", "pipeline"), "dirty_diff_sha256"),
        (("provenance", "training"), "result_sha256"),
        (("provenance", "training"), "artifacts_sha256"),
        (("provenance", "selection"), "evaluation_fingerprint"),
    ):
        del _nested_mapping(manifest, section)[field]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert bundle_module.load_voice_bundle(str(manifest_path), tmp_path).strict_contract is True


def test_load_strict_v2_rejects_absolute_asset(plugin_module: Any, tmp_path: Path) -> None:
    """严格包不能把运行时资产偷偷指向包外绝对路径。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    manifest["assets"]["gpt"]["path"] = str((tmp_path / "models/model.ckpt").resolve())
    manifest["files"][0]["path"] = manifest["assets"]["gpt"]["path"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match="只允许包内相对路径"):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


def test_load_strict_v2_rejects_rights_or_inventory_mismatch(
    plugin_module: Any,
    tmp_path: Path,
) -> None:
    """未授权本地推理或未完整声明资产时必须在启动前失败。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    manifest["rights"]["local_inference_allowed"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(bundle_module.VoiceBundleError, match="允许本地推理"):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)

    manifest["rights"]["local_inference_allowed"] = True
    manifest["files"].pop()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(bundle_module.VoiceBundleError, match="files 必须且只能"):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


@pytest.mark.parametrize(
    ("section", "field"),
    [
        (("provenance", "provider"), "repository"),
        (("provenance", "pipeline"), "source_snapshot_sha256"),
        (("provenance", "dataset"), "metadata_sha256"),
        (("provenance", "training"), "plan_sha256"),
        (("provenance", "selection"), "source_sha256"),
        (("rights",), "attestation_id"),
        (("distribution",), "reference_audio_allowed"),
    ],
)
def test_load_strict_v2_rejects_missing_required_audit_fields(
    plugin_module: Any,
    tmp_path: Path,
    section: tuple[str, ...],
    field: str,
) -> None:
    """每个审计子结构都必须满足训练管线的完整 required 字段集合。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    del _nested_mapping(manifest, section)[field]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match=field):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


@pytest.mark.parametrize(
    "section",
    [
        (),
        ("engine",),
        ("assets", "gpt"),
        ("references", "items", "neutral"),
        ("provenance", "provider"),
        ("provenance", "dataset"),
        ("rights",),
        ("distribution",),
    ],
)
def test_load_strict_v2_forbids_extra_fields(
    plugin_module: Any,
    tmp_path: Path,
    section: tuple[str, ...],
) -> None:
    """strict v2 在每层都使用 extra=forbid，避免未审计字段被静默忽略。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    _nested_mapping(manifest, section)["unexpected"] = "not-a-schema-field"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match="extra=.*unexpected"):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("gpt_sha256", "0" * 64, "GPT 资产哈希"),
        ("sovits_sha256", "0" * 64, "SoVITS 资产哈希"),
        ("training_plan_fingerprint", "0" * 64, "training provenance"),
    ],
)
def test_load_strict_v2_binds_selection_to_selected_assets_and_plan(
    plugin_module: Any,
    tmp_path: Path,
    field: str,
    replacement: str,
    message: str,
) -> None:
    """selection 必须指向清单内同一对模型资产和同一训练计划。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    manifest["provenance"]["selection"][field] = replacement
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match=message):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)


@pytest.mark.parametrize(
    ("section", "field", "replacement"),
    [
        ((), "schema_version", 2.0),
        (("provenance", "provider"), "commit", "A" * 40),
        (("provenance", "dataset"), "reviewed_only", 1),
        (("references", "items", "neutral"), "prompt_lang", ["zh"]),
        (("rights",), "rights_basis", "unknown"),
        (("distribution",), "source_dataset_included", 0),
    ],
)
def test_load_strict_v2_rejects_coercible_or_invalid_values(
    plugin_module: Any,
    tmp_path: Path,
    section: tuple[str, ...],
    field: str,
    replacement: object,
) -> None:
    """strict v2 不接受 Pydantic strict 模式同样会拒绝的隐式类型转换。"""

    bundle_module = __import__(f"{plugin_module.__name__}.voice_bundle", fromlist=["voice_bundle"])
    manifest_path = _write_bundle(tmp_path)
    manifest = _upgrade_to_strict_v2(manifest_path)
    _nested_mapping(manifest, section)[field] = replacement
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bundle_module.VoiceBundleError, match=field):
        bundle_module.load_voice_bundle(str(manifest_path), tmp_path)
