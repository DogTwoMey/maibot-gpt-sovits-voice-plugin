"""训练管线与运行时插件之间的 GPT-SoVITS 语音包边界。"""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional, Tuple

import json
import math
import re

from .voice_scenes import SCENE_CATALOG_ID, SCENE_ORDER, SceneInference


_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_COMMIT_PATTERN = r"^[0-9a-f]{40}$"
_BUNDLE_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9._-]{0,126}[a-z0-9])?$"
_PROFILE_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$"
_WINDOWS_RESERVED = {
    "aux",
    "con",
    "nul",
    "prn",
    *(f"com{number}" for number in range(1, 10)),
    *(f"lpt{number}" for number in range(1, 10)),
}


class VoiceBundleError(RuntimeError):
    """语音包清单结构或资产路径错误。"""


@dataclass(frozen=True)
class VoiceModel:
    """语音包选中的一对 GPT/SoVITS 权重。"""

    version: str
    gpt_path: Path
    gpt_sha256: str
    gpt_bytes: int
    sovits_path: Path
    sovits_sha256: str
    sovits_bytes: int


@dataclass(frozen=True)
class VoiceReference:
    """一个可供逐请求选择的参考音频 profile。"""

    name: str
    description: str
    auto_enabled: bool
    audio_path: Path
    audio_sha256: str
    audio_bytes: int
    prompt_text: str
    language: str


@dataclass(frozen=True)
class ProfileSamplingOverride:
    """训练评测为某个参考 profile 固定的可移植采样覆盖。"""

    top_k: Optional[int] = None
    top_p: Optional[float] = None
    temperature: Optional[float] = None
    pace: Optional[float] = None


@dataclass(frozen=True)
class VoiceRendering:
    """strict v2 可选的安全场景与参考映射提示。"""

    scene_catalog: str
    default_scene: str
    supported_scenes: Tuple[str, ...]
    scene_reference_profiles: Dict[str, Dict[str, str]]
    profile_sampling_overrides: Dict[str, ProfileSamplingOverride]


@dataclass(frozen=True)
class VoiceBundle:
    """已解析且路径已固定的不可变语音包快照。"""

    bundle_id: str
    display_name: str
    manifest_path: Path
    model: VoiceModel
    default_profile: str
    profiles: Dict[str, VoiceReference]
    schema_version: int = 1
    strict_contract: bool = False
    rendering: Optional[VoiceRendering] = None

    def require_profile(self, profile_name: str) -> VoiceReference:
        """返回存在的 profile，不对拼写错误做静默回退。"""

        normalized_name = profile_name.strip()
        reference = self.profiles.get(normalized_name)
        if reference is None:
            available = ", ".join(sorted(self.profiles))
            raise VoiceBundleError(f"语音包不存在 profile={normalized_name!r}；可用值: {available}")
        return reference

    @property
    def supported_scenes(self) -> Tuple[str, ...]:
        """返回语音包明确支持的场景；legacy 包使用完整稳定目录。"""

        if self.rendering is not None:
            return self.rendering.supported_scenes
        return tuple(scene.value for scene in SCENE_ORDER)

    def resolve_profile(
        self,
        scene: str,
        selected_profile: str,
        configured_profile: str = "",
    ) -> str:
        """按 bundle rendering、部署覆盖、原情绪 profile 的顺序解析参考。"""

        normalized_scene = scene.strip().lower()
        if normalized_scene not in self.supported_scenes:
            raise VoiceBundleError(f"语音包不支持 scene={normalized_scene!r}")
        self.require_profile(selected_profile)
        if self.rendering is not None:
            mapped = self.rendering.scene_reference_profiles.get(normalized_scene, {}).get(selected_profile)
            if mapped:
                self.require_profile(mapped)
                return mapped
        configured = configured_profile.strip()
        if configured:
            self.require_profile(configured)
            return configured
        return selected_profile

    def apply_profile_sampling(
        self,
        inference: SceneInference,
        profile_name: str,
    ) -> SceneInference:
        """在场景变换前应用 bundle 中经评测固定的 profile 采样覆盖。"""

        if self.rendering is None:
            return inference
        override = self.rendering.profile_sampling_overrides.get(profile_name)
        if override is None:
            return inference
        updates: Dict[str, object] = {}
        if override.top_k is not None:
            updates["top_k"] = override.top_k
        if override.top_p is not None:
            updates["top_p"] = override.top_p
        if override.temperature is not None:
            updates["temperature"] = override.temperature
        if override.pace is not None:
            updates["speed_factor"] = override.pace
        return inference.model_copy(update=updates, deep=True)


def _require_mapping(value: Any, field_name: str) -> Dict[str, Any]:
    """读取必需对象字段。"""

    if not isinstance(value, dict):
        raise VoiceBundleError(f"语音包字段 {field_name} 必须是对象")
    return value


def _require_text(value: Any, field_name: str) -> str:
    """读取非空字符串字段。"""

    if not isinstance(value, str) or not value.strip():
        raise VoiceBundleError(f"语音包字段 {field_name} 必须是非空字符串")
    return value.strip()


def _require_sha256(value: Any, field_name: str) -> str:
    """读取 64 位十六进制 SHA-256。"""

    normalized_hash = _require_text(value, field_name).lower()
    if len(normalized_hash) != 64 or any(character not in "0123456789abcdef" for character in normalized_hash):
        raise VoiceBundleError(f"语音包字段 {field_name} 不是有效 SHA-256")
    return normalized_hash


def _require_size(value: Any, field_name: str) -> int:
    """读取正整数文件大小。"""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise VoiceBundleError(f"语音包字段 {field_name} 必须是正整数")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    """读取严格布尔字段。"""

    if not isinstance(value, bool):
        raise VoiceBundleError(f"语音包字段 {field_name} 必须是布尔值")
    return value


def _require_exact_fields(
    value: Any,
    field_name: str,
    required: set[str],
    optional: set[str] | None = None,
) -> Dict[str, Any]:
    """按训练管线的 extra=forbid 契约校验对象字段。"""

    mapping = _require_mapping(value, field_name)
    allowed = required | (optional or set())
    missing = sorted(required - set(mapping))
    extra = sorted(set(mapping) - allowed)
    if missing or extra:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 不符合 schema: missing={missing}, extra={extra}")
    return mapping


def _require_strict_text(
    value: Any,
    field_name: str,
    *,
    min_length: int = 1,
    max_length: int | None = None,
) -> str:
    """读取不做类型转换的受限字符串。"""

    if not isinstance(value, str) or len(value) < min_length:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 必须是长度至少为 {min_length} 的字符串")
    if max_length is not None and len(value) > max_length:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 长度不得超过 {max_length}")
    return value


def _require_strict_sha256(value: Any, field_name: str) -> str:
    """按生产端 schema 接受小写 SHA-256，不静默归一化。"""

    text = _require_strict_text(value, field_name)
    if re.fullmatch(_SHA256_PATTERN, text) is None:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 不是有效的小写 SHA-256")
    return text


def _require_git_commit(value: Any, field_name: str) -> str:
    """读取 40 位小写 Git commit。"""

    text = _require_strict_text(value, field_name)
    if re.fullmatch(_COMMIT_PATTERN, text) is None:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 不是有效的 Git commit")
    return text


def _require_positive_int(value: Any, field_name: str) -> int:
    """读取不接受 bool 的正整数。"""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 必须是正整数")
    return value


def _require_literal_bool(value: Any, field_name: str, expected: bool) -> bool:
    """校验生产端 Literal[True]/Literal[False] 权利声明。"""

    if not isinstance(value, bool) or value is not expected:
        if field_name == "rights.training_allowed":
            raise VoiceBundleError("严格语音包必须明确允许训练")
        if field_name == "rights.local_inference_allowed":
            raise VoiceBundleError("严格语音包必须明确允许本地推理")
        if expected:
            raise VoiceBundleError(f"严格语音包字段 {field_name} 必须为 true")
        raise VoiceBundleError(f"严格语音包字段 {field_name} 必须为 false")
    return value


def _validate_bundle_relative_path(value: Any, field_name: str) -> str:
    """复现训练管线对可移植 POSIX 相对路径的完整约束。"""

    text = _require_strict_text(value, field_name)
    if "\x00" in text or "\\" in text:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 只允许包内相对路径且必须使用 '/'")
    path = PurePosixPath(text)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise VoiceBundleError(f"严格语音包字段 {field_name} 不得为绝对路径或包含 '.'/'..'")
    if path.as_posix() != text:
        raise VoiceBundleError(f"严格语音包字段 {field_name} 必须是规范化的 POSIX 相对路径")
    for part in path.parts:
        windows_stem = part.split(".", 1)[0].casefold()
        if ":" in part or part.endswith((" ", ".")) or windows_stem in _WINDOWS_RESERVED:
            raise VoiceBundleError(f"严格语音包字段 {field_name} 包含 Windows 不支持的名称: {part}")
    return text


def _validate_bundle_file(value: Any, field_name: str) -> None:
    """校验 BundleFile 的完整字段集合与值类型。"""

    item = _require_exact_fields(value, field_name, {"path", "sha256", "bytes"})
    _validate_bundle_relative_path(item["path"], f"{field_name}.path")
    _require_strict_sha256(item["sha256"], f"{field_name}.sha256")
    _require_positive_int(item["bytes"], f"{field_name}.bytes")


def _validate_code_provenance(value: Any, field_name: str) -> None:
    """校验 provider/pipeline 的代码来源记录。"""

    item = _require_exact_fields(
        value,
        field_name,
        {"repository", "commit", "source_snapshot_sha256"},
        {"dirty_diff_sha256"},
    )
    _require_strict_text(item["repository"], f"{field_name}.repository", max_length=500)
    _require_git_commit(item["commit"], f"{field_name}.commit")
    _require_strict_sha256(item["source_snapshot_sha256"], f"{field_name}.source_snapshot_sha256")
    dirty_hash = item.get("dirty_diff_sha256")
    if dirty_hash is not None:
        _require_strict_sha256(dirty_hash, f"{field_name}.dirty_diff_sha256")


def _require_bounded_number(
    value: Any,
    field_name: str,
    lower: float,
    upper: float,
    *,
    lower_inclusive: bool,
) -> float:
    """严格读取 rendering 中的有限数值。"""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VoiceBundleError(f"严格语音包字段 {field_name} 必须是数字")
    number = float(value)
    if not math.isfinite(number):
        raise VoiceBundleError(f"严格语音包字段 {field_name} 必须是有限数值")
    lower_valid = number >= lower if lower_inclusive else number > lower
    if not lower_valid or number > upper:
        left = "[" if lower_inclusive else "("
        raise VoiceBundleError(f"严格语音包字段 {field_name} 必须位于 {left}{lower}, {upper}]")
    return number


def _validate_rendering(value: Any, profile_names: set[str]) -> None:
    """校验 strict v2 可选 rendering，不允许本机 SoX 执行细节进入语音包。"""

    rendering = _require_exact_fields(
        value,
        "rendering",
        {
            "scene_catalog",
            "default_scene",
            "supported_scenes",
            "scene_reference_profiles",
            "profile_sampling_overrides",
        },
    )
    if rendering["scene_catalog"] != SCENE_CATALOG_ID:
        raise VoiceBundleError(f"严格语音包 rendering.scene_catalog 必须为 {SCENE_CATALOG_ID}")
    known_scenes = {scene.value for scene in SCENE_ORDER}
    raw_supported = rendering["supported_scenes"]
    if not isinstance(raw_supported, list) or not 1 <= len(raw_supported) <= len(known_scenes):
        raise VoiceBundleError("严格语音包 rendering.supported_scenes 必须是 1 到 5 项数组")
    supported: list[str] = []
    for index, raw_scene in enumerate(raw_supported):
        scene = _require_strict_text(raw_scene, f"rendering.supported_scenes[{index}]")
        if scene not in known_scenes:
            raise VoiceBundleError(f"严格语音包 rendering 包含未知场景: {scene}")
        if scene in supported:
            raise VoiceBundleError("严格语音包 rendering.supported_scenes 不得重复")
        supported.append(scene)
    default_scene = _require_strict_text(rendering["default_scene"], "rendering.default_scene")
    if default_scene not in supported:
        raise VoiceBundleError("严格语音包 rendering.default_scene 必须属于 supported_scenes")

    reference_profiles = _require_mapping(
        rendering["scene_reference_profiles"],
        "rendering.scene_reference_profiles",
    )
    for raw_scene, raw_mappings in reference_profiles.items():
        scene = _require_strict_text(raw_scene, "rendering.scene_reference_profiles key")
        if scene not in supported:
            raise VoiceBundleError(f"严格语音包 rendering 参考映射使用未支持场景: {scene}")
        mappings = _require_mapping(raw_mappings, f"rendering.scene_reference_profiles.{scene}")
        normalized_requested: set[str] = set()
        for raw_requested, raw_target in mappings.items():
            requested = _require_strict_text(raw_requested, f"rendering.{scene} requested profile")
            target = _require_strict_text(raw_target, f"rendering.{scene}.{requested}")
            if requested not in profile_names or target not in profile_names:
                raise VoiceBundleError(f"严格语音包 rendering 场景 {scene} 引用了未知 profile")
            if requested.casefold() in normalized_requested:
                raise VoiceBundleError(f"严格语音包 rendering 场景 {scene} 的 profile 大小写冲突")
            normalized_requested.add(requested.casefold())

    overrides = _require_mapping(
        rendering["profile_sampling_overrides"],
        "rendering.profile_sampling_overrides",
    )
    normalized_overrides: set[str] = set()
    for raw_profile, raw_override in overrides.items():
        profile = _require_strict_text(raw_profile, "rendering.profile_sampling_overrides key")
        if profile not in profile_names:
            raise VoiceBundleError(f"严格语音包 rendering 采样覆盖使用未知 profile: {profile}")
        if profile.casefold() in normalized_overrides:
            raise VoiceBundleError("严格语音包 rendering 采样覆盖 profile 大小写冲突")
        normalized_overrides.add(profile.casefold())
        override = _require_exact_fields(
            raw_override,
            f"rendering.profile_sampling_overrides.{profile}",
            set(),
            {"top_k", "top_p", "temperature", "pace"},
        )
        if not override:
            raise VoiceBundleError("严格语音包 profile sampling override 必须至少设置一个字段")
        if "top_k" in override:
            top_k = override["top_k"]
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
                raise VoiceBundleError("严格语音包 rendering top_k 必须是 [1, 100] 整数")
        if "top_p" in override:
            _require_bounded_number(override["top_p"], f"rendering.{profile}.top_p", 0.0, 1.0, lower_inclusive=False)
        if "temperature" in override:
            _require_bounded_number(
                override["temperature"],
                f"rendering.{profile}.temperature",
                0.0,
                2.0,
                lower_inclusive=False,
            )
        if "pace" in override:
            _require_bounded_number(override["pace"], f"rendering.{profile}.pace", 0.5, 2.0, lower_inclusive=True)


def _validate_strict_schema(root: Dict[str, Any]) -> None:
    """逐字段复现训练管线 VoiceBundleManifest 的 strict v2 schema。"""

    _require_exact_fields(
        root,
        "root",
        {
            "schema_version",
            "bundle_id",
            "display_name",
            "engine",
            "assets",
            "references",
            "provenance",
            "rights",
            "distribution",
            "files",
        },
        {"rendering"},
    )
    if type(root["schema_version"]) is not int or root["schema_version"] != 2:
        raise VoiceBundleError("严格语音包字段 schema_version 必须为整数 2")
    bundle_id = _require_strict_text(root["bundle_id"], "bundle_id")
    if re.fullmatch(_BUNDLE_ID_PATTERN, bundle_id) is None:
        raise VoiceBundleError("严格语音包字段 bundle_id 不符合生产端 ID 规范")
    _require_strict_text(root["display_name"], "display_name", max_length=200)

    engine = _require_exact_fields(root["engine"], "engine", {"name", "api", "model_version"})
    if engine["name"] != "gpt-sovits":
        raise VoiceBundleError("严格语音包字段 engine.name 必须为 gpt-sovits")
    if engine["api"] != "api_v2":
        raise VoiceBundleError("严格语音包字段 engine.api 必须为 api_v2")
    _require_strict_text(engine["model_version"], "engine.model_version", max_length=64)

    assets = _require_exact_fields(root["assets"], "assets", {"gpt", "sovits"})
    _validate_bundle_file(assets["gpt"], "assets.gpt")
    _validate_bundle_file(assets["sovits"], "assets.sovits")

    references = _require_exact_fields(root["references"], "references", {"default", "items"})
    default_profile = _require_strict_text(references["default"], "references.default")
    raw_items = _require_mapping(references["items"], "references.items")
    if not raw_items:
        raise VoiceBundleError("严格语音包 references.items 不能为空")
    normalized_names: set[str] = set()
    for profile_name, raw_reference in raw_items.items():
        if re.fullmatch(_PROFILE_ID_PATTERN, profile_name) is None:
            raise VoiceBundleError(f"严格语音包 profile ID 不符合生产端规范: {profile_name!r}")
        if profile_name.casefold() in _WINDOWS_RESERVED:
            raise VoiceBundleError(f"严格语音包 profile ID 是 Windows 保留名称: {profile_name}")
        normalized_name = profile_name.casefold()
        if normalized_name in normalized_names:
            raise VoiceBundleError("严格语音包 profile ID 在 Windows 上发生大小写冲突")
        normalized_names.add(normalized_name)
        reference = _require_exact_fields(
            raw_reference,
            f"references.items.{profile_name}",
            {"description", "auto_enabled", "audio", "prompt_text", "prompt_lang", "sha256", "bytes"},
        )
        _require_strict_text(
            reference["description"],
            f"references.items.{profile_name}.description",
            max_length=500,
        )
        _require_bool(reference["auto_enabled"], f"references.items.{profile_name}.auto_enabled")
        _validate_bundle_relative_path(reference["audio"], f"references.items.{profile_name}.audio")
        prompt_text = _require_strict_text(
            reference["prompt_text"],
            f"references.items.{profile_name}.prompt_text",
            max_length=10_000,
        )
        if not prompt_text.strip() or "\n" in prompt_text or "\r" in prompt_text:
            raise VoiceBundleError(f"严格语音包字段 references.items.{profile_name}.prompt_text 必须为非空单行文本")
        prompt_lang = _require_strict_text(
            reference["prompt_lang"],
            f"references.items.{profile_name}.prompt_lang",
        )
        if prompt_lang not in {"zh", "ja", "en", "ko", "yue"}:
            raise VoiceBundleError(f"严格语音包字段 references.items.{profile_name}.prompt_lang 不受支持")
        _require_strict_sha256(reference["sha256"], f"references.items.{profile_name}.sha256")
        _require_positive_int(reference["bytes"], f"references.items.{profile_name}.bytes")
    if default_profile not in raw_items:
        raise VoiceBundleError("严格语音包 references.default 必须指向已声明 profile")
    if re.fullmatch(_PROFILE_ID_PATTERN, default_profile) is None:
        raise VoiceBundleError("严格语音包 references.default 不符合生产端 profile ID 规范")
    if "rendering" in root:
        _validate_rendering(root["rendering"], set(raw_items))

    provenance = _require_exact_fields(
        root["provenance"],
        "provenance",
        {"provider", "pipeline", "dataset", "training", "selection"},
    )
    _validate_code_provenance(provenance["provider"], "provenance.provider")
    _validate_code_provenance(provenance["pipeline"], "provenance.pipeline")
    dataset = _require_exact_fields(
        provenance["dataset"],
        "provenance.dataset",
        {"fingerprint", "metadata_sha256", "manifest_sha256", "dataset_list_sha256", "included_items", "reviewed_only"},
    )
    for field in ("fingerprint", "metadata_sha256", "manifest_sha256", "dataset_list_sha256"):
        _require_strict_sha256(dataset[field], f"provenance.dataset.{field}")
    _require_positive_int(dataset["included_items"], "provenance.dataset.included_items")
    _require_bool(dataset["reviewed_only"], "provenance.dataset.reviewed_only")

    training = _require_exact_fields(
        provenance["training"],
        "provenance.training",
        {"plan_fingerprint", "plan_sha256"},
        {"result_sha256", "artifacts_sha256"},
    )
    _require_strict_sha256(training["plan_fingerprint"], "provenance.training.plan_fingerprint")
    _require_strict_sha256(training["plan_sha256"], "provenance.training.plan_sha256")
    for field in ("result_sha256", "artifacts_sha256"):
        optional_hash = training.get(field)
        if optional_hash is not None:
            _require_strict_sha256(optional_hash, f"provenance.training.{field}")

    selection = _require_exact_fields(
        provenance["selection"],
        "provenance.selection",
        {"source_sha256", "method", "training_plan_fingerprint", "gpt_sha256", "sovits_sha256"},
        {"evaluation_fingerprint"},
    )
    _require_strict_sha256(selection["source_sha256"], "provenance.selection.source_sha256")
    _require_strict_text(selection["method"], "provenance.selection.method", max_length=500)
    for field in ("training_plan_fingerprint", "gpt_sha256", "sovits_sha256"):
        _require_strict_sha256(selection[field], f"provenance.selection.{field}")
    evaluation_hash = selection.get("evaluation_fingerprint")
    if evaluation_hash is not None:
        _require_strict_sha256(evaluation_hash, "provenance.selection.evaluation_fingerprint")

    rights = _require_exact_fields(
        root["rights"],
        "rights",
        {
            "attestation_id",
            "attestation_sha256",
            "dataset_fingerprint",
            "training_plan_fingerprint",
            "rights_basis",
            "voice_subject_authorization",
            "training_allowed",
            "local_inference_allowed",
            "model_distribution_allowed",
            "reference_audio_distribution_allowed",
            "source_dataset_included",
        },
    )
    _require_strict_text(rights["attestation_id"], "rights.attestation_id", max_length=200)
    for field in ("attestation_sha256", "dataset_fingerprint", "training_plan_fingerprint"):
        _require_strict_sha256(rights[field], f"rights.{field}")
    rights_basis = _require_strict_text(rights["rights_basis"], "rights.rights_basis")
    if rights_basis not in {"self_recorded", "licensed", "public_domain", "explicit_permission"}:
        raise VoiceBundleError("严格语音包字段 rights.rights_basis 不受支持")
    voice_subject_authorization = _require_strict_text(
        rights["voice_subject_authorization"],
        "rights.voice_subject_authorization",
    )
    if voice_subject_authorization not in {"self", "explicit_permission", "not_applicable"}:
        raise VoiceBundleError("严格语音包字段 rights.voice_subject_authorization 不受支持")
    _require_literal_bool(rights["training_allowed"], "rights.training_allowed", True)
    _require_literal_bool(rights["local_inference_allowed"], "rights.local_inference_allowed", True)
    _require_bool(rights["model_distribution_allowed"], "rights.model_distribution_allowed")
    _require_bool(
        rights["reference_audio_distribution_allowed"],
        "rights.reference_audio_distribution_allowed",
    )
    _require_literal_bool(rights["source_dataset_included"], "rights.source_dataset_included", False)

    distribution = _require_exact_fields(
        root["distribution"],
        "distribution",
        {"model_allowed", "reference_audio_allowed", "source_dataset_included"},
    )
    _require_bool(distribution["model_allowed"], "distribution.model_allowed")
    _require_bool(distribution["reference_audio_allowed"], "distribution.reference_audio_allowed")
    _require_literal_bool(
        distribution["source_dataset_included"],
        "distribution.source_dataset_included",
        False,
    )

    files = root["files"]
    if not isinstance(files, list):
        raise VoiceBundleError("严格语音包字段 files 必须是数组")
    for index, item in enumerate(files):
        _validate_bundle_file(item, f"files[{index}]")


def _is_link_or_junction(path: Path) -> bool:
    """识别不能出现在不可变语音包路径中的链接或 Windows junction。"""

    return path.is_symlink() or path.is_junction()


def _resolve_asset_path(
    bundle_root: Path,
    value: Any,
    field_name: str,
    allow_absolute: bool,
) -> Tuple[Path, str]:
    """解析本地资产；相对路径不得逃出 bundle 根目录。"""

    path_text = _require_text(value, field_name)
    if "://" in path_text:
        raise VoiceBundleError(f"语音包字段 {field_name} 只允许本地文件路径")

    raw_path = Path(path_text).expanduser()
    if raw_path.is_absolute():
        if not allow_absolute:
            raise VoiceBundleError(f"严格语音包字段 {field_name} 只允许包内相对路径")
        return raw_path.resolve(), path_text

    if "\\" in path_text or ":" in path_text:
        raise VoiceBundleError(f"语音包字段 {field_name} 必须使用规范化相对路径")

    candidate = bundle_root / raw_path
    current = bundle_root
    for part in raw_path.parts:
        if part in {"", ".", ".."}:
            raise VoiceBundleError(f"语音包字段 {field_name} 包含不安全路径段: {path_text}")
        current = current / part
        if _is_link_or_junction(current):
            raise VoiceBundleError(f"语音包字段 {field_name} 不允许链接或 junction: {current}")
    resolved_path = candidate.resolve()
    try:
        resolved_path.relative_to(bundle_root)
    except ValueError as exc:
        raise VoiceBundleError(f"语音包字段 {field_name} 逃出 bundle 根目录: {path_text}") from exc
    return resolved_path, raw_path.as_posix()


def resolve_manifest_path(path_text: str, plugin_dir: Path) -> Path:
    """把插件配置中的清单路径解析为本地绝对路径。"""

    normalized_path = path_text.strip()
    if not normalized_path:
        raise VoiceBundleError("bundle.manifest_path 不能为空")
    raw_path = Path(normalized_path).expanduser()
    if not raw_path.is_absolute():
        raw_path = plugin_dir.resolve() / raw_path
    if _is_link_or_junction(raw_path):
        raise VoiceBundleError(f"语音包清单不允许是链接或 junction: {raw_path}")
    manifest_path = raw_path.resolve()
    if not manifest_path.is_file():
        raise VoiceBundleError(f"语音包清单不存在或不是文件: {manifest_path}")
    return manifest_path


def _add_inventory_item(
    inventory: Dict[str, Tuple[str, int]],
    casefold_paths: Dict[str, str],
    path_text: str,
    file_hash: str,
    file_bytes: int,
) -> None:
    """按 Windows 路径语义拒绝资产碰撞并记录声明元数据。"""

    normalized_key = path_text.casefold()
    previous_path = casefold_paths.get(normalized_key)
    if previous_path is not None:
        raise VoiceBundleError(f"严格语音包资产路径重复或大小写冲突: {previous_path}, {path_text}")
    casefold_paths[normalized_key] = path_text
    inventory[path_text] = (file_hash, file_bytes)


def _validate_strict_contract(
    root: Dict[str, Any],
    bundle_root: Path,
    manifest_path: Path,
    expected_inventory: Dict[str, Tuple[str, int]],
) -> None:
    """执行训练管线 schema v2 中运行时相关的审计与文件白名单契约。"""

    provenance = _require_mapping(root.get("provenance"), "provenance")
    dataset_provenance = _require_mapping(provenance.get("dataset"), "provenance.dataset")
    training_provenance = _require_mapping(provenance.get("training"), "provenance.training")
    selection_provenance = _require_mapping(provenance.get("selection"), "provenance.selection")

    rights = _require_mapping(root.get("rights"), "rights")
    if _require_bool(rights.get("training_allowed"), "rights.training_allowed") is not True:
        raise VoiceBundleError("严格语音包必须明确允许训练")
    if _require_bool(rights.get("local_inference_allowed"), "rights.local_inference_allowed") is not True:
        raise VoiceBundleError("严格语音包必须明确允许本地推理")
    if _require_bool(rights.get("source_dataset_included"), "rights.source_dataset_included") is not False:
        raise VoiceBundleError("严格语音包不得包含原始训练集")
    dataset_fingerprint = _require_sha256(
        rights.get("dataset_fingerprint"),
        "rights.dataset_fingerprint",
    )
    training_plan_fingerprint = _require_sha256(
        rights.get("training_plan_fingerprint"),
        "rights.training_plan_fingerprint",
    )
    if _require_sha256(dataset_provenance.get("fingerprint"), "provenance.dataset.fingerprint") != dataset_fingerprint:
        raise VoiceBundleError("严格语音包 rights 与 dataset provenance 指纹不一致")
    if (
        _require_sha256(
            training_provenance.get("plan_fingerprint"),
            "provenance.training.plan_fingerprint",
        )
        != training_plan_fingerprint
    ):
        raise VoiceBundleError("严格语音包 rights 与 training provenance 指纹不一致")
    if (
        _require_sha256(
            selection_provenance.get("training_plan_fingerprint"),
            "provenance.selection.training_plan_fingerprint",
        )
        != training_plan_fingerprint
    ):
        raise VoiceBundleError("严格语音包 selection 与 training provenance 指纹不一致")
    assets = _require_mapping(root.get("assets"), "assets")
    gpt_asset = _require_mapping(assets.get("gpt"), "assets.gpt")
    sovits_asset = _require_mapping(assets.get("sovits"), "assets.sovits")
    if _require_sha256(selection_provenance.get("gpt_sha256"), "provenance.selection.gpt_sha256") != _require_sha256(
        gpt_asset.get("sha256"),
        "assets.gpt.sha256",
    ):
        raise VoiceBundleError("严格语音包 selection 与 GPT 资产哈希不一致")
    if _require_sha256(
        selection_provenance.get("sovits_sha256"),
        "provenance.selection.sovits_sha256",
    ) != _require_sha256(sovits_asset.get("sha256"), "assets.sovits.sha256"):
        raise VoiceBundleError("严格语音包 selection 与 SoVITS 资产哈希不一致")
    rights_model_distribution = _require_bool(
        rights.get("model_distribution_allowed"),
        "rights.model_distribution_allowed",
    )
    rights_reference_distribution = _require_bool(
        rights.get("reference_audio_distribution_allowed"),
        "rights.reference_audio_distribution_allowed",
    )

    distribution = _require_mapping(root.get("distribution"), "distribution")
    if _require_bool(distribution.get("model_allowed"), "distribution.model_allowed") != rights_model_distribution:
        raise VoiceBundleError("严格语音包的模型分发声明与 rights 不一致")
    if (
        _require_bool(
            distribution.get("reference_audio_allowed"),
            "distribution.reference_audio_allowed",
        )
        != rights_reference_distribution
    ):
        raise VoiceBundleError("严格语音包的参考音频分发声明与 rights 不一致")
    if _require_bool(distribution.get("source_dataset_included"), "distribution.source_dataset_included"):
        raise VoiceBundleError("严格语音包 distribution 不得声明包含原始训练集")

    raw_files = root.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise VoiceBundleError("严格语音包 files 必须是非空数组")
    declared_inventory: Dict[str, Tuple[str, int]] = {}
    declared_casefold: Dict[str, str] = {}
    for index, raw_file in enumerate(raw_files):
        item = _require_mapping(raw_file, f"files[{index}]")
        path_text = _require_text(item.get("path"), f"files[{index}].path")
        _, normalized_path = _resolve_asset_path(
            bundle_root,
            path_text,
            f"files[{index}].path",
            allow_absolute=False,
        )
        _add_inventory_item(
            declared_inventory,
            declared_casefold,
            normalized_path,
            _require_sha256(item.get("sha256"), f"files[{index}].sha256"),
            _require_size(item.get("bytes"), f"files[{index}].bytes"),
        )
    if declared_inventory != expected_inventory:
        raise VoiceBundleError("严格语音包 files 必须且只能列出模型与全部参考音频")

    actual_files: Dict[str, None] = {}
    for candidate in bundle_root.rglob("*"):
        if _is_link_or_junction(candidate):
            raise VoiceBundleError(f"严格语音包内不得包含链接或 junction: {candidate}")
        if candidate.is_file() and candidate != manifest_path:
            actual_files[candidate.relative_to(bundle_root).as_posix()] = None
    if set(actual_files) != set(expected_inventory):
        missing = sorted(set(expected_inventory) - set(actual_files))
        unexpected = sorted(set(actual_files) - set(expected_inventory))
        raise VoiceBundleError(f"严格语音包文件白名单不一致: missing={missing}, unexpected={unexpected}")


def _parse_rendering(root: Dict[str, Any]) -> Optional[VoiceRendering]:
    """把已经过 strict schema 校验的 rendering 冻结为运行时对象。"""

    raw_rendering = root.get("rendering")
    if raw_rendering is None:
        return None
    rendering = _require_mapping(raw_rendering, "rendering")
    reference_profiles = _require_mapping(
        rendering.get("scene_reference_profiles"),
        "rendering.scene_reference_profiles",
    )
    raw_overrides = _require_mapping(
        rendering.get("profile_sampling_overrides"),
        "rendering.profile_sampling_overrides",
    )
    overrides: Dict[str, ProfileSamplingOverride] = {}
    for profile_name, raw_override in raw_overrides.items():
        override = _require_mapping(raw_override, f"rendering.profile_sampling_overrides.{profile_name}")
        overrides[profile_name] = ProfileSamplingOverride(
            top_k=override.get("top_k"),
            top_p=override.get("top_p"),
            temperature=override.get("temperature"),
            pace=override.get("pace"),
        )
    return VoiceRendering(
        scene_catalog=_require_text(rendering.get("scene_catalog"), "rendering.scene_catalog"),
        default_scene=_require_text(rendering.get("default_scene"), "rendering.default_scene"),
        supported_scenes=tuple(rendering.get("supported_scenes", [])),
        scene_reference_profiles={
            scene: dict(_require_mapping(mappings, f"rendering.scene_reference_profiles.{scene}"))
            for scene, mappings in reference_profiles.items()
        },
        profile_sampling_overrides=overrides,
    )


def load_voice_bundle(path_text: str, plugin_dir: Path) -> VoiceBundle:
    """加载 legacy v1 或训练管线严格 v2 清单并冻结全部资产路径。"""

    manifest_path = resolve_manifest_path(path_text, plugin_dir)
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VoiceBundleError(f"无法读取语音包清单 {manifest_path}: {exc}") from exc
    root = _require_mapping(document, "root")
    schema_version = root.get("schema_version")
    if type(schema_version) is not int or schema_version not in {1, 2}:
        raise VoiceBundleError("语音包 schema_version 必须为 legacy 1 或 strict 2")
    strict_contract = schema_version == 2
    if strict_contract:
        _validate_strict_schema(root)

    bundle_id = _require_text(root.get("bundle_id"), "bundle_id")
    display_name = _require_text(root.get("display_name", bundle_id), "display_name")
    bundle_root = manifest_path.parent.resolve()

    engine = _require_mapping(root.get("engine"), "engine")
    if _require_text(engine.get("name"), "engine.name").lower() != "gpt-sovits":
        raise VoiceBundleError("语音包 engine.name 必须为 gpt-sovits")
    if _require_text(engine.get("api"), "engine.api") != "api_v2":
        raise VoiceBundleError("语音包 engine.api 必须为 api_v2")
    model_version = _require_text(engine.get("model_version"), "engine.model_version")

    assets = _require_mapping(root.get("assets"), "assets")
    gpt_asset = _require_mapping(assets.get("gpt"), "assets.gpt")
    sovits_asset = _require_mapping(assets.get("sovits"), "assets.sovits")
    gpt_path, gpt_inventory_path = _resolve_asset_path(
        bundle_root,
        gpt_asset.get("path"),
        "assets.gpt.path",
        allow_absolute=not strict_contract,
    )
    sovits_path, sovits_inventory_path = _resolve_asset_path(
        bundle_root,
        sovits_asset.get("path"),
        "assets.sovits.path",
        allow_absolute=not strict_contract,
    )
    gpt_sha256 = _require_sha256(gpt_asset.get("sha256"), "assets.gpt.sha256")
    gpt_bytes = _require_size(gpt_asset.get("bytes"), "assets.gpt.bytes")
    sovits_sha256 = _require_sha256(sovits_asset.get("sha256"), "assets.sovits.sha256")
    sovits_bytes = _require_size(sovits_asset.get("bytes"), "assets.sovits.bytes")
    model = VoiceModel(
        version=model_version,
        gpt_path=gpt_path,
        gpt_sha256=gpt_sha256,
        gpt_bytes=gpt_bytes,
        sovits_path=sovits_path,
        sovits_sha256=sovits_sha256,
        sovits_bytes=sovits_bytes,
    )

    expected_inventory: Dict[str, Tuple[str, int]] = {}
    inventory_casefold: Dict[str, str] = {}
    if strict_contract:
        _add_inventory_item(
            expected_inventory,
            inventory_casefold,
            gpt_inventory_path,
            gpt_sha256,
            gpt_bytes,
        )
        _add_inventory_item(
            expected_inventory,
            inventory_casefold,
            sovits_inventory_path,
            sovits_sha256,
            sovits_bytes,
        )

    references = _require_mapping(root.get("references"), "references")
    default_profile = _require_text(references.get("default"), "references.default")
    raw_items = _require_mapping(references.get("items"), "references.items")
    if not raw_items:
        raise VoiceBundleError("语音包 references.items 不能为空")
    if strict_contract:
        normalized_profile_names = {_require_text(name, "references.items key").casefold() for name in raw_items}
        if len(normalized_profile_names) != len(raw_items):
            raise VoiceBundleError("严格语音包 profile 名称存在 Windows 大小写冲突")

    profiles: Dict[str, VoiceReference] = {}
    for raw_name, raw_reference in raw_items.items():
        profile_name = _require_text(raw_name, "references.items key")
        if profile_name in profiles:
            raise VoiceBundleError(f"语音包 profile 重复: {profile_name}")
        reference = _require_mapping(raw_reference, f"references.items.{profile_name}")
        auto_enabled = reference.get("auto_enabled", True)
        if not isinstance(auto_enabled, bool):
            raise VoiceBundleError(f"references.items.{profile_name}.auto_enabled 必须是布尔值")
        audio_path, audio_inventory_path = _resolve_asset_path(
            bundle_root,
            reference.get("audio"),
            f"references.items.{profile_name}.audio",
            allow_absolute=not strict_contract,
        )
        audio_sha256 = _require_sha256(
            reference.get("sha256"),
            f"references.items.{profile_name}.sha256",
        )
        audio_bytes = _require_size(
            reference.get("bytes"),
            f"references.items.{profile_name}.bytes",
        )
        profiles[profile_name] = VoiceReference(
            name=profile_name,
            description=_require_text(
                reference.get("description"),
                f"references.items.{profile_name}.description",
            ),
            auto_enabled=auto_enabled,
            audio_path=audio_path,
            audio_sha256=audio_sha256,
            audio_bytes=audio_bytes,
            prompt_text=_require_text(
                reference.get("prompt_text"),
                f"references.items.{profile_name}.prompt_text",
            ),
            language=_require_text(
                reference.get("prompt_lang"),
                f"references.items.{profile_name}.prompt_lang",
            ),
        )
        if strict_contract:
            _add_inventory_item(
                expected_inventory,
                inventory_casefold,
                audio_inventory_path,
                audio_sha256,
                audio_bytes,
            )

    if default_profile not in profiles:
        raise VoiceBundleError(f"语音包默认 profile 不存在: {default_profile}")
    rendering = _parse_rendering(root) if strict_contract else None
    if strict_contract:
        _validate_strict_contract(root, bundle_root, manifest_path, expected_inventory)
    return VoiceBundle(
        bundle_id=bundle_id,
        display_name=display_name,
        manifest_path=manifest_path,
        model=model,
        default_profile=default_profile,
        profiles=profiles,
        schema_version=schema_version,
        strict_contract=strict_contract,
        rendering=rendering,
    )
