"""语音包清单解析：使用 Pydantic v2 统一支持 legacy v1、strict v2 与多后端模型包。"""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Literal, Optional, Tuple

import json
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .voice_rendering import BundleInference, parse_bundle_inference
from .voice_scenes import SCENE_CATALOG_ID, SCENE_ORDER, SceneInference


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_RESERVED = {"aux", "con", "nul", "prn", *(f"com{n}" for n in range(1, 10)), *(f"lpt{n}" for n in range(1, 10))}
SUPPORTED_ENGINES = {"gpt-sovits", "indextts2", "cosyvoice3"}


class VoiceBundleError(RuntimeError):
    """语音包清单结构或资产路径错误。"""


@dataclass(frozen=True)
class VoiceModel:
    """语音包选中的模型权重信息（零样本后端允许权重路径为空）。"""

    version: str
    gpt_path: Optional[Path]
    gpt_sha256: str
    gpt_bytes: int
    sovits_path: Optional[Path]
    sovits_sha256: str
    sovits_bytes: int
    engine_name: str = "gpt-sovits"
    engine_api: str = "api_v2"


@dataclass(frozen=True)
class VoiceReference:
    """可供逐请求选择的参考音频 profile。"""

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
    """训练评测为某个参考 profile 固定的采样覆盖。"""

    top_k: Optional[int] = None
    top_p: Optional[float] = None
    temperature: Optional[float] = None
    pace: Optional[float] = None


@dataclass(frozen=True)
class VoiceRendering:
    """场景目录、参考音频映射与采样覆盖。"""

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
    inference: Optional[BundleInference] = None

    @property
    def engine_name(self) -> str:
        return self.model.engine_name

    def require_profile(self, profile_name: str) -> VoiceReference:
        """返回已登记的 profile，未知名称直接报错。"""
        normalized = profile_name.strip()
        reference = self.profiles.get(normalized)
        if reference is None:
            available = ", ".join(sorted(self.profiles))
            raise VoiceBundleError(f"语音包不存在 profile={normalized!r}；可用值: {available}")
        return reference

    @property
    def supported_scenes(self) -> Tuple[str, ...]:
        if self.rendering is not None:
            return self.rendering.supported_scenes
        return tuple(scene.value for scene in SCENE_ORDER)

    def resolve_profile(self, scene: str, selected_profile: str, configured_profile: str = "") -> str:
        """按 bundle rendering -> 部署配置映射 -> 原始情绪 profile 的优先级解析参考音频。"""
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

    def apply_profile_sampling(self, inference: SceneInference, profile_name: str) -> SceneInference:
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


# region Pydantic Manifest Schema
class _AssetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=_SHA256_RE)
    bytes: int = Field(gt=0)


class _EngineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    api: str = Field(default="api_v2", min_length=1)


class _AssetsGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpt: Optional[_AssetSpec] = None
    sovits: Optional[_AssetSpec] = None


class _ReferenceItemSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio: str = Field(min_length=1)
    sha256: str = Field(pattern=_SHA256_RE)
    bytes: int = Field(gt=0)
    description: str = Field(min_length=1)
    auto_enabled: bool = True
    prompt_text: str = Field(min_length=1)
    prompt_lang: str = Field(min_length=1)
    path: Optional[str] = None


class _ReferencesGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    default: str = Field(min_length=1)
    items: Dict[str, _ReferenceItemSpec]


class _SamplingOverrideSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_k: Optional[int] = Field(default=None, ge=1, le=100)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    temperature: Optional[float] = Field(default=None, gt=0.0, le=2.0)
    pace: Optional[float] = Field(default=None, ge=0.5, le=2.0)


class _RenderingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scene_catalog: Literal["vdp-scene-v1"]
    default_scene: str = Field(min_length=1)
    supported_scenes: List[str] = Field(min_length=1)
    scene_reference_profiles: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    profile_sampling_overrides: Dict[str, _SamplingOverrideSpec] = Field(default_factory=dict)


class _ManifestDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1, 2]
    bundle_id: str = Field(min_length=1)
    display_name: Optional[str] = None
    engine: _EngineSpec
    assets: _AssetsGroup = Field(default_factory=_AssetsGroup)
    references: _ReferencesGroup
    rendering: Optional[_RenderingSpec] = None
    inference: Optional[Dict[str, Any]] = None
    provenance: Optional[Dict[str, Any]] = None
    rights: Optional[Dict[str, Any]] = None
    distribution: Optional[Dict[str, Any]] = None
    files: Optional[List[_AssetSpec]] = None
    created_at: Optional[str] = None
# endregion


def resolve_manifest_path(path_text: str, plugin_dir: Path) -> Path:
    raw = str(path_text or "").strip()
    if not raw:
        raise VoiceBundleError("语音包 manifest_path 不能为空")
    candidate = Path(raw).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (plugin_dir / candidate).resolve()
    if not resolved.is_file():
        raise VoiceBundleError(f"语音包清单文件不存在: {resolved}")
    return resolved


def _resolve_asset_path(bundle_root: Path, raw_path: str, label: str, *, allow_absolute: bool) -> Path:
    text = raw_path.strip()
    if not text:
        raise VoiceBundleError(f"{label} 路径不能为空")
    candidate = Path(text)
    if candidate.is_absolute() or re.match(r"^[A-Za-z]:", text) or text.startswith("\\\\"):
        if not allow_absolute:
            raise VoiceBundleError(f"strict v2 禁止绝对或盘符路径: {label}={raw_path!r}")
        return candidate.expanduser().resolve()
    if "\\" in text:
        raise VoiceBundleError(f"语音包相对路径必须使用正斜杠: {label}={raw_path!r}")
    rel = PurePosixPath(text)
    for part in rel.parts:
        stem = part.split(".")[0].lower()
        if part in {"", ".", ".."} or stem in _WINDOWS_RESERVED:
            raise VoiceBundleError(f"语音包相对路径包含非法段: {label}={raw_path!r}")
    resolved = (bundle_root / Path(*rel.parts)).resolve()
    if not resolved.is_relative_to(bundle_root):
        raise VoiceBundleError(f"语音包资产越出包根目录: {label}={raw_path!r}")
    return resolved


def load_voice_bundle(path_text: str, plugin_dir: Path) -> VoiceBundle:
    """加载并验证 v1/v2 语音包清单。"""
    manifest_path = resolve_manifest_path(path_text, plugin_dir)
    try:
        raw_doc = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VoiceBundleError(f"无法读取语音包清单 {manifest_path}: {exc}") from exc
    if not isinstance(raw_doc, dict) or type(raw_doc.get("schema_version")) is not int:
        raise VoiceBundleError("语音包根对象与整数 schema_version 必填")
    try:
        doc = _ManifestDoc.model_validate(raw_doc)
    except ValidationError as exc:
        raise VoiceBundleError(f"语音包清单校验失败: {exc}") from exc

    strict = doc.schema_version == 2
    engine_name = doc.engine.name.strip().lower()
    if engine_name not in SUPPORTED_ENGINES:
        raise VoiceBundleError(f"不支持的语音引擎 {doc.engine.name!r}；支持: {', '.join(sorted(SUPPORTED_ENGINES))}")
    if engine_name == "gpt-sovits":
        if doc.engine.api != "api_v2":
            raise VoiceBundleError("gpt-sovits 引擎的 api 必须为 api_v2")
        if doc.assets.gpt is None or doc.assets.sovits is None:
            raise VoiceBundleError("gpt-sovits 语音包必须同时提供 assets.gpt 与 assets.sovits")

    if strict:
        rights = doc.rights or {}
        if rights.get("local_inference_allowed") is not True:
            raise VoiceBundleError("strict v2 语音包必须声明 rights.local_inference_allowed=true")

    bundle_root = manifest_path.parent.resolve()
    gpt_path = (
        _resolve_asset_path(bundle_root, doc.assets.gpt.path, "assets.gpt.path", allow_absolute=not strict)
        if doc.assets.gpt is not None else None
    )
    sovits_path = (
        _resolve_asset_path(bundle_root, doc.assets.sovits.path, "assets.sovits.path", allow_absolute=not strict)
        if doc.assets.sovits is not None else None
    )
    model = VoiceModel(
        version=doc.engine.model_version.strip(),
        gpt_path=gpt_path,
        gpt_sha256=doc.assets.gpt.sha256 if doc.assets.gpt else "",
        gpt_bytes=doc.assets.gpt.bytes if doc.assets.gpt else 0,
        sovits_path=sovits_path,
        sovits_sha256=doc.assets.sovits.sha256 if doc.assets.sovits else "",
        sovits_bytes=doc.assets.sovits.bytes if doc.assets.sovits else 0,
        engine_name=engine_name,
        engine_api=doc.engine.api.strip(),
    )

    if not doc.references.items:
        raise VoiceBundleError("语音包 references.items 不能为空")
    if strict and len({k.casefold() for k in doc.references.items}) != len(doc.references.items):
        raise VoiceBundleError("strict v2 语音包 profile 名称存在大小写冲突")

    profiles: Dict[str, VoiceReference] = {}
    for name, item in doc.references.items.items():
        profile_name = name.strip()
        if not profile_name:
            raise VoiceBundleError("profile 名称不能为空")
        if strict and item.path is not None:
            raise VoiceBundleError(f"strict v2 引用项不允许遗留 path 字段: {profile_name}")
        audio_path = _resolve_asset_path(
            bundle_root, item.audio, f"references.items.{profile_name}.audio", allow_absolute=not strict
        )
        profiles[profile_name] = VoiceReference(
            name=profile_name,
            description=item.description.strip(),
            auto_enabled=item.auto_enabled,
            audio_path=audio_path,
            audio_sha256=item.sha256,
            audio_bytes=item.bytes,
            prompt_text=item.prompt_text.strip(),
            language=item.prompt_lang.strip(),
        )

    default_profile = doc.references.default.strip()
    if default_profile not in profiles:
        raise VoiceBundleError(f"语音包默认 profile 不存在: {default_profile}")

    rendering: Optional[VoiceRendering] = None
    known_scenes = {s.value for s in SCENE_ORDER}
    if doc.rendering is not None:
        scenes = tuple(dict.fromkeys(s.strip().lower() for s in doc.rendering.supported_scenes))
        if any(s not in known_scenes for s in scenes):
            raise VoiceBundleError(f"rendering.supported_scenes 含未知场景: {scenes}")
        default_scene = doc.rendering.default_scene.strip().lower()
        if default_scene not in scenes:
            raise VoiceBundleError("rendering.default_scene 必须在 supported_scenes 内")
        for scene_key, mapping in doc.rendering.scene_reference_profiles.items():
            if scene_key not in scenes:
                raise VoiceBundleError(f"rendering.scene_reference_profiles 含未启用场景: {scene_key}")
            for src_prof, dst_prof in mapping.items():
                if src_prof not in profiles or dst_prof not in profiles:
                    raise VoiceBundleError(
                        f"rendering.scene_reference_profiles 引用了未知 profile: {src_prof}->{dst_prof}"
                    )
        for prof_name in doc.rendering.profile_sampling_overrides:
            if prof_name not in profiles:
                raise VoiceBundleError(f"rendering.profile_sampling_overrides 引用了未知 profile: {prof_name}")
        rendering = VoiceRendering(
            scene_catalog=SCENE_CATALOG_ID,
            default_scene=default_scene,
            supported_scenes=scenes,
            scene_reference_profiles={k: dict(v) for k, v in doc.rendering.scene_reference_profiles.items()},
            profile_sampling_overrides={
                k: ProfileSamplingOverride(top_k=v.top_k, top_p=v.top_p, temperature=v.temperature, pace=v.pace)
                for k, v in doc.rendering.profile_sampling_overrides.items()
            },
        )

    inference: Optional[BundleInference] = None
    if doc.inference is not None:
        supported = set(rendering.supported_scenes) if rendering is not None else known_scenes
        try:
            inference = parse_bundle_inference(doc.inference, set(profiles), supported)
        except ValueError as exc:
            raise VoiceBundleError(f"语音包推理覆盖无效: {exc}") from exc

    return VoiceBundle(
        bundle_id=doc.bundle_id.strip(),
        display_name=(doc.display_name or doc.bundle_id).strip(),
        manifest_path=manifest_path,
        model=model,
        default_profile=default_profile,
        profiles=profiles,
        schema_version=doc.schema_version,
        strict_contract=strict,
        rendering=rendering,
        inference=inference,
    )
