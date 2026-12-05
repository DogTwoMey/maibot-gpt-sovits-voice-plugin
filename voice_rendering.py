"""将语音包、表达场景和情感指令解析为可复验的多后端推理计划。"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

import json
import re
import secrets

from pydantic import ValidationError

from .config_models import InferenceConfig
from .voice_language import validate_voice_language
from .voice_scenes import apply_scene, scene_profile

if TYPE_CHECKING:
    from .voice_bundle import VoiceBundle, VoiceReference


_LEADING_PUNCTUATION = re.compile(r"^[\s，。！？、；：,.!?;:…—~～]+")
_DEFAULT_TEXT_REPLACEMENTS: Dict[str, str] = {
    "德蕾琪娜·挽昼": "德蕾琪娜挽昼",
    "德蕾琪娜・挽昼": "德蕾琪娜挽昼",
    "艾尔妲·挽昼": "艾尔妲挽昼",
    "林德薇恩·挽昼": "林德薇恩挽昼",
}
_SPLIT_METHODS = {"cut0", "cut1", "cut2", "cut3", "cut4", "cut5"}
_SENTENCE_RE = re.compile(
    r"[\s\S]+?(?:[。！？!?]+[\"'”’」』）)]*|(?<!\.)\.(?!\.|\d|[A-Za-z])|\n+|$)"
)


@dataclass(frozen=True)
class EmotionSegment:
    text: str
    profile: str
    pace: float = 1.0
    emotion_vector: Optional[Tuple[float, ...]] = None
    instruct_text: str = ""


def _spoken_units(text: str) -> int:
    """估算口语有效音节数：1 个中日韩字符计 1，1 个拉丁单词计 1。"""
    cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    words = len(re.findall(r"[A-Za-z0-9]+", text))
    return cjk + words


def emotion_sentences(text: str) -> List[str]:
    """按句末终结标点切分完整句，避免把省略号、缩写或少于 4 音节的短叹词切成碎句。"""
    phrases: List[str] = []
    pending = ""
    for match in _SENTENCE_RE.finditer(text):
        phrase = match.group(0)
        if not phrase:
            continue
        if _spoken_units(phrase) < 4 and phrases:
            phrases[-1] += phrase
        else:
            pending += phrase
            if _spoken_units(pending) >= 4:
                phrases.append(pending)
                pending = ""
    if pending:
        if phrases:
            phrases[-1] += pending
        else:
            phrases.append(pending)
    return phrases


def parse_emotion_segments(value: Any, text: str, allowed_profiles: List[str]) -> Tuple[EmotionSegment, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= 32:
        raise ValueError("segments 必须包含 1 到 32 个语义片段")
    segments: List[EmotionSegment] = []
    for item in value:
        if not isinstance(item, dict) or set(item) - {"text", "profile", "pace"}:
            raise ValueError("语义片段必须是 text/profile/pace 对象")
        content, profile, pace = item.get("text"), item.get("profile"), item.get("pace", 1.0)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("语义片段 text 必须是非空原文")
        if len(value) > 1 and _spoken_units(content) < 4:
            raise ValueError("语义片段过短，短语气词应与相邻句子连读")
        if not isinstance(profile, str) or profile not in allowed_profiles:
            raise ValueError("语义片段 profile 不在自动情绪白名单中")
        if type(pace) not in {float, int} or not 0.9 <= pace <= 1.1:
            raise ValueError("语义片段 pace 必须位于 [0.9, 1.1]")
        segments.append(EmotionSegment(content, profile, float(pace)))
    if "".join(segment.text for segment in segments) != text:
        raise ValueError("语义片段必须按顺序完整覆盖回复原文，不得改写或遗漏")
    return tuple(segments)


@dataclass(frozen=True)
class BundleInference:
    """语音包声明的推理覆盖与专名读音词典。"""

    defaults: Dict[str, Any] = field(default_factory=dict)
    profiles: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    scenes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    text_replacements: Optional[Dict[str, str]] = None

    def apply(self, inference: InferenceConfig, profile: str, scene: str) -> InferenceConfig:
        values = inference.model_dump()
        values.update(self.defaults)
        values.update(self.profiles.get(profile, {}))
        values.update(self.scenes.get(scene, {}))
        return InferenceConfig.model_validate(values)


def _parse_overrides(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict) or set(value) - set(InferenceConfig.model_fields):
        raise ValueError(f"{label} 包含未知推理字段或不是对象")
    defaults = InferenceConfig().model_dump()
    try:
        parsed = InferenceConfig.model_validate({**defaults, **value})
    except ValidationError as exc:
        raise ValueError(f"{label} 参数校验失败: {exc}") from exc
    if parsed.text_split_method not in _SPLIT_METHODS:
        raise ValueError(f"{label}.text_split_method 不受支持")
    dumped = parsed.model_dump()
    return {key: dumped[key] for key in value}


def parse_bundle_inference(value: Any, profile_names: set[str], scenes: set[str]) -> BundleInference:
    if not isinstance(value, dict) or set(value) - {"defaults", "profiles", "scenes", "text_replacements"}:
        raise ValueError("inference 必须是 defaults/profiles/scenes/text_replacements 对象")
    defaults = _parse_overrides(value.get("defaults", {}), "inference.defaults")
    groups: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name, allowed in (("profiles", profile_names), ("scenes", scenes)):
        raw = value.get(name, {})
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError(f"inference.{name} 包含未声明名称或不是对象")
        groups[name] = {key: _parse_overrides(item, f"inference.{name}.{key}") for key, item in raw.items()}
    replacements = value.get("text_replacements")
    if "text_replacements" in value:
        if not isinstance(replacements, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) for k, v in replacements.items()
        ):
            raise ValueError("inference.text_replacements 必须是非空文本键到文本值的对象")
        replacements = dict(replacements)
    return BundleInference(defaults, groups["profiles"], groups["scenes"], replacements)


def normalize_synthesis_text(text: str, replacements: Optional[Mapping[str, str]] = None) -> str:
    """规范起音标点与角色专名间隔号。"""
    normalized = str(text or "").strip()
    active_map = {**_DEFAULT_TEXT_REPLACEMENTS, **(dict(replacements) if replacements else {})}
    if active_map:
        pattern = re.compile("|".join(re.escape(k) for k in sorted(active_map, key=len, reverse=True)))
        normalized = pattern.sub(lambda m: active_map[m.group(0)], normalized)
    return _LEADING_PUNCTUATION.sub("", normalized).strip()


def build_tts_request(
    text: str,
    reference: VoiceReference,
    inference: InferenceConfig,
    *,
    engine_name: str = "gpt-sovits",
    emotion_vector: Optional[Tuple[float, ...]] = None,
    instruct_text: str = "",
) -> Dict[str, Any]:
    """按目标后端协议生成单句 WAV 合成请求载荷。"""
    normalized = normalize_synthesis_text(text)
    return _build_backend_payload(
        normalized,
        reference,
        inference,
        engine_name=engine_name,
        emotion_vector=emotion_vector,
        instruct_text=instruct_text,
    )


def _build_backend_payload(
    text: str,
    reference: VoiceReference,
    inference: InferenceConfig,
    *,
    engine_name: str = "gpt-sovits",
    emotion_vector: Optional[Tuple[float, ...]] = None,
    instruct_text: str = "",
) -> Dict[str, Any]:
    if engine_name == "indextts2":
        payload: Dict[str, Any] = {
            "text": text,
            "spk_audio_path": str(reference.audio_path),
            "speed": inference.speed_factor,
            "media_type": "wav",
        }
        if emotion_vector is not None:
            payload["emo_vector"] = list(emotion_vector)
        if instruct_text:
            payload["emo_text"] = instruct_text
        return payload

    if engine_name == "cosyvoice3":
        return {
            "tts_text": text,
            "prompt_text": reference.prompt_text,
            "prompt_wav": str(reference.audio_path),
            "instruct_text": instruct_text,
            "speed": inference.speed_factor,
            "stream": False,
            "media_type": "wav",
        }

    return {
        "text": text,
        "text_lang": inference.text_language,
        "ref_audio_path": str(reference.audio_path),
        "aux_ref_audio_paths": [],
        "prompt_text": reference.prompt_text,
        "prompt_lang": reference.language,
        "top_k": inference.top_k,
        "top_p": inference.top_p,
        "temperature": inference.temperature,
        "text_split_method": inference.text_split_method,
        "batch_size": inference.batch_size,
        "batch_threshold": inference.batch_threshold,
        "split_bucket": inference.split_bucket,
        "speed_factor": inference.speed_factor,
        "fragment_interval": inference.fragment_interval,
        "seed": inference.seed,
        "media_type": "wav",
        "streaming_mode": False,
        "parallel_infer": inference.parallel_infer,
        "repetition_penalty": inference.repetition_penalty,
        "sample_steps": 32,
        "super_sampling": False,
    }


@dataclass(frozen=True)
class RenderingPlan:
    """持有本次实际请求与可复验审计摘要。"""

    request_json: str
    audit_json: str

    def request(self) -> Dict[str, Any]:
        return json.loads(self.request_json)

    def audit(self) -> Dict[str, Any]:
        return json.loads(self.audit_json)


def build_rendering_plan(
    text: str,
    bundle: VoiceBundle,
    inference: InferenceConfig,
    profile: str,
    scene: str,
    *,
    sox_scene: Optional[str] = None,
    sox_bits: Optional[int] = None,
    pace: float = 1.0,
    emotion_vector: Optional[Tuple[float, ...]] = None,
    instruct_text: str = "",
) -> RenderingPlan:
    """解析参考音频、场景缩放、专名读音与后端参数，产出不可变推理计划。"""
    scene_id = scene_profile(scene).name.value
    if scene_id not in bundle.supported_scenes:
        raise ValueError(f"语音包不支持 scene={scene_id!r}")
    reference = bundle.require_profile(profile)
    effective = apply_scene(bundle.apply_profile_sampling(inference, profile), scene_id)
    if bundle.inference is not None:
        effective = bundle.inference.apply(effective, profile, scene_id)
    if not 0.9 <= pace <= 1.1:
        raise ValueError("pace 必须位于 [0.9, 1.1]")
    effective = effective.model_copy(update={"speed_factor": max(0.5, min(2.0, effective.speed_factor * pace))})
    if effective.seed == -1:
        effective = effective.model_copy(update={"seed": secrets.randbelow(2**32)})

    replacements = bundle.inference.text_replacements if bundle.inference is not None else None
    normalized = normalize_synthesis_text(text, replacements)
    if not normalized:
        raise ValueError("待合成文本为空")

    language = bundle.require_profile(bundle.default_profile).language
    validate_voice_language(normalized, language)
    if language in {"ja", "en", "ko"}:
        effective = effective.model_copy(update={"text_language": "en" if language == "en" else "all_" + language})

    request = _build_backend_payload(
        normalized,
        reference,
        effective,
        engine_name=bundle.engine_name,
        emotion_vector=emotion_vector,
        instruct_text=instruct_text.strip(),
    )
    excluded_keys = {
        "text", "tts_text", "prompt_text", "ref_audio_path",
        "spk_audio_path", "prompt_wav", "aux_ref_audio_paths",
    }
    parameters = {k: v for k, v in request.items() if k not in excluded_keys}
    audit = {
        "bundle_id": bundle.bundle_id,
        "engine": bundle.engine_name,
        "model_version": bundle.model.version,
        "gpt_sha256": bundle.model.gpt_sha256,
        "sovits_sha256": bundle.model.sovits_sha256,
        "reference_sha256": reference.audio_sha256,
        "reference_text_sha256": sha256(reference.prompt_text.encode("utf-8")).hexdigest(),
        "text_sha256": sha256(normalized.encode("utf-8")).hexdigest(),
        "profile": profile,
        "scene": scene_id,
        "parameters": parameters,
        "sox": {"scene": sox_scene, "bits": sox_bits},
    }
    audit["request_sha256"] = sha256(_canonical_json(audit).encode("utf-8")).hexdigest()
    return RenderingPlan(_canonical_json(request), _canonical_json(audit))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
