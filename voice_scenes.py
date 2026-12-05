"""语音合成场景目录与推理参数变换。"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping, Protocol, Self


SCENE_CATALOG_ID = "vdp-scene-v1"


class SceneName(StrEnum):
    """训练管线与运行时共同支持的五种合成场景。"""

    SPEECH = "speech"
    SINGING = "singing"
    AUDIOBOOK = "audiobook"
    ASMR = "asmr"
    STAGE = "stage"


SCENE_ORDER = (
    SceneName.SPEECH,
    SceneName.SINGING,
    SceneName.AUDIOBOOK,
    SceneName.ASMR,
    SceneName.STAGE,
)


class SceneInference(Protocol):
    """场景变换所需的最小推理配置接口。"""

    top_k: int
    top_p: float
    temperature: float
    speed_factor: float

    def model_copy(
        self,
        *,
        update: Mapping[str, object] | None = None,
        deep: bool = False,
    ) -> Self: ...


@dataclass(frozen=True, slots=True)
class SceneProfile:
    """固定场景对采样参数与参考音频的偏好。"""

    name: SceneName
    speed_factor_scale: float
    top_k_scale: float
    top_p_delta: float
    temperature_scale: float
    preferred_clusters: tuple[str, ...]
    description: str
    capability_note: str = ""


_SCENE_PROFILES = {
    SceneName.SPEECH: SceneProfile(
        name=SceneName.SPEECH,
        speed_factor_scale=1.0,
        top_k_scale=1.0,
        top_p_delta=0.0,
        temperature_scale=1.0,
        preferred_clusters=("conversational", "calm_soft"),
        description="自然日常对话，默认场景。",
    ),
    SceneName.SINGING: SceneProfile(
        name=SceneName.SINGING,
        speed_factor_scale=1.0,
        top_k_scale=0.90,
        top_p_delta=-0.01,
        temperature_scale=0.95,
        preferred_clusters=("singing", "calm_soft", "conversational"),
        description="配合演唱参考的保守声乐表达与母带。",
        capability_note="纯文本 TTS 不会生成旋律；需要演唱参考或 RVC 声线转换。",
    ),
    SceneName.AUDIOBOOK: SceneProfile(
        name=SceneName.AUDIOBOOK,
        speed_factor_scale=0.98,
        top_k_scale=0.90,
        top_p_delta=-0.01,
        temperature_scale=0.95,
        preferred_clusters=("calm_soft", "conversational"),
        description="稳定、略慢的连续叙述。",
    ),
    SceneName.ASMR: SceneProfile(
        name=SceneName.ASMR,
        speed_factor_scale=0.97,
        top_k_scale=0.90,
        top_p_delta=-0.02,
        temperature_scale=0.92,
        preferred_clusters=("calm_soft", "whisper"),
        description="保留呼吸与微动态的轻柔近距离表达。",
    ),
    SceneName.STAGE: SceneProfile(
        name=SceneName.STAGE,
        speed_factor_scale=1.02,
        top_k_scale=1.0,
        top_p_delta=0.0,
        temperature_scale=1.0,
        preferred_clusters=("bright_playful", "conversational"),
        description="更具投射感和戏剧性的舞台表达。",
    ),
}


def scene_profile(scene: SceneName | str) -> SceneProfile:
    """按稳定 ID 读取场景配置。"""
    name = scene if isinstance(scene, SceneName) else SceneName(scene.strip().lower())
    return _SCENE_PROFILES[name]


def apply_scene(inference: SceneInference, scene: SceneName | str) -> SceneInference:
    """返回叠加场景缩放后的新推理配置副本。"""
    profile = scene_profile(scene)
    updates = {
        "speed_factor": max(0.5, min(2.0, inference.speed_factor * profile.speed_factor_scale)),
        "top_k": max(1, min(100, round(inference.top_k * profile.top_k_scale))),
        "top_p": max(0.01, min(1.0, inference.top_p + profile.top_p_delta)),
        "temperature": max(0.01, min(2.0, inference.temperature * profile.temperature_scale)),
    }
    return inference.model_copy(update=updates, deep=True)
