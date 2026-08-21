"""vdp-scene-v1 场景参数目录测试。"""

from typing import Any

import math

import pytest


def test_scene_catalog_is_complete_and_stable(plugin_module: Any) -> None:
    scene_module = __import__(f"{plugin_module.__name__}.voice_scenes", fromlist=["voice_scenes"])

    assert scene_module.SCENE_CATALOG_ID == "vdp-scene-v1"
    assert tuple(scene.value for scene in scene_module.SCENE_ORDER) == (
        "speech",
        "singing",
        "audiobook",
        "asmr",
        "stage",
    )
    assert all(scene_module.scene_profile(scene).preferred_clusters for scene in scene_module.SCENE_ORDER)


@pytest.mark.parametrize(
    ("scene", "speed_factor", "top_k", "top_p", "temperature"),
    [
        ("speech", 1.04, 20, 0.96, 1.0),
        ("singing", 1.0, 18, 0.95, 0.95),
        ("audiobook", 0.98, 18, 0.95, 0.95),
        ("asmr", 0.97, 18, 0.94, 0.92),
        ("stage", 1.02, 20, 0.96, 1.0),
    ],
)
def test_apply_scene_matches_pipeline_catalog(
    plugin_module: Any,
    scene: str,
    speed_factor: float,
    top_k: int,
    top_p: float,
    temperature: float,
) -> None:
    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    scene_module = __import__(f"{plugin_module.__name__}.voice_scenes", fromlist=["voice_scenes"])
    original = config_module.GPTSoVITSVoicePluginConfig().inference

    result = scene_module.apply_scene(original, scene)

    assert result is not original
    assert original.speed_factor == pytest.approx(1.04)
    assert result.speed_factor == pytest.approx(speed_factor)
    assert result.top_k == top_k
    assert result.top_p == pytest.approx(top_p)
    assert result.temperature == pytest.approx(temperature)
    assert result.seed == original.seed


def test_apply_scene_rejects_invalid_input_before_copy(plugin_module: Any) -> None:
    config_module = __import__(f"{plugin_module.__name__}.config_models", fromlist=["config_models"])
    scene_module = __import__(f"{plugin_module.__name__}.voice_scenes", fromlist=["voice_scenes"])
    inference = config_module.GPTSoVITSVoicePluginConfig().inference.model_copy(update={"temperature": math.inf})

    with pytest.raises(ValueError, match="有限数值"):
        scene_module.apply_scene(inference, "speech")

    with pytest.raises(ValueError):
        scene_module.apply_scene(config_module.GPTSoVITSVoicePluginConfig().inference, "unknown")


def test_singing_profile_does_not_claim_melody_generation(plugin_module: Any) -> None:
    scene_module = __import__(f"{plugin_module.__name__}.voice_scenes", fromlist=["voice_scenes"])

    assert "不会生成旋律" in scene_module.scene_profile("singing").capability_note
