"""插件默认配置与 SDK 组件契约测试。"""

from pathlib import Path
from typing import Any, Dict

import tomllib


def test_config_toml_matches_strong_typed_defaults(plugin_module: Any) -> None:
    """仓库配置文件与 WebUI 强类型默认值保持完全一致。"""

    plugin_dir = Path(plugin_module.__file__).resolve().parent
    with (plugin_dir / "config.toml").open("rb") as config_file:
        config_data = tomllib.load(config_file)

    assert config_data == plugin_module.GPTSoVITSVoicePlugin.build_default_config()
    assert config_data["policy"]["mode"] == "requested"


def test_components_declare_natural_reply_hooks_and_operator_commands(plugin_module: Any) -> None:
    """自然语音在发送前原子换媒体，after_send 只观察该媒体的终态。"""

    plugin = plugin_module.create_plugin()
    components = plugin.get_components()
    by_name: Dict[str, Dict[str, Any]] = {component["name"]: component for component in components}

    hook = by_name["gpt_sovits_voice_after_send"]
    assert hook["metadata"]["hook"] == "send_service.after_send"
    assert hook["metadata"]["mode"] == "blocking"
    assert hook["metadata"]["order"] == "late"
    assert hook["metadata"]["timeout_ms"] >= 1000

    replacement_hook = by_name["gpt_sovits_voice_replace_batch"]
    assert replacement_hook["metadata"]["hook"] == "send_service.after_build_message"
    assert replacement_hook["metadata"]["mode"] == "blocking"
    assert replacement_hook["metadata"]["order"] == "early"

    inbound_hook = by_name["gpt_sovits_voice_capture_inbound"]
    assert inbound_hook["metadata"]["hook"] == "chat.receive.after_process"
    assert inbound_hook["metadata"]["mode"] == "blocking"
    assert inbound_hook["metadata"]["order"] == "early"

    command_hook = by_name["gpt_sovits_voice_discard_command_context"]
    assert command_hook["metadata"]["hook"] == "chat.command.before_execute"
    assert command_hook["metadata"]["mode"] == "blocking"
    assert command_hook["metadata"]["order"] == "early"

    reply_hook = by_name["gpt_sovits_voice_prepare_replacement"]
    assert reply_hook["metadata"]["hook"] == "maisaka.reply.before_post_process"
    assert reply_hook["metadata"]["mode"] == "blocking"
    assert reply_hook["metadata"]["order"] == "late"
    assert reply_hook["metadata"]["timeout_ms"] > 1000

    for command_name in ["voice_status", "voice_test", "voice_reload"]:
        assert by_name[command_name]["metadata"]["permission"] == "operator"
        assert by_name[command_name]["metadata"]["intercept_message_level"] == 1
