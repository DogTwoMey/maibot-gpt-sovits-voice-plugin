"""测试加载器：按 MaiBot Runner 的包方式加载插件入口。"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Iterator

import sys

import pytest


PLUGIN_DIR = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "dogtwomey_gpt_sovits_voice_plugin_tests"


def _load_plugin_package() -> ModuleType:
    """以支持相对导入的临时包名加载 plugin.py。"""

    existing = sys.modules.get(PACKAGE_NAME)
    if existing is not None:
        return existing
    spec = spec_from_file_location(
        PACKAGE_NAME,
        PLUGIN_DIR / "plugin.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("无法创建插件测试模块 spec")
    module = module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def plugin_module() -> Iterator[ModuleType]:
    """返回已加载的插件包入口。"""

    module = _load_plugin_package()
    yield module
