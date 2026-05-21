from __future__ import annotations

import importlib
from types import ModuleType


def load_from_module(module_path: str) -> ModuleType:
    """
    Import a plugin module for its side effects (registration).
    """

    module = importlib.import_module(module_path)
    return module
