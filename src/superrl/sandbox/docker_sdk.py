"""Load the client SDK used to connect to the training environment."""

from __future__ import annotations

import importlib
from types import ModuleType


def docker_module() -> ModuleType:
    module = importlib.import_module("docker")
    if not callable(getattr(module, "from_env", None)):
        raise ImportError("Install the Python docker SDK to use the environment adapter")
    return module
