from __future__ import annotations

import os

from agents.tracing import get_trace_provider

from superrl.runtime import settings as settings_mod
from superrl.runtime.settings import Settings


def test_disable_tracing_default_and_applies(monkeypatch):
    monkeypatch.delenv("SUPERRL_DISABLE_TRACING", raising=False)
    monkeypatch.delenv("OPENAI_AGENTS_DISABLE_TRACING", raising=False)
    monkeypatch.setattr(settings_mod, "load_project_dotenv", lambda: None)
    settings_mod._agents_runtime_applied = None

    settings = Settings.from_env()
    assert settings.disable_tracing is True
    assert os.environ.get("OPENAI_AGENTS_DISABLE_TRACING") == "1"
    assert get_trace_provider()._disabled is True


def test_disable_tracing_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("SUPERRL_DISABLE_TRACING", "0")
    settings_mod._agents_runtime_applied = None

    settings = Settings.from_env()
    assert settings.disable_tracing is False
    assert os.environ.get("OPENAI_AGENTS_DISABLE_TRACING") == "0"
    assert get_trace_provider()._disabled is False
