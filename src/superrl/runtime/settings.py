from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_agents_runtime_applied: bool | None = None


def load_project_dotenv() -> None:
    load_dotenv(Path(os.environ.get("SUPERRL_ENV_FILE", ".env")), override=False)


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_string(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


@dataclass(frozen=True)
class Settings:
    workspace_dir: Path
    container_name: str = "superrl-kali"
    sandbox_image: str = "superrl-kali:local"
    sandbox_enable_caido: bool = False
    sandbox_enable_global_proxy: bool = False
    sandbox_default_timeout_seconds: int = 60
    max_finish_task_summary_chars: int = 600
    workspace_index_recent: int = 8
    workspace_index_log_tail: int = 15
    max_workspace_read_chars: int = 32_000
    max_workspace_write_chars: int = 80_000
    agent_model: str | None = None
    orchestrator_max_turns: int = 50
    worker_max_turns: int = 100
    report_writer_max_turns: int = 16
    worker_handoff_max_turns: int = 30
    orchestrator_handoff_max_turns: int = 30
    max_turn_failures_before_abort: int = 2
    # Stage C0: worker L0 micro_compact (orch stays off by default).
    compact_workers: bool = True
    compact_keep_recent: int = 5
    compact_min_chars: int = 120
    # C0 companion: code-built working spine (book §2.6 status bar) at input tail.
    spine_workers: bool = True
    spine_max_chars: int = 900
    # U4b: soft-reject oversized shell heredocs in exec_command (args enter L0 history).
    heredoc_guard: bool = True
    heredoc_guard_max_chars: int = 8_192
    # Layer 0: per-run fuse against apt/DNS loops and identical command replay.
    anti_idle: bool = True
    anti_idle_repeat_limit: int = 3
    anti_idle_dns_strikes: int = 2
    # Agents SDK tracing posts to platform.openai.com; OpenAI-compatible keys (Watt, etc.)
    # produce noisy non-fatal 401s. Default off; set SUPERRL_DISABLE_TRACING=0 to enable.
    disable_tracing: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        load_project_dotenv()
        root = Path.cwd()
        settings = cls(
            workspace_dir=_env_path("SUPERRL_WORKSPACE_DIR", root / "workspace"),
            container_name=os.environ.get("SUPERRL_CONTAINER_NAME", "superrl-kali"),
            sandbox_image=os.environ.get("SUPERRL_SANDBOX_IMAGE", "superrl-kali:local"),
            sandbox_enable_caido=_env_bool("SUPERRL_SANDBOX_ENABLE_CAIDO", False),
            sandbox_enable_global_proxy=_env_bool("SUPERRL_SANDBOX_ENABLE_GLOBAL_PROXY", False),
            sandbox_default_timeout_seconds=_env_int("SUPERRL_SANDBOX_DEFAULT_TIMEOUT_SECONDS", 60),
            max_finish_task_summary_chars=_env_int("SUPERRL_MAX_FINISH_TASK_SUMMARY_CHARS", 600),
            workspace_index_recent=_env_int("SUPERRL_WORKSPACE_INDEX_RECENT", 8),
            workspace_index_log_tail=_env_int("SUPERRL_WORKSPACE_INDEX_LOG_TAIL", 15),
            max_workspace_read_chars=_env_int("SUPERRL_MAX_WORKSPACE_READ_CHARS", 32_000),
            max_workspace_write_chars=_env_int("SUPERRL_MAX_WORKSPACE_WRITE_CHARS", 80_000),
            agent_model=_env_optional_string("SUPERRL_MODEL"),
            orchestrator_max_turns=_env_int("SUPERRL_ORCHESTRATOR_MAX_TURNS", 24),
            worker_max_turns=_env_int("SUPERRL_WORKER_MAX_TURNS", 24),
            report_writer_max_turns=_env_int("SUPERRL_REPORT_WRITER_MAX_TURNS", 16),
            worker_handoff_max_turns=_env_int("SUPERRL_WORKER_HANDOFF_MAX_TURNS", 3),
            orchestrator_handoff_max_turns=_env_int("SUPERRL_ORCHESTRATOR_HANDOFF_MAX_TURNS", 3),
            max_turn_failures_before_abort=_env_int("SUPERRL_MAX_TURN_FAILURES_BEFORE_ABORT", 2),
            compact_workers=_env_bool("SUPERRL_COMPACT_WORKERS", True),
            compact_keep_recent=_env_int("SUPERRL_COMPACT_KEEP_RECENT", 5),
            compact_min_chars=_env_int("SUPERRL_COMPACT_MIN_CHARS", 120),
            spine_workers=_env_bool("SUPERRL_SPINE_WORKERS", True),
            spine_max_chars=_env_int("SUPERRL_SPINE_MAX_CHARS", 900),
            heredoc_guard=_env_bool("SUPERRL_HEREDOC_GUARD", True),
            heredoc_guard_max_chars=_env_int("SUPERRL_HEREDOC_GUARD_MAX_CHARS", 8_192),
            anti_idle=_env_bool("SUPERRL_ANTI_IDLE", True),
            anti_idle_repeat_limit=_env_int("SUPERRL_ANTI_IDLE_REPEAT_LIMIT", 3),
            anti_idle_dns_strikes=_env_int("SUPERRL_ANTI_IDLE_DNS_STRIKES", 2),
            disable_tracing=_env_bool("SUPERRL_DISABLE_TRACING", True),
        )
        settings.apply_agents_sdk_runtime()
        return settings

    def apply_agents_sdk_runtime(self) -> None:
        """Apply process-global Agents SDK knobs (idempotent for same disable flag)."""

        global _agents_runtime_applied
        if _agents_runtime_applied is self.disable_tracing:
            return
        # Keep SDK env flag in sync so providers that only read the env also stay quiet.
        os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1" if self.disable_tracing else "0"
        from agents import set_tracing_disabled

        set_tracing_disabled(self.disable_tracing)
        _agents_runtime_applied = self.disable_tracing

    def ensure_directories(self) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
