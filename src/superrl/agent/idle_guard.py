"""Layer 0: per-run anti-idle fuse for packaging loops and repeated probes.

Hot-path only: read/write ``.idle_guard.json`` under the worker run dir.
Execution guard for repeated commands and environment stalls.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from superrl.runtime import fsutil

IDLE_GUARD_BLOCK_MARKER = "idle_guard: blocked"
STATE_FILENAME = ".idle_guard.json"

_PACKAGING_CMD_RE = re.compile(r"\b(?:apt-get|apt|dpkg)\b", re.I)
_PACKAGING_WORKAROUND_RE = re.compile(
    r"resolv\.conf|sources\.list|\bapt-get\b|\bapt\s+(?:install|update|upgrade|dist-upgrade)\b|"
    r"\bdpkg\s+-i\b|\bmirrors\.",
    re.I,
)
_METASPLOIT_INSTALL_RE = re.compile(
    r"(?:apt-get|apt)\b[\s\S]{0,80}\bmetasploit|\binstall\b[\s\S]{0,80}\bmetasploit",
    re.I,
)
_MSF_PROBE_RE = re.compile(
    r"\b(?:which|type|command\s+-v)\s+msfconsole\b|\bmsfconsole\b",
    re.I,
)
_NETWORK_FAIL_RE = re.compile(
    r"Temporary failure resolving|could not resolve host|unable to resolve host|"
    r"x509: certificate signed by unknown authority|certificate signed by unknown authority|"
    r"Failed to fetch",
    re.I,
)
_NOT_FOUND_RE = re.compile(r"not found|no such file|command not found", re.I)


@dataclass
class IdleGuardDecision:
    blocked: bool
    reason: str = ""
    message: str = ""


@dataclass
class IdleGuardState:
    recent_commands: list[str] = field(default_factory=list)
    packaging_network_strikes: int = 0
    packaging_blocked: bool = False
    msf_missing: bool = False


def normalize_command(command: str) -> str:
    return " ".join(command.strip().split())


def split_tool_output(output: Any) -> tuple[str, str, int | None]:
    """Best-effort stdout/stderr/exit_code from an exec_command tool result."""

    if isinstance(output, dict):
        stdout = output.get("stdout") or output.get("stdout_preview") or output.get("output") or ""
        stderr = output.get("stderr") or output.get("stderr_preview") or ""
        code = output.get("exit_code")
        return str(stdout), str(stderr), code if isinstance(code, int) else None
    if not isinstance(output, str):
        return str(output), "", None
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return output, "", None
    if isinstance(parsed, dict):
        stdout = parsed.get("stdout") or parsed.get("stdout_preview") or parsed.get("output") or ""
        stderr = parsed.get("stderr") or parsed.get("stderr_preview") or ""
        code = parsed.get("exit_code")
        combined_stdout = str(stdout) if stdout else output
        if stdout or stderr:
            return str(stdout), str(stderr), code if isinstance(code, int) else None
        return combined_stdout, "", code if isinstance(code, int) else None
    return output, "", None


def precheck_command(
    run_dir: Path,
    command: str,
    *,
    enabled: bool | None = None,
) -> IdleGuardDecision:
    if not _is_enabled(enabled):
        return IdleGuardDecision(blocked=False)
    state = load_state(run_dir)
    settings = _settings()
    normalized = normalize_command(command)
    if not normalized:
        return IdleGuardDecision(blocked=False)

    if state.packaging_blocked and _PACKAGING_WORKAROUND_RE.search(normalized):
        return _block(
            "packaging_network_failure",
            "Packaging/DNS/TLS already failed in this run. Do not retry apt/curl installs, "
            "do not edit resolv.conf or sources.list, and do not chase another mirror. "
            "Call finish_task(success=false) (or finish_scan) describing the environment gap.",
        )
    if state.msf_missing and _METASPLOIT_INSTALL_RE.search(normalized):
        return _block(
            "msf_missing",
            "msfconsole is not in this sandbox image. Do not apt-get install "
            "metasploit-framework. Continue with tools already on PATH, write_script/"
            "run_script, or finish_task(success=false) if the remaining path requires it.",
        )
    streak = _trailing_streak(state.recent_commands, normalized)
    if streak >= max(1, settings.anti_idle_repeat_limit - 1):
        return _block(
            "repeated_command",
            "This exact command already ran repeatedly. Do not replay it. Change approach "
            "or call finish_task(success=false) / finish_scan with what was already tried.",
        )
    return IdleGuardDecision(blocked=False)


def observe_command_result(
    run_dir: Path,
    command: str,
    stdout: str = "",
    stderr: str = "",
    exit_code: int | None = None,
    *,
    enabled: bool | None = None,
) -> IdleGuardState:
    if not _is_enabled(enabled):
        return load_state(run_dir)
    state = load_state(run_dir)
    settings = _settings()
    normalized = normalize_command(command)
    if not normalized:
        return state

    combined = f"{stdout}\n{stderr}"
    if _is_packaging_cmd(normalized) and _NETWORK_FAIL_RE.search(combined):
        state.packaging_network_strikes += 1
        if state.packaging_network_strikes >= max(1, settings.anti_idle_dns_strikes):
            state.packaging_blocked = True
    if _msf_missing_from_result(normalized, stdout, stderr, exit_code):
        state.msf_missing = True

    state.recent_commands.append(normalized)
    state.recent_commands = state.recent_commands[-8:]
    save_state(run_dir, state)
    return state


def load_state(run_dir: Path) -> IdleGuardState:
    path = _state_path(run_dir)
    if not fsutil.exists(path):
        return IdleGuardState()
    try:
        payload = json.loads(fsutil.read_text(path))
    except (OSError, json.JSONDecodeError):
        return IdleGuardState()
    if not isinstance(payload, dict):
        return IdleGuardState()
    recent = payload.get("recent_commands") or []
    if not isinstance(recent, list):
        recent = []
    return IdleGuardState(
        recent_commands=[str(item) for item in recent if isinstance(item, str)],
        packaging_network_strikes=int(payload.get("packaging_network_strikes") or 0),
        packaging_blocked=bool(payload.get("packaging_blocked")),
        msf_missing=bool(payload.get("msf_missing")),
    )


def save_state(run_dir: Path, state: IdleGuardState) -> None:
    path = _state_path(run_dir)
    fsutil.mkdir(path.parent, parents=True, exist_ok=True)
    fsutil.write_text(path, json.dumps(asdict(state), ensure_ascii=False, indent=2) + "\n")


def _block(reason: str, detail: str) -> IdleGuardDecision:
    message = f"{IDLE_GUARD_BLOCK_MARKER}. reason={reason}. {detail}"
    return IdleGuardDecision(blocked=True, reason=reason, message=message)


def _state_path(run_dir: Path) -> Path:
    return Path(run_dir) / STATE_FILENAME


def _is_enabled(enabled: bool | None) -> bool:
    if enabled is not None:
        return enabled
    return _settings().anti_idle


def _settings():
    from superrl.runtime.settings import Settings

    return Settings.from_env()


def _is_packaging_cmd(command: str) -> bool:
    return bool(_PACKAGING_CMD_RE.search(command))


def _trailing_streak(recent: list[str], command: str) -> int:
    streak = 0
    for item in reversed(recent):
        if item == command:
            streak += 1
        else:
            break
    return streak


def _msf_missing_from_result(
    command: str,
    stdout: str,
    stderr: str,
    exit_code: int | None,
) -> bool:
    if _METASPLOIT_INSTALL_RE.search(command):
        return False
    if not _MSF_PROBE_RE.search(command):
        return False
    combined = f"{stdout}\n{stderr}"
    if exit_code not in (None, 0):
        return True
    if "which" in command.lower() and not stdout.strip():
        return True
    return bool(_NOT_FOUND_RE.search(combined))
