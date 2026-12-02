from __future__ import annotations

import argparse
import json
import re
import uuid
from pathlib import Path
from typing import Any, Protocol

from superrl.runtime import fsutil
from superrl.runtime.models import (
    RISK_LEVELS,
    AgentResult,
    AssessmentResult,
    RiskLevel,
    ScopePolicy,
    ValidationError,
)
from superrl.runtime.workspace import (
    append_assets,
    append_findings,
    ensure_run_workspace,
    latest_findings,
    log_run,
    read_json,
    read_workspace,
    safe_run_relative_path,
    write_workspace,
)


def json_arg(value: str) -> Any:
    path = Path(value)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


class _SandboxExecResult(Protocol):
    @property
    def command(self) -> str: ...

    @property
    def exit_code(self) -> int: ...

    @property
    def stdout(self) -> str: ...

    @property
    def stderr(self) -> str: ...


class SandboxExecutor(Protocol):
    async def exec(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        user: str | None = None,
    ) -> _SandboxExecResult:
        """Execute a command in a sandbox and return captured output."""


HOST_PATH_PATTERNS = (
    re.compile(r"(^|\s)/home/"),
    re.compile(r"(^|\s)/mnt/[A-Za-z]/"),
    re.compile(r"(^|\s)[A-Za-z]:\\"),
    re.compile(r"(^|\s)\\\\"),
)
MAX_PREVIEW_CHARS = 2_000


def _preview(text: str, *, limit: int = MAX_PREVIEW_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[TRUNCATED]"


def _new_call_id(prefix: str = "ex") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _relative(run_dir: Path, path: Path) -> str:
    return path.relative_to(ensure_run_workspace(run_dir)).as_posix()


def _load_scope(run_dir: Path) -> ScopePolicy:
    return ScopePolicy.from_mapping(read_json(ensure_run_workspace(run_dir) / "scope.json"))


def _reject_host_paths(command: str) -> None:
    for pattern in HOST_PATH_PATTERNS:
        if pattern.search(command):
            raise ValidationError("commands may not reference host filesystem paths")


def validate_command_policy(
    *,
    scope: ScopePolicy,
    timeout_seconds: int,
    risk: RiskLevel,
) -> None:
    if risk not in RISK_LEVELS:
        raise ValidationError(f"risk must be one of {sorted(RISK_LEVELS)}")
    if timeout_seconds < 1 or timeout_seconds > scope.max_command_seconds:
        raise ValidationError("timeout_seconds exceeds scope.max_command_seconds")
    if risk == "active" and not scope.allow_active_scanning:
        raise ValidationError("active scanning is disabled by scope.json")
    if risk == "intrusive" and not scope.allow_intrusive:
        raise ValidationError("intrusive actions are disabled by scope.json")


async def exec_command(
    *,
    run_dir: Path,
    sandbox: SandboxExecutor,
    command: str,
    timeout_seconds: int | None = None,
    risk: RiskLevel = "read_only",
    call_id: str | None = None,
) -> dict[str, Any]:
    resolved_run = ensure_run_workspace(run_dir)
    if not command.strip():
        raise ValidationError("command must be non-empty")
    _reject_host_paths(command)
    scope = _load_scope(resolved_run)
    actual_timeout = timeout_seconds or min(60, scope.max_command_seconds)
    validate_command_policy(scope=scope, timeout_seconds=actual_timeout, risk=risk)

    from superrl.agent.idle_guard import observe_command_result, precheck_command

    guard = precheck_command(resolved_run, command)
    actual_call_id = call_id or _new_call_id("ex")
    artifact_dir = resolved_run / "artifacts" / "exec_command" / actual_call_id
    fsutil.mkdir(artifact_dir, parents=True, exist_ok=False)
    command_path = artifact_dir / "command.txt"
    stdout_path = artifact_dir / "stdout.txt"
    stderr_path = artifact_dir / "stderr.txt"
    result_path = artifact_dir / "result.json"

    fsutil.write_text(command_path, command + "\n")
    if guard.blocked:
        fsutil.write_text(stdout_path, "")
        fsutil.write_text(stderr_path, guard.message + "\n")
        artifacts = {
            "command": _relative(resolved_run, command_path),
            "stdout": _relative(resolved_run, stdout_path),
            "stderr": _relative(resolved_run, stderr_path),
        }
        payload: dict[str, Any] = {
            "call_id": actual_call_id,
            "command": command,
            "risk": risk,
            "timeout_seconds": actual_timeout,
            "exit_code": 1,
            "success": False,
            "blocked": True,
            "block_reason": guard.reason,
            "artifacts": artifacts,
            "stdout_preview": "",
            "stderr_preview": _preview(guard.message),
        }
        fsutil.write_text(result_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        artifacts["result"] = _relative(resolved_run, result_path)
        log_run(
            resolved_run,
            "idle_guard_blocked",
            {
                "call_id": actual_call_id,
                "reason": guard.reason,
                "command": command,
            },
        )
        return payload

    result = await sandbox.exec(command, timeout_seconds=actual_timeout)
    observe_command_result(
        resolved_run,
        command,
        stdout=result.stdout,
        stderr=result.stderr,
        exit_code=result.exit_code,
    )
    fsutil.write_text(stdout_path, result.stdout)
    fsutil.write_text(stderr_path, result.stderr)

    artifacts = {
        "command": _relative(resolved_run, command_path),
        "stdout": _relative(resolved_run, stdout_path),
        "stderr": _relative(resolved_run, stderr_path),
    }
    payload: dict[str, Any] = {
        "call_id": actual_call_id,
        "command": command,
        "risk": risk,
        "timeout_seconds": actual_timeout,
        "exit_code": result.exit_code,
        "success": result.exit_code == 0,
        "artifacts": artifacts,
        "stdout_preview": _preview(result.stdout),
        "stderr_preview": _preview(result.stderr),
    }
    fsutil.write_text(result_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    artifacts["result"] = _relative(resolved_run, result_path)
    log_run(
        resolved_run,
        "exec_command",
        {
            "call_id": actual_call_id,
            "exit_code": result.exit_code,
            "risk": risk,
            "artifacts": payload["artifacts"],
        },
    )
    return payload


def record_sdk_shell_output(
    run_dir: Path,
    raw_input: str,
    output: str,
    *,
    call_id: str | None = None,
) -> dict[str, str]:
    resolved_run = ensure_run_workspace(run_dir)
    actual_call_id = call_id or _new_call_id("ex")
    artifact_dir = resolved_run / "artifacts" / "exec_command" / actual_call_id
    fsutil.mkdir(artifact_dir, parents=True, exist_ok=False)

    command = raw_input
    try:
        parsed = json.loads(raw_input)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("cmd"), str):
        command = parsed["cmd"]

    fsutil.write_text(artifact_dir / "raw_input.json", raw_input + "\n")
    fsutil.write_text(artifact_dir / "command.txt", command + "\n")
    fsutil.write_text(artifact_dir / "stdout.txt", output)
    fsutil.write_text(artifact_dir / "stderr.txt", "")

    artifacts = {
        "raw_input": _relative(resolved_run, artifact_dir / "raw_input.json"),
        "command": _relative(resolved_run, artifact_dir / "command.txt"),
        "stdout": _relative(resolved_run, artifact_dir / "stdout.txt"),
        "stderr": _relative(resolved_run, artifact_dir / "stderr.txt"),
    }
    log_run(
        resolved_run,
        "sdk_exec_command",
        {"call_id": actual_call_id, "artifacts": artifacts},
    )
    return artifacts


def _validate_task_output_path(run_dir: Path, relative_path: str) -> str:
    path = safe_run_relative_path(run_dir, relative_path)
    rel = path.relative_to(ensure_run_workspace(run_dir)).as_posix()
    if rel.startswith("artifacts/") or rel.startswith("report/"):
        return rel
    raise ValidationError("task output paths must live under artifacts/ or report/")


def finish_task(
    *,
    run_dir: Path,
    role: str,
    summary: str,
    artifacts: list[str],
    success: bool = True,
    error: str | None = None,
    max_summary_chars: int | None = None,
) -> AgentResult:
    from superrl.runtime.settings import Settings

    resolved_run = ensure_run_workspace(run_dir)
    clean_summary = summary.strip()
    if not clean_summary:
        raise ValidationError("finish_task summary must be non-empty")
    limit = (
        max_summary_chars
        if max_summary_chars is not None
        else Settings.from_env().max_finish_task_summary_chars
    )
    if limit < 1:
        raise ValidationError("max_summary_chars must be >= 1")
    if len(clean_summary) > limit:
        raise ValidationError(
            f"finish_task summary must be <= {limit} characters (got {len(clean_summary)}). "
            "Put narrative details under artifacts/ or report/; keep only outcome, counts, "
            "and evidence path pointers in summary. Task complexity does not raise this limit."
        )
    clean_artifacts = [_validate_task_output_path(resolved_run, artifact) for artifact in artifacts]
    result = AgentResult(
        role=role,
        success=success,
        summary=clean_summary,
        artifacts=clean_artifacts,
        error=error,
    )
    log_run(
        resolved_run,
        "task_finished",
        {
            "role": result.role,
            "success": result.success,
            "summary": result.summary,
            "artifacts": result.artifacts,
            "error": result.error,
        },
    )
    return result


def finish_assessment(
    *,
    run_dir: Path,
    summary: str = "Assessment completed.",
    success: bool = True,
    run_id: str | None = None,
) -> AssessmentResult:
    """Finish normally, or record a partial handoff when ``success`` is false."""

    resolved_run = ensure_run_workspace(run_dir)
    clean_summary = summary.strip()
    if not clean_summary:
        raise ValidationError("finish_assessment summary must be non-empty")
    if not success:
        report_markdown = (
            "report/final.md" if fsutil.is_file(resolved_run / "report" / "final.md") else None
        )
        report_json = (
            "report/final.json" if fsutil.is_file(resolved_run / "report" / "final.json") else None
        )
        log_run(
            resolved_run,
            "assessment_handoff",
            {
                "summary": clean_summary,
                "report_markdown": report_markdown,
                "report_json": report_json,
            },
        )
        return AssessmentResult(
            run_id=run_id or resolved_run.name,
            success=False,
            report_markdown=report_markdown,
            report_json=report_json,
            summary=clean_summary,
        )
    final_md = resolved_run / "report" / "final.md"
    final_json = resolved_run / "report" / "final.json"
    if not fsutil.is_file(final_md):
        raise ValidationError("report/final.md is required before finish_assessment")
    if not fsutil.is_file(final_json):
        raise ValidationError("report/final.json is required before finish_assessment")
    payload = read_json(final_json)
    validated_payload = payload.get("validated_findings", [])
    if not isinstance(validated_payload, list):
        raise ValidationError("final.json validated_findings must be a list")
    latest = latest_findings(resolved_run)
    for item in validated_payload:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValidationError("validated findings in final.json must include id")
        current = latest.get(item["id"])
        if current is None or current.status != "validated":
            raise ValidationError("final report may only include validated findings")
    log_run(
        resolved_run,
        "assessment_finished",
        {
            "summary": clean_summary,
            "report_markdown": "report/final.md",
            "report_json": "report/final.json",
            "validated_count": len(validated_payload),
        },
    )
    return AssessmentResult(
        run_id=run_id or resolved_run.name,
        success=True,
        report_markdown="report/final.md",
        report_json="report/final.json",
        summary=clean_summary,
    )


def add_workspace_tool_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("run_dir", type=Path)


__all__ = [
    "append_assets",
    "append_findings",
    "read_workspace",
    "write_workspace",
    "exec_command",
    "finish_task",
    "finish_assessment",
    "record_sdk_shell_output",
    "validate_command_policy",
]
