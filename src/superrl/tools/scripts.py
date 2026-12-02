from __future__ import annotations

import os
import re
import shlex
import uuid
from pathlib import Path
from typing import Any

from superrl.runtime import fsutil
from superrl.runtime.models import RunSession, ValidationError
from superrl.runtime.workspace import (
    append_jsonl,
    ensure_run_workspace,
    log_run,
    read_jsonl,
    write_json,
)
from superrl.sandbox.manager import SupportsExec
from superrl.tools import _reject_host_paths, validate_command_policy
from superrl.tools.scanner import engineering_compact_output

SCRIPT_ID_RE = re.compile(r"^sc-[0-9a-f]{8}$")
_FILENAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*\.py$")


def _now_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _relative(run_dir: Path, path: Path) -> str:
    return path.relative_to(ensure_run_workspace(run_dir)).as_posix()


def _scripts_root(run_dir: Path) -> Path:
    resolved = ensure_run_workspace(run_dir)
    root = resolved / "artifacts" / "scripts"
    fsutil.mkdir(root, parents=True, exist_ok=True)
    index = root / "index.jsonl"
    if not fsutil.exists(index):
        fsutil.write_text(index, "")
    return root


def _scripts_index(run_dir: Path) -> Path:
    return _scripts_root(run_dir) / "index.jsonl"


def _evidence_root(run_dir: Path) -> Path:
    resolved = ensure_run_workspace(run_dir)
    root = resolved / "artifacts" / "evidence"
    fsutil.mkdir(root, parents=True, exist_ok=True)
    index = root / "index.jsonl"
    if not fsutil.exists(index):
        fsutil.write_text(index, "")
    return root


def _validate_filename(filename: str) -> str:
    clean = filename.strip()
    if (
        not clean
        or "/" in clean
        or "\\" in clean
        or ".." in clean
        or Path(clean).name != clean
        or Path(clean).is_absolute()
        or not _FILENAME_RE.fullmatch(clean)
    ):
        raise ValidationError("filename must be a python basename")
    return clean


def _validate_script_id(script_id: str) -> str:
    clean = script_id.strip()
    if not SCRIPT_ID_RE.fullmatch(clean):
        raise ValidationError("script_id must look like sc-xxxxxxxx")
    return clean


def _find_script(run_dir: Path, script_id: str) -> dict[str, Any]:
    matches = [row for row in read_jsonl(_scripts_index(run_dir)) if row.get("id") == script_id]
    if not matches:
        raise ValidationError(f"unknown script_id {script_id}")
    return matches[-1]


def _unlink_if_exists(path: Path) -> None:
    if fsutil.exists(path):
        os.unlink(fsutil.extended_fs_path(path))


def write_script(
    *,
    run_dir: Path,
    content: str,
    intent: str,
    filename: str,
    script_id: str | None = None,
) -> dict[str, Any]:
    from superrl.runtime.settings import Settings

    if not isinstance(content, str) or not content:
        raise ValidationError("content must be non-empty")
    clean_intent = intent.strip()
    if not clean_intent:
        raise ValidationError("intent must be non-empty")
    clean_filename = _validate_filename(filename)
    limit = Settings.from_env().max_workspace_write_chars
    if len(content) > limit:
        raise ValidationError(
            f"content exceeds max_workspace_write_chars ({len(content)} > {limit})"
        )

    resolved = ensure_run_workspace(run_dir)
    previous: dict[str, Any] | None = None
    if script_id:
        assigned_id = _validate_script_id(script_id)
        previous = _find_script(resolved, assigned_id)
    else:
        assigned_id = _now_id("sc")

    script_dir = _scripts_root(resolved) / assigned_id
    fsutil.mkdir(script_dir, parents=True, exist_ok=True)
    if previous is not None:
        old_name = str(previous.get("filename") or "")
        if old_name and old_name != clean_filename:
            try:
                old_safe = _validate_filename(old_name)
            except ValidationError:
                old_safe = ""
            if old_safe:
                _unlink_if_exists(script_dir / old_safe)

    fsutil.write_text(script_dir / clean_filename, content)
    record = {
        "id": assigned_id,
        "filename": clean_filename,
        "intent": clean_intent,
        "chars": len(content),
        "language": "python",
    }
    append_jsonl(_scripts_index(resolved), [record])
    log_run(
        resolved,
        "script_written",
        {"script_id": assigned_id, "filename": clean_filename, "chars": len(content)},
    )
    return {
        "script_id": assigned_id,
        "filename": clean_filename,
        "chars": len(content),
    }


def list_scripts(run_dir: Path) -> list[dict[str, Any]]:
    """Compact script_id → filename map for agent context. Source stays on disk."""

    resolved = ensure_run_workspace(run_dir)
    index = resolved / "artifacts" / "scripts" / "index.jsonl"
    if not fsutil.exists(index):
        return []
    by_id: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(index):
        script_id = str(row.get("id") or "").strip()
        filename = str(row.get("filename") or "").strip()
        if not script_id or not filename:
            continue
        entry: dict[str, Any] = {"script_id": script_id, "filename": filename}
        intent = str(row.get("intent") or "").strip()
        if intent:
            entry["intent"] = intent
        by_id[script_id] = entry
    return list(by_id.values())


def _build_run_command(script_id: str, filename: str, argv: list[str] | None) -> str:
    parts = [f"python3 artifacts/scripts/{script_id}/{filename}"]
    for item in argv or []:
        if not isinstance(item, str):
            raise ValidationError("argv items must be strings")
        parts.append(shlex.quote(item))
    return " ".join(parts)


async def run_script(
    *,
    session: RunSession,
    sandbox: SupportsExec,
    script_id: str,
    argv: list[str] | None = None,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    run_dir = ensure_run_workspace(session.workspace_dir)
    assigned_id = _validate_script_id(script_id)
    record = _find_script(run_dir, assigned_id)
    filename = _validate_filename(str(record.get("filename") or ""))
    command = _build_run_command(assigned_id, filename, argv)
    _reject_host_paths(command)
    actual_timeout = timeout_seconds or session.scope.max_command_seconds
    validate_command_policy(
        scope=session.scope,
        timeout_seconds=actual_timeout,
        risk="read_only",
    )

    evidence_id = _now_id("ev")
    evidence_dir = _evidence_root(run_dir) / evidence_id
    fsutil.mkdir(evidence_dir, parents=True, exist_ok=False)
    result = await sandbox.exec(command, timeout_seconds=actual_timeout)
    fsutil.write_text(evidence_dir / "command.txt", command + "\n")
    fsutil.write_text(evidence_dir / "stdout.txt", result.stdout)
    fsutil.write_text(evidence_dir / "stderr.txt", result.stderr)

    engineering = engineering_compact_output(result.stdout, result.stderr)
    preview = str(engineering.get("combined_preview") or "")
    first_line = preview.strip().splitlines()[0][:160] if preview.strip() else ""
    if result.exit_code == 0:
        summary = f"{filename} completed"
    else:
        summary = f"{filename} exited {result.exit_code}"
    if first_line:
        summary = f"{summary}: {first_line}"

    artifacts = {
        "command": _relative(run_dir, evidence_dir / "command.txt"),
        "stdout": _relative(run_dir, evidence_dir / "stdout.txt"),
        "stderr": _relative(run_dir, evidence_dir / "stderr.txt"),
        "engineering_summary": _relative(run_dir, evidence_dir / "engineering_summary.json"),
        "summary": _relative(run_dir, evidence_dir / "summary.json"),
    }
    summary_payload = {
        "id": evidence_id,
        "kind": "python3",
        "script_id": assigned_id,
        "filename": filename,
        "intent": str(record.get("intent") or ""),
        "exit_code": result.exit_code,
        "success": result.exit_code == 0,
        "summary": summary[:600],
        "artifacts": artifacts,
    }
    write_json(
        evidence_dir / "engineering_summary.json",
        {
            "id": evidence_id,
            "command": command,
            "script_id": assigned_id,
            "filename": filename,
            "exit_code": result.exit_code,
            **engineering,
        },
    )
    write_json(evidence_dir / "summary.json", summary_payload)
    append_jsonl(_evidence_root(run_dir) / "index.jsonl", [summary_payload])
    log_run(
        run_dir,
        "script_run_completed",
        {
            "script_id": assigned_id,
            "filename": filename,
            "evidence_id": evidence_id,
            "exit_code": result.exit_code,
        },
    )
    return {
        "status": "completed",
        "script_id": assigned_id,
        "filename": filename,
        "exit_code": result.exit_code,
        "success": result.exit_code == 0,
        "evidence": evidence_id,
        "summary": summary[:600],
    }
