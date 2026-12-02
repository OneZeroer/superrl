from __future__ import annotations

import json
import os
import re
import sys
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from superrl.runtime import fsutil
from superrl.runtime.models import (
    AssetRecord,
    FindingRecord,
    RunSession,
    ScopePolicy,
    ValidationError,
)

RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
AGENT_WORKSPACE_FILES = {"scope.json", "plan.md", "assets.jsonl", "findings.jsonl", "run.log"}
PLAN_STATUSES = {"active", "blocked", "ready_to_report", "completed"}
_PLAN_REVISION_RE = re.compile(r"^Revision:\s*(\d+)\s*$", re.MULTILINE)
_PLAN_LOCKS: dict[Path, threading.Lock] = {}
_PLAN_LOCKS_GUARD = threading.Lock()
_LOCK_BYTE_COUNT = 1
_WORKER_ID_PREFIXES = {
    "scanner": "sc",
    "vulnerability": "va",
    "vulnerability_agent": "va",
    "report_writer": "rw",
    "orchestrator": "or",
}


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S-%f")


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValidationError("run_id may only contain letters, digits, dot, underscore, and dash")
    return run_id


def validate_worker_id(worker_id: str) -> str:
    if not RUN_ID_RE.fullmatch(worker_id):
        raise ValidationError(
            "worker_id may only contain letters, digits, dot, underscore, and dash"
        )
    return worker_id


def new_worker_id(role: str) -> str:
    """Return a program-owned stable identity for one logical worker."""

    clean_role = validate_worker_id(role)
    prefix = _WORKER_ID_PREFIXES.get(clean_role, clean_role[:2] or clean_role)
    return validate_worker_id(f"{prefix}-{uuid.uuid4().hex[:8]}")


def _new_publish_staging_name() -> str:
    return f"p-{uuid.uuid4().hex[:8]}.tmp"


def _sibling_temp(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")


def _initialize_agent_workspace(workspace_dir: Path, policy: ScopePolicy) -> None:
    fsutil.mkdir(workspace_dir, parents=True, exist_ok=False)
    fsutil.mkdir(workspace_dir / "artifacts")
    fsutil.mkdir(workspace_dir / "report")
    write_json(workspace_dir / "scope.json", policy.to_dict())
    fsutil.write_text(workspace_dir / "plan.md", "")
    fsutil.write_text(workspace_dir / "assets.jsonl", "")
    fsutil.write_text(workspace_dir / "findings.jsonl", "")
    fsutil.write_text(workspace_dir / "run.log", "")


def create_run_workspace(
    *,
    objective: str,
    scope: ScopePolicy | Mapping[str, Any],
    workspace_root: Path,
    run_id: str | None = None,
) -> RunSession:
    actual_run_id = validate_run_id(run_id or new_run_id())
    policy = scope if isinstance(scope, ScopePolicy) else ScopePolicy.from_mapping(scope)
    run_dir = workspace_root / "runs" / actual_run_id
    fsutil.mkdir(run_dir, parents=True, exist_ok=False)
    fsutil.write_text(run_dir / "run.log", "")
    write_json(
        run_dir / "run.json",
        {
            "run_id": actual_run_id,
            "objective": objective,
            "scope": policy.to_dict(),
        },
    )
    _initialize_agent_workspace(run_dir / "orchestrator", policy)
    fsutil.mkdir(run_dir / "workers")
    fsutil.mkdir(run_dir / "shared" / "published", parents=True)
    session = RunSession(
        run_id=actual_run_id,
        objective=objective,
        workspace_dir=run_dir / "orchestrator",
        scope=policy,
        run_root=run_dir,
        workspace_kind="orchestrator",
    )
    log_run(run_dir, "run_created", {"objective": objective, "run_id": actual_run_id})
    return session


def run_root_for(session: RunSession) -> Path:
    """Resolve the root of a run for either legacy or scoped sessions."""

    return ensure_run_root(session.run_root)


def orchestrator_session(session: RunSession) -> RunSession:
    """Return the model-driven orchestrator's private logical workspace."""

    root = run_root_for(session)
    workspace_dir = ensure_agent_workspace(root / "orchestrator")
    return session.model_copy(
        update={
            "workspace_dir": workspace_dir,
            "run_root": root,
            "workspace_kind": "orchestrator",
            "worker_id": None,
        }
    )


def create_worker_session(
    session: RunSession,
    *,
    worker_id: str,
    objective: str,
) -> RunSession:
    """Create one private workspace for a program-assigned logical worker."""

    root = run_root_for(session)
    clean_worker_id = validate_worker_id(worker_id)
    workspace_dir = root / "workers" / clean_worker_id
    if fsutil.exists(workspace_dir):
        raise ValidationError(f"worker workspace already exists: {clean_worker_id}")
    _initialize_agent_workspace(workspace_dir, session.scope)
    log_run(
        root,
        "worker_workspace_created",
        {"worker_id": clean_worker_id, "workspace": f"workers/{clean_worker_id}"},
    )
    return session.model_copy(
        update={
            "objective": objective,
            "workspace_dir": workspace_dir,
            "run_root": root,
            "workspace_kind": "worker",
            "worker_id": clean_worker_id,
        }
    )


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    fsutil.write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(fsutil.read_text(path))
    if not isinstance(data, dict):
        raise ValidationError(f"{path.name} must contain a JSON object")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not fsutil.exists(path):
        return records
    for line_number, line in enumerate(fsutil.read_text(path).splitlines(), start=1):
        if not line.strip():
            continue
        parsed = json.loads(line)
        if not isinstance(parsed, dict):
            raise ValidationError(f"{path.name}:{line_number} must contain a JSON object")
        records.append(parsed)
    return records


def append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with open(fsutil.extended_fs_path(path), "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n")


def ensure_run_root(run_root: Path) -> Path:
    resolved = fsutil.resolve_path(run_root)
    if not fsutil.is_dir(resolved):
        raise ValidationError(f"run root does not exist: {run_root}")
    for filename in {"run.log", "run.json"}:
        if not fsutil.exists(resolved / filename):
            raise ValidationError(f"run root is missing {filename}")
    for dirname in {"orchestrator", "workers", "shared"}:
        if not fsutil.is_dir(resolved / dirname):
            raise ValidationError(f"run root is missing {dirname}/")
    if not fsutil.is_dir(resolved / "shared" / "published"):
        raise ValidationError("run root is missing shared/published/")
    return resolved


def ensure_agent_workspace(workspace_dir: Path) -> Path:
    resolved = fsutil.resolve_path(workspace_dir)
    if not fsutil.is_dir(resolved):
        raise ValidationError(f"agent workspace does not exist: {workspace_dir}")
    for filename in AGENT_WORKSPACE_FILES:
        if not fsutil.exists(resolved / filename):
            raise ValidationError(f"agent workspace is missing {filename}")
    if not fsutil.is_dir(resolved / "artifacts"):
        raise ValidationError("agent workspace is missing artifacts/")
    if not fsutil.is_dir(resolved / "report"):
        raise ValidationError("agent workspace is missing report/")
    return resolved


def ensure_run_workspace(workspace_dir: Path) -> Path:
    """Deprecated name retained for non-agent smoke helpers.

    It now validates only an *agent* workspace and never accepts a run root.
    """

    return ensure_agent_workspace(workspace_dir)


def _safe_relative_path(base_dir: Path, relative_path: str) -> Path:
    if not relative_path or relative_path.strip() != relative_path:
        raise ValidationError("relative path must be non-empty and trimmed")
    raw = Path(relative_path)
    if raw.is_absolute():
        raise ValidationError("absolute paths are not allowed")
    if any(part in {"", ".", ".."} for part in raw.parts):
        raise ValidationError("path traversal is not allowed")
    base = fsutil.resolve_path(base_dir)
    resolved = fsutil.resolve_path(base / raw)
    if base != resolved and base not in resolved.parents:
        raise ValidationError("path escapes the run workspace")
    return resolved


def safe_run_relative_path(run_dir: Path, relative_path: str) -> Path:
    """Resolve a relative path inside one agent workspace."""

    return _safe_relative_path(ensure_agent_workspace(run_dir), relative_path)


def safe_run_root_relative_path(run_root: Path, relative_path: str) -> Path:
    """Resolve a relative path inside a run root (for controller-owned shared files)."""

    return _safe_relative_path(ensure_run_root(run_root), relative_path)


def validate_artifact_path(run_dir: Path, relative_path: str) -> str:
    path = safe_run_relative_path(run_dir, relative_path)
    rel = path.relative_to(ensure_agent_workspace(run_dir)).as_posix()
    if not rel.startswith("artifacts/"):
        raise ValidationError("artifact paths must live under artifacts/")
    return rel


def validate_writable_workspace_path(run_dir: Path, relative_path: str) -> str:
    """Allow text writes only under report/ or artifacts/ (not root jsonl/scope)."""

    path = safe_run_relative_path(run_dir, relative_path)
    rel = path.relative_to(ensure_agent_workspace(run_dir)).as_posix()
    if rel.startswith("report/") or rel.startswith("artifacts/"):
        if rel.endswith("/"):
            raise ValidationError("write path must be a file, not a directory")
        return rel
    raise ValidationError(
        f"write_workspace paths must live under report/ or artifacts/ (got {rel!r})"
    )


def write_workspace(
    run_dir: Path,
    relative_path: str,
    content: str,
    *,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Write a UTF-8 text file under report/ or artifacts/ inside the run workspace."""

    from superrl.runtime.settings import Settings

    if not isinstance(content, str):
        raise ValidationError("content must be a string")
    limit = max_chars if max_chars is not None else Settings.from_env().max_workspace_write_chars
    if len(content) > limit:
        raise ValidationError(
            f"content exceeds max_workspace_write_chars ({len(content)} > {limit})"
        )
    resolved_run = ensure_run_workspace(run_dir)
    rel = validate_writable_workspace_path(resolved_run, relative_path)
    target = resolved_run / rel
    fsutil.mkdir(target.parent, parents=True, exist_ok=True)
    fsutil.write_text(target, content)
    log_run(
        resolved_run,
        "workspace_file_written",
        {"path": rel, "chars": len(content)},
    )
    return {"path": rel, "chars": len(content), "written": True}


def _plan_lock(plan_path: Path) -> threading.Lock:
    with _PLAN_LOCKS_GUARD:
        return _PLAN_LOCKS.setdefault(fsutil.resolve_path(plan_path), threading.Lock())


def _lock_file_exclusive(lock_file: Any) -> None:
    if os.name == "nt":
        import msvcrt

        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, _LOCK_BYTE_COUNT)
        return

    import fcntl

    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)


def _unlock_file(lock_file: Any) -> None:
    if os.name == "nt":
        import msvcrt

        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, _LOCK_BYTE_COUNT)
        return

    import fcntl

    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def _exclusive_plan_lock(plan_path: Path) -> Iterator[None]:
    """Serialize plan replacement across async retries and local processes."""

    with _plan_lock(plan_path):
        lock_path = plan_path.with_name(f".{plan_path.name}.lock")
        with open(fsutil.extended_fs_path(lock_path), "a", encoding="utf-8") as lock_file:
            _lock_file_exclusive(lock_file)
            try:
                yield
            finally:
                _unlock_file(lock_file)


def _clean_plan_text(value: str, *, field: str, max_chars: int = 1_500) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"plan {field} must be a string")
    clean = value.strip()
    if len(clean) > max_chars:
        raise ValidationError(f"plan {field} exceeds {max_chars} characters")
    return clean


def _clean_plan_items(
    values: Iterable[str],
    *,
    field: str,
    max_items: int = 12,
    max_item_chars: int = 500,
) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise ValidationError(f"plan {field} must be a list of strings")
    result = [_clean_plan_text(value, field=field, max_chars=max_item_chars) for value in values]
    result = [value for value in result if value]
    if len(result) > max_items:
        raise ValidationError(f"plan {field} may contain at most {max_items} items")
    return result


def _render_plan_section(title: str, values: list[str], *, numbered: bool = False) -> list[str]:
    lines = [f"## {title}", ""]
    if values:
        prefix = "1." if numbered else "-"
        lines.extend(f"{prefix} {value}" for value in values)
    else:
        lines.append("- 无")
    lines.append("")
    return lines


def _render_plan(
    *,
    actor_id: str,
    role: str,
    revision: int,
    phase: str,
    status: str,
    completed: list[str],
    current_task: str,
    findings_summary: list[str],
    evidence_paths: list[str],
    open_questions: list[str],
    next_actions: list[str],
    blockers: list[str],
) -> str:
    lines = [
        "# 当前工作计划",
        "",
        f"Agent: {actor_id}",
        f"Role: {role}",
        f"Status: {status}",
        f"Phase: {phase}",
        f"Updated at: {datetime.now(timezone.utc).isoformat()}",
        f"Revision: {revision}",
        "",
    ]
    lines.extend(_render_plan_section("已完成", completed))
    lines.extend(["## 当前任务", "", current_task or "未设置", ""])
    lines.extend(_render_plan_section("已确认事实", findings_summary))
    lines.extend(_render_plan_section("证据", evidence_paths))
    lines.extend(_render_plan_section("待确认问题", open_questions))
    lines.extend(_render_plan_section("下一步", next_actions, numbered=True))
    lines.extend(_render_plan_section("阻塞", blockers))
    return "\n".join(lines).rstrip() + "\n"


def _validate_plan_evidence_paths(
    run_dir: Path,
    evidence_paths: Iterable[str],
    *,
    shared_root: Path | None = None,
) -> list[str]:
    resolved_run = ensure_run_workspace(run_dir)
    clean_paths = _clean_plan_items(
        evidence_paths,
        field="evidence_paths",
        max_items=20,
        max_item_chars=500,
    )
    validated: list[str] = []
    for relative_path in clean_paths:
        if relative_path.startswith("shared/published/"):
            if shared_root is None:
                raise ValidationError(
                    "worker plan evidence_paths may not reference shared material"
                )
            root = ensure_run_root(shared_root)
            path = safe_run_root_relative_path(root, relative_path)
            if not fsutil.is_file(path):
                raise ValidationError(f"plan evidence path does not exist: {relative_path}")
            validated.append(path.relative_to(root).as_posix())
            continue
        path = safe_run_relative_path(resolved_run, relative_path)
        rel = path.relative_to(resolved_run).as_posix()
        if not (rel.startswith("artifacts/") or rel.startswith("report/")):
            raise ValidationError("plan evidence_paths must live under artifacts/ or report/")
        if not fsutil.is_file(path):
            raise ValidationError(f"plan evidence path does not exist: {relative_path}")
        validated.append(rel)
    return validated


def update_plan(
    run_dir: Path,
    *,
    actor_id: str,
    role: str,
    phase: str,
    status: str,
    completed: Iterable[str],
    current_task: str,
    next_actions: Iterable[str],
    findings_summary: Iterable[str],
    evidence_paths: Iterable[str],
    open_questions: Iterable[str],
    blockers: Iterable[str],
    shared_root: Path | None = None,
) -> dict[str, Any]:
    """Atomically replace one logical agent's compact, current-state plan."""

    resolved_run = ensure_run_workspace(run_dir)
    clean_actor_id = _clean_plan_text(actor_id, field="actor_id", max_chars=120)
    clean_role = _clean_plan_text(role, field="role", max_chars=120)
    clean_phase = _clean_plan_text(phase, field="phase", max_chars=240)
    clean_status = _clean_plan_text(status, field="status", max_chars=80)
    if clean_status not in PLAN_STATUSES:
        raise ValidationError(f"plan status must be one of {sorted(PLAN_STATUSES)}")
    if not clean_phase:
        raise ValidationError("plan phase must be non-empty")
    clean_current_task = _clean_plan_text(current_task, field="current_task")
    clean_completed = _clean_plan_items(completed, field="completed")
    clean_next_actions = _clean_plan_items(next_actions, field="next_actions", max_items=3)
    clean_findings = _clean_plan_items(findings_summary, field="findings_summary")
    clean_evidence = _validate_plan_evidence_paths(
        resolved_run,
        evidence_paths,
        shared_root=shared_root,
    )
    clean_questions = _clean_plan_items(open_questions, field="open_questions")
    clean_blockers = _clean_plan_items(blockers, field="blockers")
    plan_path = resolved_run / "plan.md"

    # An in-process lock prevents overlapping tool retries.  Writing a sibling
    # temporary file and replacing it keeps readers from ever seeing a partial
    # markdown document if the process dies halfway through a write.
    with _exclusive_plan_lock(plan_path):
        previous = fsutil.read_text(plan_path)
        match = _PLAN_REVISION_RE.search(previous)
        revision = (int(match.group(1)) if match else 0) + 1
        rendered = _render_plan(
            actor_id=clean_actor_id,
            role=clean_role,
            revision=revision,
            phase=clean_phase,
            status=clean_status,
            completed=clean_completed,
            current_task=clean_current_task,
            findings_summary=clean_findings,
            evidence_paths=clean_evidence,
            open_questions=clean_questions,
            next_actions=clean_next_actions,
            blockers=clean_blockers,
        )
        temporary = _sibling_temp(plan_path)
        try:
            fsutil.write_text(temporary, rendered)
            fsutil.replace(temporary, plan_path)
        finally:
            if fsutil.exists(temporary):
                os.unlink(fsutil.extended_fs_path(temporary))

    log_run(
        resolved_run,
        "plan_updated",
        {
            "actor_id": clean_actor_id,
            "role": clean_role,
            "revision": revision,
            "status": clean_status,
            "phase": clean_phase,
            "evidence_count": len(clean_evidence),
        },
    )
    return {
        "updated": True,
        "revision": revision,
        "status": clean_status,
        "phase": clean_phase,
        "path": "plan.md",
    }


def _count_by_key(rows: list[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key) or "unknown")
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _asset_index_entry(row: Mapping[str, Any]) -> dict[str, Any]:
    data = row.get("data") if isinstance(row.get("data"), dict) else {}
    entry: dict[str, Any] = {
        "type": row.get("type"),
        "source": row.get("source"),
        "artifact": row.get("artifact"),
    }
    for key in ("host", "port", "protocol", "service", "url", "domain", "name", "product"):
        value = data.get(key)
        if value is not None and value != "":
            entry[key] = value
    return entry


def _finding_index_entry(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "title": row.get("title"),
        "target": row.get("target"),
        "severity": row.get("severity"),
        "status": row.get("status"),
        "source": row.get("source"),
    }


def _list_child_names(path: Path) -> list[str]:
    if not fsutil.is_dir(path):
        return []
    return sorted(child.name for child in fsutil.iterdir(path))


def _workspace_index(
    resolved_run: Path,
    *,
    recent: int,
    log_tail: int,
) -> dict[str, Any]:
    from superrl.tools.scripts import list_scripts

    scope = ScopePolicy.from_mapping(read_json(resolved_run / "scope.json"))
    plan = fsutil.read_text(resolved_run / "plan.md")
    assets = read_jsonl(resolved_run / "assets.jsonl")
    findings = [record.to_dict() for record in latest_findings(resolved_run).values()]
    recent_n = max(1, recent)
    tail_n = max(1, log_tail)
    asset_recent = assets[-recent_n:]
    finding_recent = findings[-recent_n:]
    return {
        "mode": "index",
        "scope": scope.to_dict(),
        "plan": {
            "chars": len(plan),
            "preview": plan[:200],
            "empty": not plan.strip(),
        },
        "assets": {
            "count": len(assets),
            "by_type": _count_by_key(assets, "type"),
            "recent": [_asset_index_entry(row) for row in asset_recent],
            "truncated": len(assets) > len(asset_recent),
        },
        "findings": {
            "count": len(findings),
            "by_severity": _count_by_key(findings, "severity"),
            "by_status": _count_by_key(findings, "status"),
            "recent": [_finding_index_entry(row) for row in finding_recent],
            "truncated": len(findings) > len(finding_recent),
        },
        "artifacts_top_level": _list_child_names(resolved_run / "artifacts"),
        "scripts": list_scripts(resolved_run),
        "report_files": _list_child_names(resolved_run / "report"),
        "run_log_tail": fsutil.read_text(resolved_run / "run.log").splitlines()[-tail_n:],
        "hint": (
            "This is a compact index. For full records pass path=assets.jsonl, "
            "findings.jsonl, scope.json, plan.md, run.log, or a path under "
            "artifacts/ or report/. Large files may be truncated; re-read a "
            "narrower artifact path when you need detail."
        ),
    }


def _maybe_truncate_text(text: str, *, max_chars: int, rel: str) -> str:
    if max_chars < 1:
        raise ValidationError("max_workspace_read_chars must be >= 1")
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return (
        f"{text[:max_chars]}\n\n"
        f"[TRUNCATED {rel}: showing {max_chars} of {len(text)} chars; "
        f"{omitted} omitted. Read a narrower artifact path for detail.]\n"
    )


def read_workspace(
    run_dir: Path,
    relative_path: str | None = None,
    *,
    recent: int | None = None,
    log_tail: int | None = None,
    max_read_chars: int | None = None,
) -> dict[str, Any] | str:
    from superrl.runtime.settings import Settings

    resolved_run = ensure_run_workspace(run_dir)
    settings = Settings.from_env()
    if relative_path is not None:
        path = safe_run_relative_path(resolved_run, relative_path)
        rel = path.relative_to(resolved_run).as_posix()
        allowed = (
            rel in AGENT_WORKSPACE_FILES
            or rel in {"artifacts", "report"}
            or rel.startswith("artifacts/")
            or rel.startswith("report/")
        )
        if not allowed:
            raise ValidationError(
                "read_workspace may only read run files, artifacts, or report files"
            )
        if fsutil.is_dir(path):
            children = _list_child_names(path)
            return {
                "mode": "directory",
                "path": rel,
                "entries": children,
                "count": len(children),
                "hint": f"Pass a file path under {rel}/ to read content.",
            }
        limit = max_read_chars if max_read_chars is not None else settings.max_workspace_read_chars
        return _maybe_truncate_text(
            fsutil.read_text(path),
            max_chars=limit,
            rel=rel,
        )

    return _workspace_index(
        resolved_run,
        recent=recent if recent is not None else settings.workspace_index_recent,
        log_tail=log_tail if log_tail is not None else settings.workspace_index_log_tail,
    )


def list_worker_workspaces(run_root: Path) -> list[dict[str, Any]]:
    """List logical workers without exposing their private files by default."""

    root = ensure_run_root(run_root)
    workers_dir = root / "workers"
    if not fsutil.is_dir(workers_dir):
        return []
    workers: list[dict[str, Any]] = []
    for child in sorted(fsutil.iterdir(workers_dir), key=lambda item: item.name):
        if not fsutil.is_dir(child):
            continue
        try:
            worker_dir = ensure_agent_workspace(child)
        except ValidationError:
            continue
        plan = fsutil.read_text(worker_dir / "plan.md")
        workers.append(
            {
                "worker_id": child.name,
                "workspace": f"workers/{child.name}",
                "plan_empty": not plan.strip(),
                "plan_preview": plan[:200],
            }
        )
    return workers


def read_worker_workspace(
    run_root: Path,
    *,
    worker_id: str,
    relative_path: str | None = None,
) -> dict[str, Any] | str:
    """Read one worker's private workspace; for orchestrator use only."""

    root = ensure_run_root(run_root)
    worker_dir = ensure_agent_workspace(root / "workers" / validate_worker_id(worker_id))
    return read_workspace(worker_dir, relative_path)


def read_shared_workspace(
    run_root: Path,
    relative_path: str | None = None,
    *,
    max_read_chars: int | None = None,
) -> dict[str, Any] | str:
    """Read explicitly published material only, never private worker directories."""

    from superrl.runtime.settings import Settings

    root = ensure_run_root(run_root)
    published = root / "shared" / "published"
    if not fsutil.is_dir(published):
        raise ValidationError("run workspace is missing shared/published/")
    if relative_path is None:
        return {
            "mode": "directory",
            "path": "shared/published",
            "entries": _list_child_names(published),
            "count": len(_list_child_names(published)),
            "hint": "Pass a path relative to shared/published/ to read published content.",
        }
    path = safe_run_root_relative_path(root, f"shared/published/{relative_path}")
    rel = path.relative_to(root).as_posix()
    if fsutil.is_dir(path):
        return {
            "mode": "directory",
            "path": rel,
            "entries": _list_child_names(path),
            "count": len(_list_child_names(path)),
            "hint": f"Pass a file path under {rel}/ to read content.",
        }
    settings = Settings.from_env()
    limit = max_read_chars if max_read_chars is not None else settings.max_workspace_read_chars
    return _maybe_truncate_text(fsutil.read_text(path), max_chars=limit, rel=rel)


def _atomic_copy(source: Path, destination: Path) -> None:
    fsutil.mkdir(destination.parent, parents=True, exist_ok=True)
    temporary = _sibling_temp(destination)
    try:
        fsutil.copy_file(source, temporary)
        fsutil.replace(temporary, destination)
    finally:
        if fsutil.exists(temporary):
            os.unlink(fsutil.extended_fs_path(temporary))


def _stage_copy(source: Path, destination: Path) -> None:
    """Copy into an unpublished staging tree.

    The staging directory is removed on failure and made visible only after all
    files are present, so per-file temp names add fragility without improving
    the publication contract.
    """

    fsutil.mkdir(destination.parent, parents=True, exist_ok=True)
    fsutil.copy_file(source, destination)


def publish_worker_result(
    *,
    run_root: Path,
    worker_session: RunSession,
    role: str,
    success: bool,
    summary: str,
    artifacts: Iterable[str],
    error: str | None,
) -> dict[str, Any]:
    """Publish only a worker's declared outputs and normalized records.

    This is runtime-controlled publication at the submit_task boundary.  It is
    deliberately not a writable shared directory exposed to arbitrary shell
    commands, so workers retain private scratch/artifact namespaces by default.
    """

    root = ensure_run_root(run_root)
    worker_dir = ensure_agent_workspace(worker_session.workspace_dir)
    worker_id = validate_worker_id(worker_session.worker_id or "")
    destination = root / "shared" / "published" / worker_id
    if fsutil.exists(destination):
        raise ValidationError(f"published worker result already exists: {worker_id}")
    temporary_root = destination.with_name(_new_publish_staging_name())
    fsutil.mkdir(temporary_root, parents=True)
    published_artifacts: list[dict[str, str]] = []
    try:
        for relative_path in artifacts:
            source = safe_run_relative_path(worker_dir, relative_path)
            source_rel = source.relative_to(worker_dir).as_posix()
            if not (source_rel.startswith("artifacts/") or source_rel.startswith("report/")):
                raise ValidationError(
                    "published task outputs must live under artifacts/ or report/"
                )
            if not fsutil.is_file(source):
                raise ValidationError(f"published task output does not exist: {relative_path}")
            target = temporary_root / source_rel
            _stage_copy(source, target)
            published_artifacts.append(
                {
                    "worker_path": source_rel,
                    "published_path": f"shared/published/{worker_id}/{source_rel}",
                }
            )
        # Assets/findings are protocol records, rather than arbitrary scratch
        # files.  Publishing their current snapshots lets later workers consume
        # the results without read access to the private workspace.
        for filename in ("assets.jsonl", "findings.jsonl"):
            _stage_copy(worker_dir / filename, temporary_root / filename)
        manifest = {
            "worker_id": worker_id,
            "role": role,
            "success": success,
            "summary": summary,
            "error": error,
            "artifacts": published_artifacts,
        }
        write_json(temporary_root / "task-result.json", manifest)
        fsutil.replace(temporary_root, destination)
    except Exception:
        if fsutil.exists(temporary_root):
            fsutil.rmtree(temporary_root)
        raise
    log_run(
        root,
        "worker_result_published",
        {
            "worker_id": worker_id,
            "role": role,
            "artifacts": len(published_artifacts),
            "workspace": f"workers/{worker_id}",
        },
    )
    return {
        "worker_id": worker_id,
        "path": f"shared/published/{worker_id}",
        "artifacts": published_artifacts,
    }


def promote_worker_report(*, run_root: Path, worker_session: RunSession) -> list[str]:
    """Promote a report worker's final output into the orchestrator workspace."""

    root = ensure_run_root(run_root)
    worker_dir = ensure_agent_workspace(worker_session.workspace_dir)
    orchestrator_dir = ensure_agent_workspace(root / "orchestrator")
    promoted: list[str] = []
    for filename in ("final.md", "final.json"):
        source = worker_dir / "report" / filename
        if not fsutil.is_file(source):
            continue
        _atomic_copy(source, orchestrator_dir / "report" / filename)
        promoted.append(f"report/{filename}")
    if promoted:
        log_run(
            root,
            "worker_report_promoted",
            {
                "worker_id": worker_session.worker_id,
                "artifacts": promoted,
            },
        )
    return promoted


def summarize_workspace_progress(
    run_dir: Path,
    *,
    subject: str,
    reason: str,
    extra: Iterable[str] = (),
    max_chars: int = 600,
) -> str:
    """Create a compact, state-derived handoff summary when an agent cannot finish."""

    if max_chars < 1:
        raise ValidationError("max_chars must be >= 1")
    index = read_workspace(run_dir)
    if not isinstance(index, dict):  # pragma: no cover - read_workspace(None) returns an index.
        return f"{subject} 未完成：{reason}"[:max_chars]
    assets = index.get("assets") if isinstance(index.get("assets"), dict) else {}
    findings = index.get("findings") if isinstance(index.get("findings"), dict) else {}
    report_files = index.get("report_files") or []
    artifacts = index.get("artifacts_top_level") or []
    log_tail = index.get("run_log_tail") or []
    last_event = ""
    if log_tail:
        last_event = str(log_tail[-1])
        if len(last_event) > 180:
            last_event = last_event[:177] + "..."
    parts = [
        f"{subject}达到执行上限，未完整结束：{reason}",
        f"资产{assets.get('count', 0)}项，发现{findings.get('count', 0)}项",
        f"发现状态{findings.get('by_status', {})}",
        f"artifacts目录{artifacts or '无'}，报告文件{report_files or '无'}",
    ]
    parts.extend(str(item) for item in extra if str(item).strip())
    if last_event:
        parts.append(f"最近日志：{last_event}")
    summary = "；".join(parts)
    return summary if len(summary) <= max_chars else summary[: max_chars - 3] + "..."


def append_assets(run_dir: Path, records: Iterable[Mapping[str, Any]]) -> list[AssetRecord]:
    resolved_run = ensure_run_workspace(run_dir)
    parsed = [AssetRecord.from_mapping(record) for record in records]
    for record in parsed:
        validate_artifact_path(resolved_run, record.artifact)
    append_jsonl(resolved_run / "assets.jsonl", [record.to_dict() for record in parsed])
    log_run(resolved_run, "assets_appended", {"count": len(parsed)})
    return parsed


def latest_findings(run_dir: Path) -> dict[str, FindingRecord]:
    resolved_run = ensure_run_workspace(run_dir)
    latest: dict[str, FindingRecord] = {}
    for raw in read_jsonl(resolved_run / "findings.jsonl"):
        record = FindingRecord.from_mapping(raw)
        latest[record.id] = record
    return latest


def append_findings(run_dir: Path, records: Iterable[Mapping[str, Any]]) -> list[FindingRecord]:
    resolved_run = ensure_run_workspace(run_dir)
    existing = latest_findings(resolved_run)
    parsed = [FindingRecord.from_mapping(record) for record in records]
    for record in parsed:
        for evidence_path in record.evidence:
            validate_artifact_path(resolved_run, evidence_path)
        previous = existing.get(record.id)
        if previous is not None and previous.stable_identity() != record.stable_identity():
            raise ValidationError(f"finding id conflict: {record.id}")
        existing[record.id] = record
    append_jsonl(resolved_run / "findings.jsonl", [record.to_dict() for record in parsed])
    log_run(resolved_run, "findings_appended", {"count": len(parsed)})
    return parsed


def _event_stderr_enabled() -> bool:
    """Mirror run events to stderr unless disabled.

    Explicit ``SUPERRL_EVENT_STDERR`` always wins. When unset, default is on,
    except when Rich/plain console tracing is active (avoid double progress).
    """

    raw = os.getenv("SUPERRL_EVENT_STDERR")
    if raw is not None and raw.strip():
        return raw.strip().lower() not in {"0", "false", "no", "off"}
    try:
        from superrl.runtime.console_trace import console_trace_active

        if console_trace_active():
            return False
    except ImportError:
        pass
    return True


def log_run(run_dir: Path, event: str, detail: Mapping[str, Any]) -> None:
    resolved_run = fsutil.resolve_path(run_dir)
    if not fsutil.is_dir(resolved_run):
        raise ValidationError(f"log directory does not exist: {run_dir}")
    if not fsutil.is_file(resolved_run / "run.log"):
        raise ValidationError(f"log directory is missing run.log: {run_dir}")
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "detail": dict(detail),
    }
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    with open(fsutil.extended_fs_path(resolved_run / "run.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    if _event_stderr_enabled():
        # Live progress for CLI runs: same JSONL line as run.log, on stderr.
        print(line, file=sys.stderr, flush=True)
