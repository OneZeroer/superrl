from __future__ import annotations

from pathlib import Path
from typing import Any

from superrl.runtime.models import ValidationError
from superrl.runtime.workspace import (
    ensure_run_root,
    latest_findings,
    read_json,
    read_jsonl,
    safe_run_root_relative_path,
)


def _read_text_if_small(path: Path, *, max_chars: int) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n[TRUNCATED {len(text) - max_chars} chars]\n"


def _asset_preview(row: dict[str, Any]) -> dict[str, Any]:
    data = row.get("data") if isinstance(row.get("data"), dict) else {}
    preview = {
        "type": row.get("type"),
        "source": row.get("source"),
        "artifact": row.get("artifact"),
    }
    for key in ("host", "port", "protocol", "service", "url", "domain", "status", "name"):
        if key in data:
            preview[key] = data[key]
    return preview


def _finding_preview(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "title": row.get("title"),
        "target": row.get("target"),
        "severity": row.get("severity"),
        "status": row.get("status"),
        "source": row.get("source"),
    }


def _published_worker_context(worker_dir: Path, *, max_artifact_chars: int) -> dict[str, Any]:
    manifest_path = worker_dir / "task-result.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    assets = read_jsonl(worker_dir / "assets.jsonl")
    findings = read_jsonl(worker_dir / "findings.jsonl")
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), list) else []
    artifact_summaries: list[dict[str, Any]] = []
    for artifact in artifacts[:8]:
        if not isinstance(artifact, dict):
            continue
        published_path = artifact.get("published_path")
        if not isinstance(published_path, str) or not published_path:
            continue
        try:
            path = safe_run_root_relative_path(worker_dir.parents[2], published_path)
        except ValidationError:
            continue
        text = _read_text_if_small(path, max_chars=max_artifact_chars)
        artifact_summaries.append(
            {
                "path": published_path,
                "worker_path": artifact.get("worker_path"),
                "preview": text,
                "preview_chars": len(text or ""),
            }
        )
    return {
        "worker_id": worker_dir.name,
        "role": manifest.get("role"),
        "success": manifest.get("success"),
        "summary": manifest.get("summary"),
        "error": manifest.get("error"),
        "asset_count": len(assets),
        "finding_count": len(findings),
        "assets_preview": [_asset_preview(row) for row in assets[-8:]],
        "findings_preview": [_finding_preview(row) for row in findings[-8:]],
        "artifacts": artifacts,
        "artifact_summaries": artifact_summaries,
    }


def build_assessment_context(
    run_root: Path,
    *,
    max_artifact_chars: int = 2_000,
) -> dict[str, Any]:
    """Return a runtime-owned, path-stable context projection for agents.

    This is the Go-context style handoff: run_id/run_root are owned by runtime,
    and tools expose fixed logical outputs instead of making agents discover
    shared workspace paths.
    """

    root = ensure_run_root(run_root)
    run = read_json(root / "run.json")
    published = root / "shared" / "published"
    workers = [
        _published_worker_context(child, max_artifact_chars=max_artifact_chars)
        for child in sorted(published.iterdir(), key=lambda item: item.name)
        if child.is_dir()
    ]
    all_assets: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []
    for worker in workers:
        worker_dir = published / str(worker["worker_id"])
        all_assets.extend(read_jsonl(worker_dir / "assets.jsonl"))
        all_findings.extend(read_jsonl(worker_dir / "findings.jsonl"))
    orchestrator_dir = root / "orchestrator"
    orch_findings = [record.to_dict() for record in latest_findings(orchestrator_dir).values()]
    report_dir = orchestrator_dir / "report"
    return {
        "run_id": run.get("run_id") or root.name,
        "objective": run.get("objective"),
        "scope": run.get("scope"),
        "paths": {
            "report_markdown": "report/final.md",
            "report_json": "report/final.json",
            "shared_published": "shared/published",
        },
        "published_workers": workers,
        "assets": {
            "count": len(all_assets),
            "preview": [_asset_preview(row) for row in all_assets[-12:]],
        },
        "findings": {
            "count": len(all_findings) + len(orch_findings),
            "published_preview": [_finding_preview(row) for row in all_findings[-12:]],
            "orchestrator_preview": [_finding_preview(row) for row in orch_findings[-12:]],
        },
        "report": {
            "existing_files": sorted(child.name for child in report_dir.iterdir())
            if report_dir.is_dir()
            else [],
            "write_targets": ["report/final.md", "report/final.json"],
        },
        "agent_guidance": (
            "Use this context instead of guessing shared workspace paths. "
            "For report_writer, write exactly report/final.md and report/final.json "
            "with write_workspace, then finish_task. "
            "Do not copy, mkdir, or republish into shared/published."
        ),
    }


def read_assessment_context_path(run_root: Path, path: str) -> str:
    """Read a fixed run-root path from the context map when detail is needed."""

    root = ensure_run_root(run_root)
    clean = path.strip()
    allowed_prefixes = ("shared/published/", "orchestrator/report/")
    if clean.startswith("report/"):
        clean = f"orchestrator/{clean}"
    if not clean.startswith(allowed_prefixes) and not clean.startswith("orchestrator/report/"):
        raise ValidationError(
            "assessment context detail paths must be shared/published/... or report/..."
        )
    target = safe_run_root_relative_path(root, clean)
    if not target.is_file():
        raise ValidationError(f"assessment context path does not exist: {path}")
    return target.read_text(encoding="utf-8")
