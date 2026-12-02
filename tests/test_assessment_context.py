from __future__ import annotations

from pathlib import Path

import pytest

from superrl.agent.assessment_context import build_assessment_context, read_assessment_context_path
from superrl.runtime.models import ValidationError
from superrl.runtime.workspace import (
    create_run_workspace,
    create_worker_session,
    publish_worker_result,
)


def test_build_assessment_context_maps_published_worker_outputs(tmp_path: Path):
    session = create_run_workspace(
        objective="ctx unit",
        scope={"targets": ["127.0.0.1"]},
        workspace_root=tmp_path,
        run_id="ctx-unit",
    )
    worker = create_worker_session(session, worker_id="scanner-ctx", objective="scan")
    artifact = worker.workspace_dir / "artifacts" / "evidence" / "ev-001" / "summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"summary":"no open ports"}\n', encoding="utf-8")

    publish_worker_result(
        run_root=session.run_root,
        worker_session=worker,
        role="scanner",
        success=True,
        summary="scanner completed",
        artifacts=["artifacts/evidence/ev-001/summary.json"],
        error=None,
    )

    context = build_assessment_context(session.run_root)

    assert context["run_id"] == "ctx-unit"
    assert context["paths"]["report_markdown"] == "report/final.md"
    assert context["report"]["write_targets"] == ["report/final.md", "report/final.json"]
    assert context["published_workers"][0]["worker_id"] == "scanner-ctx"
    assert context["published_workers"][0]["artifacts"][0]["published_path"].startswith(
        "shared/published/scanner-ctx/"
    )
    assert "no open ports" in context["published_workers"][0]["artifact_summaries"][0]["preview"]


def test_read_assessment_context_path_validates_fixed_prefixes(tmp_path: Path):
    session = create_run_workspace(
        objective="ctx path unit",
        scope={"targets": ["127.0.0.1"]},
        workspace_root=tmp_path,
        run_id="ctx-path-unit",
    )
    final = session.run_root / "orchestrator" / "report" / "final.json"
    final.write_text("{}\n", encoding="utf-8")

    assert read_assessment_context_path(session.run_root, "report/final.json") == "{}\n"
    with pytest.raises(ValidationError, match="assessment context detail paths"):
        read_assessment_context_path(session.run_root, "../workers/scanner")
