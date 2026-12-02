from __future__ import annotations

import pytest

from superrl.runtime.models import FindingRecord, ValidationError
from superrl.runtime.workspace import append_findings, create_run_workspace, latest_findings


def test_validated_finding_requires_evidence():
    with pytest.raises(ValidationError):
        FindingRecord.from_mapping(
            {
                "id": "finding-1",
                "title": "Missing evidence",
                "target": "https://example.test",
                "severity": "medium",
                "confidence": "high",
                "status": "validated",
                "source": "manual_validation",
                "evidence": [],
            }
        )


def test_candidate_finding_can_be_saved_without_evidence(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )

    append_findings(
        session.workspace_dir,
        [
            {
                "id": "finding-1",
                "title": "Candidate only",
                "target": "https://example.test",
                "severity": "low",
                "confidence": "medium",
                "status": "candidate",
                "source": "nuclei",
                "evidence": [],
            }
        ],
    )

    assert latest_findings(session.workspace_dir)["finding-1"].status == "candidate"


def test_finding_id_conflict_is_rejected(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )
    artifact = session.workspace_dir / "artifacts" / "curl" / "001"
    artifact.mkdir(parents=True)
    (artifact / "response.txt").write_text("ok", encoding="utf-8")

    append_findings(
        session.workspace_dir,
        [
            {
                "id": "finding-1",
                "title": "One",
                "target": "https://example.test/a",
                "severity": "low",
                "confidence": "medium",
                "status": "candidate",
                "source": "manual",
                "evidence": [],
            }
        ],
    )

    with pytest.raises(ValidationError):
        append_findings(
            session.workspace_dir,
            [
                {
                    "id": "finding-1",
                    "title": "Different",
                    "target": "https://example.test/b",
                    "severity": "high",
                    "confidence": "high",
                    "status": "validated",
                    "source": "manual",
                    "evidence": ["artifacts/curl/001/response.txt"],
                }
            ],
        )
