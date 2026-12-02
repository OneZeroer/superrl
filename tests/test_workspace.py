from __future__ import annotations

import re

import pytest

from superrl.runtime.models import ValidationError
from superrl.runtime.workspace import (
    _new_publish_staging_name,
    append_assets,
    create_run_workspace,
    create_worker_session,
    new_worker_id,
    orchestrator_session,
    promote_worker_report,
    publish_worker_result,
    read_shared_workspace,
    read_worker_workspace,
    read_workspace,
    update_plan,
    validate_worker_id,
    write_workspace,
)

_SHORT_WORKER_ID_RE = re.compile(r"^(sc|va|rw|or)-[0-9a-f]{8}$")
_PUBLISH_STAGING_RE = re.compile(r"^p-[0-9a-f]{8}\.tmp$")


def test_new_worker_id_uses_short_prefixes():
    expected = {
        "scanner": "sc",
        "vulnerability": "va",
        "vulnerability_agent": "va",
        "report_writer": "rw",
        "orchestrator": "or",
    }
    seen: set[str] = set()
    for role, prefix in expected.items():
        worker_id = new_worker_id(role)
        assert worker_id == validate_worker_id(worker_id)
        assert worker_id.startswith(f"{prefix}-")
        assert _SHORT_WORKER_ID_RE.fullmatch(worker_id)
        seen.add(worker_id)
    assert new_worker_id("scanner") not in seen


def test_publish_staging_name_is_short_and_unique():
    first = _new_publish_staging_name()
    second = _new_publish_staging_name()
    assert _PUBLISH_STAGING_RE.fullmatch(first)
    assert _PUBLISH_STAGING_RE.fullmatch(second)
    assert first != second


def test_create_run_workspace_creates_required_files(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="unit-run",
    )

    assert session.run_id == "unit-run"
    for name in ["scope.json", "plan.md", "assets.jsonl", "findings.jsonl", "run.log"]:
        assert (session.workspace_dir / name).exists()
    assert (session.workspace_dir / "artifacts").is_dir()
    assert (session.workspace_dir / "report").is_dir()
    assert session.workspace_dir == session.run_root / "orchestrator"
    assert (session.run_root / "run.json").is_file()
    assert (session.run_root / "workers").is_dir()
    assert (session.run_root / "shared" / "published").is_dir()
    for legacy_name in [
        "scope.json",
        "plan.md",
        "assets.jsonl",
        "findings.jsonl",
        "artifacts",
        "report",
    ]:
        assert not (session.run_root / legacy_name).exists()


def test_scoped_worker_plan_is_atomic_and_publish_is_explicit(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="scoped-plan",
    )
    orch = orchestrator_session(session)
    worker = create_worker_session(
        session,
        worker_id="scanner-a3f8",
        objective="discover routes",
    )
    artifact = worker.workspace_dir / "artifacts" / "http" / "routes.txt"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("/api/events\n", encoding="utf-8")

    first = update_plan(
        worker.workspace_dir,
        actor_id="scanner-a3f8",
        role="scanner",
        phase="endpoint discovery",
        status="active",
        completed=["读取 scope"],
        current_task="枚举 API 路由",
        next_actions=["验证未认证响应"],
        findings_summary=["发现 /api/events"],
        evidence_paths=["artifacts/http/routes.txt"],
        open_questions=["是否需要认证"],
        blockers=[],
    )
    second = update_plan(
        worker.workspace_dir,
        actor_id="scanner-a3f8",
        role="scanner",
        phase="authentication validation",
        status="active",
        completed=["枚举 API 路由"],
        current_task="验证 /api/events",
        next_actions=["保存响应", "更新结果"],
        findings_summary=["发现 /api/events"],
        evidence_paths=["artifacts/http/routes.txt"],
        open_questions=["是否返回其他租户数据"],
        blockers=[],
    )

    assert first["revision"] == 1
    assert second["revision"] == 2
    plan = read_worker_workspace(
        session.run_root, worker_id="scanner-a3f8", relative_path="plan.md"
    )
    assert "Revision: 2" in plan
    assert "authentication validation" in plan
    assert (worker.workspace_dir / ".plan.md.lock").is_file()
    assert orch.workspace_dir.name == "orchestrator"

    published = publish_worker_result(
        run_root=session.run_root,
        worker_session=worker,
        role="scanner",
        success=True,
        summary="发现 API 路由",
        artifacts=["artifacts/http/routes.txt"],
        error=None,
    )
    assert published["path"] == "shared/published/scanner-a3f8"
    manifest = read_shared_workspace(session.run_root, "scanner-a3f8/task-result.json")
    assert "发现 API 路由" in manifest
    copied = (
        session.run_root / "shared" / "published" / "scanner-a3f8" / "artifacts/http/routes.txt"
    )
    assert copied.read_text(encoding="utf-8") == "/api/events\n"

    (worker.workspace_dir / "report" / "final.md").write_text("# report\n", encoding="utf-8")
    (worker.workspace_dir / "report" / "final.json").write_text("{}\n", encoding="utf-8")
    assert promote_worker_report(run_root=session.run_root, worker_session=worker) == [
        "report/final.md",
        "report/final.json",
    ]
    assert (orch.workspace_dir / "report" / "final.md").is_file()


def test_publish_worker_result_handles_nested_scanner_v2_artifacts(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["127.0.0.1"]},
        workspace_root=tmp_path,
        run_id="scanner-v2-publish",
    )
    worker = create_worker_session(
        session,
        worker_id="scanner-v2",
        objective="discover localhost",
    )
    artifacts = [
        "artifacts/scanner/scan-summary-1/summary.json",
        "artifacts/evidence/ev-001/summary.json",
        "artifacts/evidence/ev-002/summary.json",
    ]
    for relative in artifacts:
        path = worker.workspace_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"ok": true}\n', encoding="utf-8")

    published = publish_worker_result(
        run_root=session.run_root,
        worker_session=worker,
        role="scanner",
        success=True,
        summary="scanner v2 done",
        artifacts=artifacts,
        error=None,
    )

    assert published["path"] == "shared/published/scanner-v2"
    for relative in artifacts:
        assert (session.run_root / "shared" / "published" / "scanner-v2" / relative).is_file()
    manifest = read_shared_workspace(session.run_root, "scanner-v2/task-result.json")
    assert "scanner v2 done" in manifest


def test_append_assets_and_read_workspace(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )
    artifact = session.workspace_dir / "artifacts" / "nmap" / "001"
    artifact.mkdir(parents=True)
    (artifact / "output.xml").write_text("<nmaprun />", encoding="utf-8")

    append_assets(
        session.workspace_dir,
        [
            {
                "type": "host",
                "source": "nmap",
                "artifact": "artifacts/nmap/001/output.xml",
                "host": "127.0.0.1",
            }
        ],
    )

    summary = read_workspace(session.workspace_dir)
    assert isinstance(summary, dict)
    assert summary["mode"] == "index"
    assert summary["assets"]["count"] == 1
    assert summary["assets"]["recent"][0]["host"] == "127.0.0.1"
    assert summary["assets"]["truncated"] is False

    assets_text = read_workspace(session.workspace_dir, "assets.jsonl")
    assert isinstance(assets_text, str)
    assert "127.0.0.1" in assets_text


def test_read_workspace_index_scales_recent_window(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERRL_WORKSPACE_INDEX_RECENT", "2")
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )
    artifact_dir = session.workspace_dir / "artifacts" / "nmap"
    artifact_dir.mkdir(parents=True)
    records = []
    for index in range(5):
        path = artifact_dir / f"{index}.xml"
        path.write_text("<nmaprun />", encoding="utf-8")
        records.append(
            {
                "type": "host",
                "source": "nmap",
                "artifact": f"artifacts/nmap/{index}.xml",
                "host": f"127.0.0.{index}",
            }
        )
    append_assets(session.workspace_dir, records)

    summary = read_workspace(session.workspace_dir)
    assert summary["assets"]["count"] == 5
    assert summary["assets"]["truncated"] is True
    assert len(summary["assets"]["recent"]) == 2
    assert summary["assets"]["recent"][-1]["host"] == "127.0.0.4"


def test_read_workspace_truncates_large_files(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERRL_MAX_WORKSPACE_READ_CHARS", "32")
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )
    target = session.workspace_dir / "artifacts" / "big.txt"
    target.write_text("abcdefghij" * 10, encoding="utf-8")

    text = read_workspace(session.workspace_dir, "artifacts/big.txt")
    assert isinstance(text, str)
    assert text.startswith("abcdefghijabcdefghijabcdefghijab")
    assert "[TRUNCATED artifacts/big.txt" in text


def test_read_workspace_directory_lists_entries(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )
    nested = session.workspace_dir / "artifacts" / "nmap"
    nested.mkdir(parents=True)
    (nested / "a.txt").write_text("a", encoding="utf-8")

    listing = read_workspace(session.workspace_dir, "artifacts")
    assert listing["mode"] == "directory"
    assert "nmap" in listing["entries"]


def test_read_workspace_rejects_path_escape(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )

    with pytest.raises(ValidationError):
        read_workspace(session.workspace_dir, "../scope.json")


def test_append_assets_rejects_non_artifact_path(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
    )

    with pytest.raises(ValidationError):
        append_assets(
            session.workspace_dir,
            [
                {
                    "type": "host",
                    "source": "nmap",
                    "artifact": "scope.json",
                    "host": "127.0.0.1",
                }
            ],
        )


def test_write_workspace_writes_report_and_rejects_root(tmp_path):
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="write-ok",
    )

    result = write_workspace(
        session.workspace_dir,
        "report/final.md",
        "# Findings\n\nok\n",
    )
    assert result["written"] is True
    assert result["path"] == "report/final.md"
    assert (
        (session.workspace_dir / "report" / "final.md")
        .read_text(encoding="utf-8")
        .startswith("# Findings")
    )

    nested = write_workspace(
        session.workspace_dir,
        "artifacts/notes/extra.txt",
        "note",
    )
    assert nested["path"] == "artifacts/notes/extra.txt"
    assert (session.workspace_dir / "artifacts" / "notes" / "extra.txt").exists()

    with pytest.raises(ValidationError, match="report/ or artifacts/"):
        write_workspace(session.workspace_dir, "scope.json", "{}")

    with pytest.raises(ValidationError, match="max_workspace_write_chars"):
        write_workspace(session.workspace_dir, "report/big.md", "x" * 10, max_chars=5)


def test_log_run_mirrors_events_to_stderr(tmp_path, capsys, monkeypatch):
    from superrl.runtime.workspace import log_run

    monkeypatch.setenv("SUPERRL_EVENT_STDERR", "1")
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="stderr-events",
    )
    capsys.readouterr()  # drop run_created noise

    log_run(session.workspace_dir, "unit_probe", {"ok": True})

    err = capsys.readouterr().err
    assert "unit_probe" in err
    assert '"ok": true' in err or '"ok":true' in err


def test_log_run_can_disable_stderr_mirror(tmp_path, capsys, monkeypatch):
    from superrl.runtime.workspace import log_run

    monkeypatch.setenv("SUPERRL_EVENT_STDERR", "0")
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="stderr-quiet",
    )
    capsys.readouterr()

    log_run(session.workspace_dir, "unit_probe_quiet", {"ok": True})

    assert "unit_probe_quiet" not in capsys.readouterr().err
    log_text = (session.workspace_dir / "run.log").read_text(encoding="utf-8")
    assert "unit_probe_quiet" in log_text
