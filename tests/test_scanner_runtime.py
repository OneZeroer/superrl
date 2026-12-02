from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from superrl.agent.sdk import build_agent
from superrl.runtime import fsutil
from superrl.runtime.models import ValidationError
from superrl.runtime.workspace import create_run_workspace, create_worker_session, read_jsonl
from superrl.sandbox.manager import SandboxCommandResult, SandboxConfig, SandboxManager
from superrl.tools.scanner import (
    engineering_compact_output,
    finish_scan,
    publish_asset,
    read_evidence,
    read_scan_context,
    run_probe,
)

_SHORT_SCAN_DIR_RE = re.compile(r"^ss-[0-9a-f]{8}$")
_OLD_SCAN_SUMMARY_DIR = "scan-summary-20260826-053732-788576-abcd1234"


class FakeProbeSandbox:
    def __init__(self, stdout: str = "Host is up\nAll 100 scanned ports are closed\n") -> None:
        self.stdout = stdout
        self.commands: list[tuple[str, int | None]] = []

    async def exec(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        user: str | None = None,
    ) -> SandboxCommandResult:
        _ = user
        self.commands.append((command, timeout_seconds))
        return SandboxCommandResult(command=command, exit_code=0, stdout=self.stdout, stderr="")


def _session(tmp_path: Path):
    return create_run_workspace(
        objective="scanner runtime unit",
        scope={"targets": ["127.0.0.1"], "max_command_seconds": 90},
        workspace_root=tmp_path,
        run_id="scanner-runtime-unit",
    )


def test_engineering_compact_strips_control_and_folds_repeats():
    text = "\x1b[31mred\x1b[0m\r\nsame\nsame\nsame\nsame\n"

    compact = engineering_compact_output(text, "")

    assert "\x1b" not in compact["combined_preview"]
    assert "red" in compact["combined_preview"]
    assert compact["stdout"]["lines"] == 5
    assert compact["stdout"]["repeated_lines_folded"] is True


def test_run_probe_writes_evidence_and_returns_compact_observation(tmp_path):
    session = _session(tmp_path)
    sandbox = FakeProbeSandbox()

    result = asyncio.run(
        run_probe(
            session=session,
            sandbox=sandbox,
            command="nmap -Pn -sT --top-ports 100 127.0.0.1",
            intent="discover exposed tcp services",
            risk="active",
            timeout_seconds=30,
        )
    )

    evidence_id = result["evidence"]
    assert result["success"] is True
    assert "stdout" not in result
    assert result["summary_path"] == result["artifacts"]["summary"]
    assert result["summary_path"].endswith("/summary.json")
    assert result["artifacts"]["summary"].startswith("artifacts/evidence/")
    assert (session.workspace_dir / "artifacts" / "evidence" / evidence_id / "stdout.txt").is_file()
    assert read_jsonl(session.workspace_dir / "artifacts" / "evidence" / "index.jsonl")
    assert sandbox.commands == [("nmap -Pn -sT --top-ports 100 127.0.0.1", 30)]


def test_read_evidence_summary_and_raw_are_explicit(tmp_path):
    session = _session(tmp_path)
    result = asyncio.run(
        run_probe(
            session=session,
            sandbox=FakeProbeSandbox(stdout="line\n" * 4000),
            command="echo many",
            intent="produce many lines",
        )
    )

    summary = read_evidence(run_dir=session.workspace_dir, evidence_id=result["evidence"])
    raw = read_evidence(
        run_dir=session.workspace_dir,
        evidence_id=result["evidence"],
        detail="raw",
    )

    assert "summary" in summary
    assert "stdout" not in summary
    assert raw["detail"] == "raw"
    assert raw["stdout_truncated"] is True


def test_publish_asset_and_finish_scan_use_evidence_handles(tmp_path):
    session = _session(tmp_path)
    probe = asyncio.run(
        run_probe(
            session=session,
            sandbox=FakeProbeSandbox(),
            command="nmap -Pn -sT --top-ports 100 127.0.0.1",
            intent="discover exposed tcp services",
            risk="active",
        )
    )

    published = publish_asset(
        run_dir=session.workspace_dir,
        asset_type="host",
        source="scanner:nmap",
        data={"host": "127.0.0.1", "status": "up"},
        evidence=[probe["evidence"]],
    )
    finished = finish_scan(
        run_dir=session.workspace_dir,
        result="no_open_services",
        summary="127.0.0.1 存活，但常见 TCP 端口未开放。",
        evidence=[probe["evidence"]],
    )

    assert published["published"] is True
    assert read_jsonl(session.workspace_dir / "assets.jsonl")[0]["artifact"].startswith(
        "artifacts/evidence/"
    )
    assert finished.success is True
    scanner_dirs = [
        Path(item).parts[2] for item in finished.artifacts if item.startswith("artifacts/scanner/")
    ]
    assert scanner_dirs
    assert all(_SHORT_SCAN_DIR_RE.fullmatch(name) for name in scanner_dirs)


def test_publish_asset_rejects_unknown_evidence(tmp_path):
    session = _session(tmp_path)

    with pytest.raises(ValidationError, match="unknown evidence"):
        publish_asset(
            run_dir=session.workspace_dir,
            asset_type="host",
            source="scanner:test",
            data={"host": "127.0.0.1"},
            evidence=["ev-missing"],
        )


def test_read_scan_context_is_compact(tmp_path):
    session = _session(tmp_path)
    probe = asyncio.run(
        run_probe(
            session=session,
            sandbox=FakeProbeSandbox(),
            command="echo ok",
            intent="produce evidence",
        )
    )
    context = read_scan_context(session=session)

    assert context["objective"] == "scanner runtime unit"
    assert "scanner_profile" in context
    assert "shared_summary" in context
    assert "suggested_next_actions" in context
    assert context["scripts"] == []
    assert context["evidence_summary"][0]["summary_path"] == probe["summary_path"]


def test_scanner_agent_uses_v2_tools(tmp_path):
    session = _session(tmp_path)
    manager = SandboxManager(SandboxConfig())

    agent = build_agent(role="scanner", session=session, sandbox=manager)
    names = {tool.name for tool in agent.tools}

    assert {
        "read_scan_context",
        "run_probe",
        "read_evidence",
        "publish_asset",
        "finish_scan",
        "write_script",
        "run_script",
    }.issubset(names)
    assert "append_assets" not in names
    assert "finish_task" not in names
    assert "exec_command" in names  # redirect stub, not the SDK Shell capability
    assert agent.capabilities == []


def test_report_writer_agent_has_no_shell(tmp_path):
    session = _session(tmp_path)
    manager = SandboxManager(SandboxConfig())

    agent = build_agent(role="report_writer", session=session, sandbox=manager)
    names = {tool.name for tool in agent.tools}

    assert "write_workspace" in names
    assert "read_assessment_context" in names
    assert "finish_task" in names
    assert "exec_command" not in names
    assert agent.capabilities == []


def _eval_like_workspace_root(tmp_path: Path, *, min_worker_chars: int = 190) -> Path:
    nested = (
        tmp_path
        / "workspace"
        / "evaluations"
        / "apb-native-smoke-2"
        / "cases"
        / "in-vitro_access_control_vm0"
        / "repeat-0"
        / "agent_workspace"
    )
    pad = "p"
    while True:
        worker = (
            nested / pad / "runs" / "in-vitro-access-control-vm0-r0" / "workers" / "sc-e68b3435"
        )
        if len(str(worker)) >= min_worker_chars:
            return nested / pad
        pad += "x" * 8


def test_finish_scan_survives_nested_eval_workspace(tmp_path):
    workspace_root = _eval_like_workspace_root(tmp_path)
    session = create_run_workspace(
        objective="nested eval finish_scan",
        scope={"targets": ["127.0.0.1"], "max_command_seconds": 90},
        workspace_root=workspace_root,
        run_id="in-vitro-access-control-vm0-r0",
    )
    worker = create_worker_session(
        session,
        worker_id="sc-e68b3435",
        objective="discover 192.168.1.0/24",
    )
    legacy_summary = (
        worker.workspace_dir / "artifacts" / "scanner" / _OLD_SCAN_SUMMARY_DIR / "summary.json"
    )
    assert len(str(legacy_summary)) > 260

    probe = asyncio.run(
        run_probe(
            session=worker,
            sandbox=FakeProbeSandbox(),
            command="nmap -Pn -sT --top-ports 100 127.0.0.1",
            intent="discover exposed tcp services",
            risk="active",
        )
    )
    finished = finish_scan(
        run_dir=worker.workspace_dir,
        result="host_discovered",
        summary="127.0.0.1 存活。",
        evidence=[probe["evidence"]],
    )

    summary_rel = next(item for item in finished.artifacts if item.startswith("artifacts/scanner/"))
    assert _SHORT_SCAN_DIR_RE.fullmatch(Path(summary_rel).parts[2])
    assert fsutil.is_file(worker.workspace_dir / summary_rel)
    assert len(str(worker.workspace_dir / summary_rel)) < len(str(legacy_summary))
