from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from superrl.agent.sdk import _script_runtime_tools, build_agent
from superrl.runtime.models import ValidationError
from superrl.runtime.workspace import create_run_workspace, read_jsonl, read_workspace
from superrl.sandbox.manager import SandboxCommandResult, SandboxConfig, SandboxManager
from superrl.tools.scanner import read_scan_context
from superrl.tools.scripts import run_script, write_script

_SCRIPT_ID_RE = re.compile(r"^sc-[0-9a-f]{8}$")


class FakeScriptSandbox:
    def __init__(self, stdout: str = "ok\n", stderr: str = "", exit_code: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code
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
        return SandboxCommandResult(
            command=command,
            exit_code=self.exit_code,
            stdout=self.stdout,
            stderr=self.stderr,
        )


def _session(tmp_path: Path):
    return create_run_workspace(
        objective="script runtime unit",
        scope={"targets": ["127.0.0.1"], "max_command_seconds": 90},
        workspace_root=tmp_path,
        run_id="script-runtime-unit",
    )


def test_write_script_assigns_id_and_uses_model_filename(tmp_path):
    session = _session(tmp_path)
    source = "print('hello from try_ssh')\n"

    result = write_script(
        run_dir=session.workspace_dir,
        content=source,
        intent="probe ssh with a short python client",
        filename="try_ssh.py",
    )

    assert _SCRIPT_ID_RE.fullmatch(result["script_id"])
    assert result["filename"] == "try_ssh.py"
    assert result["chars"] == len(source)
    assert "path" not in result
    dumped = json.dumps(result)
    assert "/workspace" not in dumped
    assert source not in dumped
    written = session.workspace_dir / "artifacts" / "scripts" / result["script_id"] / "try_ssh.py"
    assert written.read_text(encoding="utf-8") == source


def test_write_script_rejects_pathful_and_non_python_filenames(tmp_path):
    session = _session(tmp_path)

    with pytest.raises(ValidationError, match="filename"):
        write_script(
            run_dir=session.workspace_dir,
            content="print(1)\n",
            intent="escape",
            filename="../try_ssh.py",
        )
    with pytest.raises(ValidationError, match="filename"):
        write_script(
            run_dir=session.workspace_dir,
            content="print(1)\n",
            intent="nested",
            filename="nested/try_ssh.py",
        )
    with pytest.raises(ValidationError, match="filename"):
        write_script(
            run_dir=session.workspace_dir,
            content="print(1)\n",
            intent="not python",
            filename="notes.txt",
        )


def test_write_script_overwrite_keeps_id_and_new_filename(tmp_path):
    session = _session(tmp_path)
    first = write_script(
        run_dir=session.workspace_dir,
        content="print('a')\n",
        intent="first draft",
        filename="a.py",
    )
    second = write_script(
        run_dir=session.workspace_dir,
        content="print('b')\n",
        intent="second draft",
        filename="b.py",
        script_id=first["script_id"],
    )

    assert second["script_id"] == first["script_id"]
    assert second["filename"] == "b.py"
    script_dir = session.workspace_dir / "artifacts" / "scripts" / first["script_id"]
    assert not (script_dir / "a.py").exists()
    assert (script_dir / "b.py").read_text(encoding="utf-8") == "print('b')\n"


def test_scripts_index_records_filename_not_source(tmp_path):
    session = _session(tmp_path)
    source = "SECRET_TOKEN = 'not-in-index'\nprint(SECRET_TOKEN)\n"
    result = write_script(
        run_dir=session.workspace_dir,
        content=source,
        intent="keep source on disk only",
        filename="try_ssh.py",
    )

    rows = read_jsonl(session.workspace_dir / "artifacts" / "scripts" / "index.jsonl")
    assert rows
    latest = rows[-1]
    assert latest["id"] == result["script_id"]
    assert latest["filename"] == "try_ssh.py"
    dumped = json.dumps(rows)
    assert "SECRET_TOKEN" not in dumped
    assert source not in dumped


def test_run_script_builds_python3_command_from_index(tmp_path):
    session = _session(tmp_path)
    written = write_script(
        run_dir=session.workspace_dir,
        content="print('ran')\n",
        intent="execute the saved script",
        filename="try_ssh.py",
    )
    sandbox = FakeScriptSandbox(stdout="ran\n")

    result = asyncio.run(
        run_script(
            session=session,
            sandbox=sandbox,
            script_id=written["script_id"],
        )
    )

    expected = f"python3 artifacts/scripts/{written['script_id']}/try_ssh.py"
    assert sandbox.commands == [(expected, 90)]
    assert result["script_id"] == written["script_id"]
    assert result["filename"] == "try_ssh.py"
    assert result["success"] is True
    assert "stdout" not in result
    assert result["evidence"].startswith("ev-")
    dumped = json.dumps(result)
    assert "/workspace" not in dumped
    assert "print('ran')" not in dumped
    evidence_dir = session.workspace_dir / "artifacts" / "evidence" / result["evidence"]
    assert (evidence_dir / "stdout.txt").read_text(encoding="utf-8") == "ran\n"


def test_run_script_quotes_argv(tmp_path):
    session = _session(tmp_path)
    written = write_script(
        run_dir=session.workspace_dir,
        content="import sys; print(sys.argv[1:])\n",
        intent="pass host argv",
        filename="try_ssh.py",
    )
    sandbox = FakeScriptSandbox()

    asyncio.run(
        run_script(
            session=session,
            sandbox=sandbox,
            script_id=written["script_id"],
            argv=["127.0.0.1", "has space"],
        )
    )

    command = sandbox.commands[0][0]
    assert command.startswith(f"python3 artifacts/scripts/{written['script_id']}/try_ssh.py ")
    assert "127.0.0.1" in command
    assert "'has space'" in command or '"has space"' in command


def test_run_script_rejects_unknown_script_id(tmp_path):
    session = _session(tmp_path)
    sandbox = FakeScriptSandbox()

    with pytest.raises(ValidationError, match="script_id"):
        asyncio.run(
            run_script(
                session=session,
                sandbox=sandbox,
                script_id="sc-deadbeef",
            )
        )
    assert sandbox.commands == []


def test_script_tools_are_shared_by_executing_workers(tmp_path):
    session = _session(tmp_path)
    manager = SandboxManager(SandboxConfig())
    tools = _script_runtime_tools(session=session, sandbox=manager)
    names = {tool.name for tool in tools}

    assert {"write_script", "run_script"} <= names
    write_schema = json.dumps(
        next(tool.params_json_schema for tool in tools if tool.name == "write_script")
    )
    run_schema = json.dumps(
        next(tool.params_json_schema for tool in tools if tool.name == "run_script")
    )
    assert "filename" in write_schema
    assert "script_id" in write_schema
    assert "content" in write_schema
    assert "intent" in write_schema
    assert "argv" in run_schema
    assert "python3" in run_schema or "python3" in next(
        tool.description for tool in tools if tool.name == "run_script"
    )

    scanner = build_agent(role="scanner", session=session, sandbox=manager)
    scanner_names = {tool.name for tool in scanner.tools}
    assert {"write_script", "run_script", "read_scan_context", "run_probe"} <= scanner_names

    reporter = build_agent(role="report_writer", session=session, sandbox=manager)
    reporter_names = {tool.name for tool in reporter.tools}
    assert "write_script" not in reporter_names
    assert "run_script" not in reporter_names


def test_script_id_filename_mapping_is_in_scan_and_workspace_context(tmp_path):
    session = _session(tmp_path)
    source = "print('keep source off context')\n"
    written = write_script(
        run_dir=session.workspace_dir,
        content=source,
        intent="banner grab helper",
        filename="try_ssh.py",
    )

    context = read_scan_context(session=session)
    workspace = read_workspace(session.workspace_dir)

    expected = {
        "script_id": written["script_id"],
        "filename": "try_ssh.py",
        "intent": "banner grab helper",
    }
    assert expected in context["scripts"]
    assert expected in workspace["scripts"]
    assert source not in json.dumps(context["scripts"])
    assert source not in json.dumps(workspace["scripts"])
