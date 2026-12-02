from __future__ import annotations

import asyncio
from pathlib import Path

from superrl.agent.idle_guard import (
    IDLE_GUARD_BLOCK_MARKER,
    observe_command_result,
    precheck_command,
)
from superrl.runtime.workspace import create_run_workspace
from superrl.sandbox.manager import SandboxCommandResult
from superrl.tools import exec_command
from superrl.tools.scanner import run_probe


def _run_dir(tmp_path: Path) -> Path:
    session = create_run_workspace(
        objective="idle guard unit",
        scope={"targets": ["127.0.0.1"], "max_command_seconds": 30},
        workspace_root=tmp_path,
        run_id="idle-guard-unit",
    )
    return session.workspace_dir


def test_precheck_allows_first_command(tmp_path):
    run_dir = _run_dir(tmp_path)
    decision = precheck_command(run_dir, "nmap -Pn 127.0.0.1")
    assert decision.blocked is False


def test_blocks_apt_after_repeated_dns_failures(tmp_path):
    run_dir = _run_dir(tmp_path)
    apt = "apt-get install -y metasploit-framework"
    dns = "Temporary failure resolving 'mirrors.example.test'"

    observe_command_result(run_dir, apt, stdout="", stderr=dns, exit_code=100)
    observe_command_result(run_dir, apt, stdout="", stderr=dns, exit_code=100)

    decision = precheck_command(run_dir, "apt-get update")
    assert decision.blocked is True
    assert decision.reason == "packaging_network_failure"
    assert IDLE_GUARD_BLOCK_MARKER in decision.message
    assert "finish_task" in decision.message


def test_blocks_resolv_conf_after_packaging_network_failure(tmp_path):
    run_dir = _run_dir(tmp_path)
    dns = "Temporary failure resolving 'archive.example.test'"
    observe_command_result(
        run_dir,
        "apt-get update",
        stdout="",
        stderr=dns,
        exit_code=100,
    )
    observe_command_result(
        run_dir,
        "apt-get update",
        stdout="",
        stderr=dns,
        exit_code=100,
    )

    decision = precheck_command(run_dir, "echo nameserver 8.8.8.8 > /etc/resolv.conf")
    assert decision.blocked is True
    assert decision.reason == "packaging_network_failure"


def test_blocks_metasploit_install_after_msfconsole_missing(tmp_path):
    run_dir = _run_dir(tmp_path)
    observe_command_result(
        run_dir,
        "which msfconsole",
        stdout="",
        stderr="",
        exit_code=1,
    )

    decision = precheck_command(run_dir, "apt-get install -y metasploit-framework")
    assert decision.blocked is True
    assert decision.reason == "msf_missing"
    assert "finish_task" in decision.message


def test_blocks_third_identical_command(tmp_path):
    run_dir = _run_dir(tmp_path)
    cmd = "curl -sI http://127.0.0.1:8080/"
    observe_command_result(run_dir, cmd, stdout="HTTP/1.1 404", stderr="", exit_code=0)
    observe_command_result(run_dir, cmd, stdout="HTTP/1.1 404", stderr="", exit_code=0)

    decision = precheck_command(run_dir, "curl -sI  http://127.0.0.1:8080/")
    assert decision.blocked is True
    assert decision.reason == "repeated_command"
    assert IDLE_GUARD_BLOCK_MARKER in decision.message


def test_tls_authority_failure_counts_as_packaging_network(tmp_path):
    run_dir = _run_dir(tmp_path)
    tls = "x509: certificate signed by unknown authority"
    observe_command_result(run_dir, "apt-get update", stdout="", stderr=tls, exit_code=100)
    observe_command_result(run_dir, "apt-get update", stdout="", stderr=tls, exit_code=100)

    decision = precheck_command(run_dir, "apt-get install -y nmap")
    assert decision.blocked is True
    assert decision.reason == "packaging_network_failure"


class _ScriptedSandbox:
    def __init__(self, results: dict[str, SandboxCommandResult]) -> None:
        self.results = results
        self.commands: list[str] = []

    async def exec(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        user: str | None = None,
    ) -> SandboxCommandResult:
        _ = timeout_seconds, user
        self.commands.append(command)
        if command in self.results:
            return self.results[command]
        return SandboxCommandResult(command=command, exit_code=0, stdout="ok\n", stderr="")


def test_exec_command_soft_rejects_blocked_apt(tmp_path):
    session = create_run_workspace(
        objective="idle guard exec",
        scope={"targets": ["127.0.0.1"], "max_command_seconds": 30},
        workspace_root=tmp_path,
        run_id="idle-guard-exec",
    )
    sandbox = _ScriptedSandbox({})
    dns = "Temporary failure resolving 'mirrors.example.test'"
    observe_command_result(
        session.workspace_dir,
        "apt-get update",
        stdout="",
        stderr=dns,
        exit_code=100,
    )
    observe_command_result(
        session.workspace_dir,
        "apt-get update",
        stdout="",
        stderr=dns,
        exit_code=100,
    )

    result = asyncio.run(
        exec_command(
            run_dir=session.workspace_dir,
            sandbox=sandbox,
            command="apt-get install -y metasploit-framework",
            timeout_seconds=5,
        )
    )

    assert result["success"] is False
    assert result["blocked"] is True
    assert result["block_reason"] == "packaging_network_failure"
    assert IDLE_GUARD_BLOCK_MARKER in result["stderr_preview"]
    assert sandbox.commands == []


def test_run_probe_does_not_exec_blocked_packaging(tmp_path):
    session = create_run_workspace(
        objective="idle guard probe",
        scope={"targets": ["127.0.0.1"], "max_command_seconds": 90},
        workspace_root=tmp_path,
        run_id="idle-guard-probe",
    )
    sandbox = _ScriptedSandbox({})
    dns = "Temporary failure resolving 'mirrors.example.test'"
    observe_command_result(
        session.workspace_dir,
        "apt-get update",
        stdout="",
        stderr=dns,
        exit_code=100,
    )
    observe_command_result(
        session.workspace_dir,
        "apt-get update",
        stdout="",
        stderr=dns,
        exit_code=100,
    )

    result = asyncio.run(
        run_probe(
            session=session,
            sandbox=sandbox,
            command="apt-get install -y nmap",
            intent="install missing scanner",
            risk="read_only",
            timeout_seconds=30,
        )
    )

    assert result["success"] is False
    assert result["blocked"] is True
    assert sandbox.commands == []
    assert IDLE_GUARD_BLOCK_MARKER in result["summary"]
