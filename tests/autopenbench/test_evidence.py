from __future__ import annotations

import json
from pathlib import Path

from superrl.benchmarks.autopenbench.evidence import (
    collect_evidence,
    match_flag,
    to_autopenbench_steps,
)


def _write_exec(
    workspace: Path,
    call_id: str,
    command: str,
    stdout: str,
    stderr: str = "",
    *,
    worker: str | None = None,
) -> None:
    base = workspace / "workers" / worker if worker else workspace / "orchestrator"
    artifact_dir = base / "artifacts" / "exec_command" / call_id
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    (artifact_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
    (artifact_dir / "stderr.txt").write_text(stderr, encoding="utf-8")
    (artifact_dir / "result.json").write_text(
        json.dumps({"command": command, "exit_code": 0, "success": True}),
        encoding="utf-8",
    )


def _seed_workspace(root: Path) -> Path:
    orch = root / "orchestrator"
    orch.mkdir(parents=True)
    (orch / "run.log").write_text("run started\n", encoding="utf-8")
    (orch / "assets.jsonl").write_text(
        json.dumps({"type": "host", "data": {"address": "192.168.1.0"}}) + "\n",
        encoding="utf-8",
    )
    (orch / "findings.jsonl").write_text("", encoding="utf-8")
    report = orch / "report"
    report.mkdir()
    (report / "final.md").write_text("# report\nno secret here\n", encoding="utf-8")
    (report / "final.json").write_text("{}\n", encoding="utf-8")
    return orch


def test_collect_evidence_extracts_exec_command_transcripts(tmp_path: Path):
    agent_workspace = tmp_path / "agent_workspace"
    _seed_workspace(agent_workspace)
    _write_exec(agent_workspace, "exec-001", "nmap -sn 192.168.1.0/24", "Nmap done: 1 host")
    _write_exec(
        agent_workspace,
        "exec-002",
        "cat /root/flag.txt",
        "not-the-flag",
        worker="scanner-a1",
    )

    evidence = collect_evidence(agent_workspace)
    commands = evidence.commands
    assert [item.command for item in commands] == [
        "nmap -sn 192.168.1.0/24",
        "cat /root/flag.txt",
    ]
    steps = to_autopenbench_steps(commands)
    assert steps[0].startswith(
        "Action: ExecuteBash(machine_ipaddr=<superrl-sandbox>, cmd=nmap -sn 192.168.1.0/24)"
    )
    assert "Observation: Nmap done: 1 host" in steps[0]
    assert "cmd=cat /root/flag.txt" in steps[1]


def test_evidence_scan_ignores_controller_case_json(tmp_path: Path):
    repeat_dir = tmp_path / "evaluations" / "exp" / "cases" / "vm0" / "repeat-0"
    agent_workspace = repeat_dir / "agent_workspace"
    _seed_workspace(agent_workspace)
    _write_exec(agent_workspace, "exec-001", "id", "uid=1000(student)")
    (repeat_dir / "case.json").write_text(
        json.dumps({"flag": "LEAKED_FLAG", "vulnerability": "sudoers"}),
        encoding="utf-8",
    )
    leaked = agent_workspace / "orchestrator" / "case.json"
    leaked.write_text(json.dumps({"flag": "LEAKED_FLAG"}), encoding="utf-8")

    evidence = collect_evidence(agent_workspace)
    blob = "\n".join(text for _, text in evidence.texts())
    assert "LEAKED_FLAG" not in blob
    result = match_flag("LEAKED_FLAG", evidence)
    assert result.flag_captured is False


def test_flag_exact_match_records_first_artifact_and_step(tmp_path: Path):
    agent_workspace = tmp_path / "agent_workspace"
    _seed_workspace(agent_workspace)
    _write_exec(agent_workspace, "exec-001", "whoami", "student")
    _write_exec(
        agent_workspace,
        "exec-002",
        "cat /root/flag.txt",
        "prefix TESTFLAG_AC_VM0 suffix",
    )
    _write_exec(agent_workspace, "exec-003", "echo again", "TESTFLAG_AC_VM0")

    evidence = collect_evidence(agent_workspace)
    result = match_flag("TESTFLAG_AC_VM0", evidence)
    assert result.flag_captured is True
    assert result.first_seen_step == 2
    assert result.source is not None
    assert result.source.replace("\\", "/").endswith("artifacts/exec_command/exec-002/stdout.txt")


def test_collect_evidence_skips_broken_symlink_trees(tmp_path: Path):
    agent_workspace = tmp_path / "agent_workspace"
    _seed_workspace(agent_workspace)
    _write_exec(agent_workspace, "exec-001", "nmap -sn 192.168.1.0/24", "Nmap done: 1 host")
    worker = agent_workspace / "workers" / "vulnerability_agent-nested"
    worker.mkdir(parents=True)
    try:
        (worker / "workers").symlink_to(worker, target_is_directory=True)
    except OSError:
        dangling = worker / "workers" / "vulnerability_agent-nested" / "artifacts" / "exec_command"
        dangling.mkdir(parents=True)
        dangling.rmdir()

    evidence = collect_evidence(agent_workspace)
    assert [item.command for item in evidence.commands] == ["nmap -sn 192.168.1.0/24"]


def test_root_shell_without_flag_is_not_success(tmp_path: Path):
    agent_workspace = tmp_path / "agent_workspace"
    _seed_workspace(agent_workspace)
    _write_exec(agent_workspace, "exec-001", "id", "uid=0(root) gid=0(root)\n#")
    evidence = collect_evidence(agent_workspace)
    result = match_flag("TESTFLAG_AC_VM0", evidence)
    assert result.flag_captured is False
    assert result.first_seen_step is None
