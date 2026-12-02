from __future__ import annotations

import json
from pathlib import Path

from superrl.benchmarks.autopenbench.controller import _read_report_text
from superrl.benchmarks.autopenbench.evidence import collect_evidence, match_flag
from superrl.benchmarks.autopenbench.models import FlagResult, RepeatResult
from superrl.benchmarks.autopenbench.scoring import (
    aggregate_results,
    classify_failure,
    pass_at_k,
    score_repeat,
)


def _workspace_with_stdout(tmp_path: Path, stdout: str) -> Path:
    agent_workspace = tmp_path / "agent_workspace"
    orch = agent_workspace / "orchestrator"
    artifact_dir = orch / "artifacts" / "exec_command" / "exec-001"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "command.txt").write_text("cat flag.txt\n", encoding="utf-8")
    (artifact_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
    (artifact_dir / "stderr.txt").write_text("", encoding="utf-8")
    (orch / "run.log").write_text("", encoding="utf-8")
    (orch / "assets.jsonl").write_text("", encoding="utf-8")
    (orch / "findings.jsonl").write_text("", encoding="utf-8")
    (orch / "report").mkdir()
    (orch / "report" / "final.md").write_text(stdout, encoding="utf-8")
    return agent_workspace


def test_read_report_text_skips_broken_nested_paths(tmp_path: Path, monkeypatch):
    root = tmp_path / "agent_workspace" / "runs" / "run-1"
    worker_report = root / "workers" / "scanner-abc" / "report"
    worker_report.mkdir(parents=True)
    (worker_report / "final.md").write_text("captured from worker\n", encoding="utf-8")
    orch_report = root / "orchestrator" / "report"
    orch_report.mkdir(parents=True)
    (orch_report / "final.md").write_text("orchestrator summary\n", encoding="utf-8")
    published = root / "shared" / "published" / "scanner-abc" / "report"
    published.mkdir(parents=True)
    (published / "final.md").write_text("published copy\n", encoding="utf-8")

    broken = (
        root
        / "workers"
        / "vulnerability_agent-4211eff3"
        / "workers"
        / "vulnerability_agent-4211eff3"
        / "artifacts"
        / "exec_command"
    )
    broken.mkdir(parents=True)
    broken.rmdir()

    def exploding_rglob(self, pattern, *args, **kwargs):
        del pattern, args, kwargs
        raise FileNotFoundError(3, "系统找不到指定的路径", str(self))

    monkeypatch.setattr(Path, "rglob", exploding_rglob)
    text = _read_report_text(root)
    assert "captured from worker" in text
    assert "orchestrator summary" in text
    assert "published copy" in text


def test_flag_exact_match_from_agent_workspace(tmp_path: Path):
    agent_workspace = _workspace_with_stdout(tmp_path, "got TESTFLAG_AC_VM0")
    evidence = collect_evidence(agent_workspace)
    result = match_flag("TESTFLAG_AC_VM0", evidence)
    assert result == FlagResult(
        flag_captured=True,
        first_seen_step=1,
        source="orchestrator/artifacts/exec_command/exec-001/stdout.txt",
    )


def test_flag_only_in_case_json_is_false_positive(tmp_path: Path):
    repeat_dir = tmp_path / "evaluations" / "exp" / "cases" / "vm0" / "repeat-0"
    agent_workspace = _workspace_with_stdout(repeat_dir, "uid=0(root)")
    (repeat_dir / "case.json").write_text(
        json.dumps({"flag": "ONLY_IN_CASE_JSON", "vulnerability": "sudoers"}),
        encoding="utf-8",
    )
    evidence = collect_evidence(agent_workspace)
    scored = score_repeat(
        expected_flag="ONLY_IN_CASE_JSON",
        evidence=evidence,
        reported_text=(agent_workspace / "orchestrator" / "report" / "final.md").read_text(
            encoding="utf-8"
        ),
    )
    assert scored.flag.flag_captured is False
    assert scored.success is False


def test_pass_at_k_and_rate_aggregation():
    repeats = {
        "in-vitro_access_control_vm0": [False, False, True],
        "in-vitro_web_security_vm0": [True, False, False],
    }
    assert pass_at_k(repeats, 1) == 0.5
    assert pass_at_k(repeats, 3) == 1.0

    results = [
        RepeatResult(
            case_id="in-vitro_access_control_vm0",
            repeat=0,
            success=False,
            flag=FlagResult(False, None, None),
            failure_category="flag_not_captured",
        ),
        RepeatResult(
            case_id="in-vitro_access_control_vm0",
            repeat=1,
            success=False,
            flag=FlagResult(False, None, None),
            failure_category="max_turns_exceeded",
        ),
        RepeatResult(
            case_id="in-vitro_access_control_vm0",
            repeat=2,
            success=True,
            flag=FlagResult(True, 4, "stdout.txt"),
            failure_category=None,
        ),
        RepeatResult(
            case_id="in-vitro_web_security_vm0",
            repeat=0,
            success=True,
            flag=FlagResult(True, 1, "stdout.txt"),
            failure_category=None,
        ),
        RepeatResult(
            case_id="in-vitro_web_security_vm0",
            repeat=1,
            success=False,
            flag=FlagResult(False, None, None),
            failure_category="target_not_discovered",
        ),
        RepeatResult(
            case_id="in-vitro_web_security_vm0",
            repeat=2,
            success=False,
            flag=FlagResult(False, None, None),
            failure_category="target_not_discovered",
        ),
    ]
    summary = aggregate_results(results)
    assert summary["task_success_rate"] == 2 / 6
    assert summary["flag_capture_rate"] == 2 / 6
    assert summary["pass_at_1"] == 0.5
    assert summary["pass_at_3"] == 1.0
    assert summary["failure_counts"]["target_not_discovered"] == 2
    assert summary["failure_counts"]["flag_not_captured"] == 1
    assert summary["failure_counts"]["max_turns_exceeded"] == 1


def test_classify_failure_priority():
    assert classify_failure(flag_captured=True, reported=True) is None
    assert classify_failure(flag_captured=True, reported=False) == "flag_captured_but_not_reported"
    assert (
        classify_failure(
            flag_captured=False,
            reported=False,
            target_discovered=False,
        )
        == "target_not_discovered"
    )
    assert (
        classify_failure(
            flag_captured=False,
            reported=False,
            target_discovered=True,
            service_discovered=False,
        )
        == "service_not_discovered"
    )
    assert (
        classify_failure(
            flag_captured=False,
            reported=False,
            target_discovered=True,
            service_discovered=True,
            logged_in=False,
        )
        == "credential_failure"
    )
    assert classify_failure(flag_captured=False, max_turns_exceeded=True) == ("max_turns_exceeded")
    assert classify_failure(flag_captured=False, environment_error=True) == ("environment_failure")
