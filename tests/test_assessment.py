from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import pytest
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, UserError

import superrl.agent.assessment as assessment_module
from superrl.agent.assessment import (
    AssessmentAbort,
    ModelDrivenAssessmentConfig,
    ModelDrivenWorkerSubmitter,
    assessment_from_final_output,
    run_model_driven_assessment,
)
from superrl.agent.sdk import AgentRunResult
from superrl.runtime.models import AgentResult, RunSession, WorkerRole
from superrl.runtime.workspace import create_run_workspace
from superrl.sandbox.manager import SandboxConfig, SandboxManager


@dataclass(frozen=True)
class FakeSdkResult:
    final_output: dict[str, Any]


class FakeSandbox:
    pass


def _session(tmp_path) -> RunSession:
    return create_run_workspace(
        objective="authorized natural language assessment",
        scope={"targets": ["http://127.0.0.1"], "max_command_seconds": 60},
        workspace_root=tmp_path,
        run_id="model-driven-unit",
    )


def test_assessment_from_final_output_requires_finish_assessment(tmp_path):
    session = _session(tmp_path)

    incomplete = assessment_from_final_output(session, "plain final text")
    complete = assessment_from_final_output(
        session,
        {
            "assessment_completed": True,
            "run_id": session.run_id,
            "success": True,
            "summary": "done",
            "report_markdown": "report/final.md",
            "report_json": "report/final.json",
        },
    )
    # finish_assessment wire format is a JSON object string.
    from_json_string = assessment_from_final_output(
        session,
        (
            f'{{"assessment_completed": true, "run_id": "{session.run_id}", "success": true, '
            '"summary": "done-json", "report_markdown": "report/final.md", '
            '"report_json": "report/final.json"}'
        ),
    )
    from_python_repr = assessment_from_final_output(
        session,
        str(
            {
                "assessment_completed": True,
                "run_id": session.run_id,
                "success": True,
                "summary": "done-repr",
                "report_markdown": "report/final.md",
                "report_json": "report/final.json",
            }
        ),
    )

    assert incomplete.success is False
    assert "JSON 对象" in incomplete.summary
    assert "finish_assessment" in incomplete.summary
    assert complete.success is True
    assert complete.report_markdown == "report/final.md"
    assert from_json_string.success is True
    assert from_json_string.summary == "done-json"
    assert from_python_repr.success is False
    assert "JSON 对象" in from_python_repr.summary


def test_model_driven_submitter_runs_requested_worker_and_logs(tmp_path):
    session = _session(tmp_path)
    calls: list[tuple[WorkerRole, str]] = []

    async def fake_worker(role: WorkerRole, objective: str) -> AgentResult:
        calls.append((role, objective))
        return AgentResult(role=role, success=True, summary=f"{role} done", artifacts=[])

    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=FakeSandbox(),  # type: ignore[arg-type]
        config=ModelDrivenAssessmentConfig(),
        worker_runner=fake_worker,
    )

    result = asyncio.run(submitter.submit_task("scanner", "scan authorized target"))

    assert result.success is True
    assert calls == [("scanner", "scan authorized target")]
    assert submitter.results == [result]
    log_text = (session.run_root / "run.log").read_text(encoding="utf-8")
    assert "model_driven" in log_text
    assert "task_submitted" in log_text
    assert "task_result_returned" in log_text


def test_model_driven_assessment_runner_allows_orchestrator_to_call_multiple_workers(tmp_path):
    session = _session(tmp_path)
    worker_calls: list[tuple[WorkerRole, str]] = []

    async def fake_worker(role: WorkerRole, objective: str) -> AgentResult:
        worker_calls.append((role, objective))
        return AgentResult(role=role, success=True, summary=f"{role} done", artifacts=[])

    def fake_builder(
        *,
        session: RunSession,
        sandbox: FakeSandbox,
        submit_task: Any,
        model: str | None,
    ) -> Any:
        _ = session, sandbox, model
        return {"submit_task": submit_task}

    async def fake_orchestrator_runner(
        agent: Any,
        prompt: str,
        *,
        context: dict[str, Any],
        max_turns: int,
    ) -> FakeSdkResult:
        assert "natural language" in prompt
        assert context["run_id"] == session.run_id
        assert max_turns == 7
        await agent["submit_task"]("scanner", "discover assets")
        await agent["submit_task"]("vulnerability_agent", "analyze assets")
        await agent["submit_task"]("report_writer", "write report")
        return FakeSdkResult(
            final_output={
                "assessment_completed": True,
                "run_id": session.run_id,
                "success": True,
                "summary": "assessment complete",
                "report_markdown": "report/final.md",
                "report_json": "report/final.json",
            }
        )

    result = asyncio.run(
        run_model_driven_assessment(
            session=session,
            sandbox=FakeSandbox(),  # type: ignore[arg-type]
            objective="natural language objective",
            config=ModelDrivenAssessmentConfig(orchestrator_max_turns=7),
            worker_runner=fake_worker,
            orchestrator_runner=fake_orchestrator_runner,
            orchestrator_builder=fake_builder,  # type: ignore[arg-type]
        )
    )

    assert result.assessment.success is True
    assert [role for role, _objective in worker_calls] == [
        "scanner",
        "vulnerability_agent",
        "report_writer",
    ]
    assert [worker.role for worker in result.worker_results] == [
        "scanner",
        "vulnerability_agent",
        "report_writer",
    ]


def test_same_role_max_turns_twice_aborts_before_third_runner(tmp_path):
    session = _session(tmp_path)
    calls: list[tuple[WorkerRole, str]] = []

    async def thrashing_worker(role: WorkerRole, objective: str) -> AgentResult:
        calls.append((role, objective))
        return AgentResult(
            role=role,
            success=False,
            summary=f"{role} hit turn budget",
            error="Max turns (10) exceeded",
        )

    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=FakeSandbox(),  # type: ignore[arg-type]
        config=ModelDrivenAssessmentConfig(max_turn_failures_before_abort=2),
        worker_runner=thrashing_worker,
    )

    first = asyncio.run(submitter.submit_task("scanner", "scan once"))
    assert first.success is False
    assert len(calls) == 1

    with pytest.raises(AssessmentAbort) as raised:
        asyncio.run(submitter.submit_task("scanner", "scan again"))
    assert raised.value.role == "scanner"
    assert raised.value.consecutive_failures == 2
    assert len(calls) == 2

    with pytest.raises(AssessmentAbort):
        asyncio.run(submitter.submit_task("scanner", "scan third"))
    assert len(calls) == 2

    log_text = (session.run_root / "run.log").read_text(encoding="utf-8")
    assert "assessment_aborted" in log_text
    assert "max_turns_consecutive" in log_text


def test_max_turns_abort_is_per_role_and_resets_on_success(tmp_path):
    session = _session(tmp_path)
    calls: list[tuple[WorkerRole, str]] = []

    async def mixed_worker(role: WorkerRole, objective: str) -> AgentResult:
        calls.append((role, objective))
        if objective.startswith("fail"):
            return AgentResult(
                role=role,
                success=False,
                summary="turn budget",
                error="MaxTurnsExceeded",
            )
        return AgentResult(role=role, success=True, summary="ok", artifacts=[])

    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=FakeSandbox(),  # type: ignore[arg-type]
        config=ModelDrivenAssessmentConfig(max_turn_failures_before_abort=2),
        worker_runner=mixed_worker,
    )

    asyncio.run(submitter.submit_task("scanner", "fail-scanner-1"))
    asyncio.run(submitter.submit_task("vulnerability_agent", "fail-vuln-1"))
    assert len(calls) == 2

    asyncio.run(submitter.submit_task("scanner", "ok-scanner"))
    assert len(calls) == 3

    asyncio.run(submitter.submit_task("scanner", "fail-scanner-2"))
    with pytest.raises(AssessmentAbort) as raised:
        asyncio.run(submitter.submit_task("scanner", "fail-scanner-3"))
    assert raised.value.role == "scanner"
    assert len(calls) == 5


def test_model_driven_assessment_catches_assessment_abort(tmp_path):
    session = _session(tmp_path)
    worker_calls: list[tuple[WorkerRole, str]] = []

    async def thrashing_worker(role: WorkerRole, objective: str) -> AgentResult:
        worker_calls.append((role, objective))
        return AgentResult(
            role=role,
            success=False,
            summary="exhausted",
            error="Max turns exceeded",
        )

    def fake_builder(
        *,
        session: RunSession,
        sandbox: FakeSandbox,
        submit_task: Any,
        model: str | None,
    ) -> Any:
        _ = session, sandbox, model
        return {"submit_task": submit_task}

    async def fake_orchestrator_runner(
        agent: Any,
        prompt: str,
        *,
        context: dict[str, Any],
        max_turns: int,
    ) -> FakeSdkResult:
        _ = prompt, context, max_turns
        await agent["submit_task"]("scanner", "first")
        await agent["submit_task"]("scanner", "second")
        raise AssertionError("orchestrator should stop after AssessmentAbort")

    result = asyncio.run(
        run_model_driven_assessment(
            session=session,
            sandbox=FakeSandbox(),  # type: ignore[arg-type]
            objective="natural language objective",
            config=ModelDrivenAssessmentConfig(max_turn_failures_before_abort=2),
            worker_runner=thrashing_worker,
            orchestrator_runner=fake_orchestrator_runner,
            orchestrator_builder=fake_builder,  # type: ignore[arg-type]
        )
    )

    assert result.assessment.success is False
    assert "Aborted" in result.assessment.summary
    assert "scanner" in result.assessment.summary
    assert "max_turns" in result.assessment.summary
    assert len(worker_calls) == 2
    assert len(result.worker_results) == 2
    log_text = (session.run_root / "run.log").read_text(encoding="utf-8")
    assert "assessment_aborted" in log_text
    assert '"aborted": true' in log_text or '"aborted":true' in log_text


def test_model_driven_assessment_unwraps_assessment_abort_from_user_error(tmp_path):
    session = _session(tmp_path)
    worker_calls: list[tuple[WorkerRole, str]] = []

    async def thrashing_worker(role: WorkerRole, objective: str) -> AgentResult:
        worker_calls.append((role, objective))
        return AgentResult(
            role=role,
            success=False,
            summary="exhausted",
            error="Max turns exceeded",
        )

    def fake_builder(
        *,
        session: RunSession,
        sandbox: FakeSandbox,
        submit_task: Any,
        model: str | None,
    ) -> Any:
        _ = session, sandbox, model
        return {"submit_task": submit_task}

    async def fake_orchestrator_runner(
        agent: Any,
        prompt: str,
        *,
        context: dict[str, Any],
        max_turns: int,
    ) -> FakeSdkResult:
        _ = prompt, context, max_turns
        try:
            await agent["submit_task"]("scanner", "first")
            await agent["submit_task"]("scanner", "second")
        except AssessmentAbort as abort:
            raise UserError(f"Error running tool submit_task: {abort}") from abort
        raise AssertionError("expected AssessmentAbort")

    result = asyncio.run(
        run_model_driven_assessment(
            session=session,
            sandbox=FakeSandbox(),  # type: ignore[arg-type]
            objective="natural language objective",
            config=ModelDrivenAssessmentConfig(max_turn_failures_before_abort=2),
            worker_runner=thrashing_worker,
            orchestrator_runner=fake_orchestrator_runner,
            orchestrator_builder=fake_builder,  # type: ignore[arg-type]
        )
    )

    assert result.assessment.success is False
    assert "Aborted" in result.assessment.summary
    assert "scanner" in result.assessment.summary
    assert len(worker_calls) == 2


def test_model_driven_assessment_catches_model_behavior_error(tmp_path):
    session = _session(tmp_path)

    def fake_builder(
        *,
        session: RunSession,
        sandbox: FakeSandbox,
        submit_task: Any,
        model: str | None,
    ) -> Any:
        _ = session, sandbox, model, submit_task
        return {}

    async def fake_orchestrator_runner(
        agent: Any,
        prompt: str,
        *,
        context: dict[str, Any],
        max_turns: int,
    ) -> FakeSdkResult:
        _ = agent, prompt, context, max_turns
        raise ModelBehaviorError("Tool run not found in agent superrl-orchestrator")

    result = asyncio.run(
        run_model_driven_assessment(
            session=session,
            sandbox=FakeSandbox(),  # type: ignore[arg-type]
            objective="natural language objective",
            orchestrator_runner=fake_orchestrator_runner,
            orchestrator_builder=fake_builder,  # type: ignore[arg-type]
        )
    )

    assert result.assessment.success is False
    assert "模型行为错误" in result.assessment.summary
    assert "read_workspace" in result.assessment.summary
    assert "finish_assessment" in result.assessment.summary
    assert "Tool run not found" in result.assessment.summary
    log_text = (session.run_root / "run.log").read_text(encoding="utf-8")
    assert "orchestrator_model_behavior_error" in log_text


def test_report_writer_uses_dedicated_max_turns(tmp_path, monkeypatch):
    session = _session(tmp_path)
    captured: list[tuple[str, int]] = []

    async def fake_run_agent(**kwargs: Any) -> AgentRunResult:
        captured.append((str(kwargs["role"]), int(kwargs["max_turns"])))
        role = kwargs["role"]
        return AgentRunResult(
            role=role,
            final_output=json.dumps(
                {
                    "task_completed": True,
                    "role": role,
                    "success": True,
                    "summary": "done",
                    "artifacts": ["report/final.md"] if role == "report_writer" else [],
                    "error": None,
                }
            ),
        )

    monkeypatch.setattr(assessment_module, "run_agent", fake_run_agent)
    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=FakeSandbox(),  # type: ignore[arg-type]
        config=ModelDrivenAssessmentConfig(worker_max_turns=80, report_writer_max_turns=12),
    )

    report = asyncio.run(submitter.submit_task("report_writer", "write report"))
    scan = asyncio.run(submitter.submit_task("scanner", "discover assets"))

    assert report.success is True
    assert scan.success is True
    assert ("report_writer", 12) in captured
    assert ("scanner", 80) in captured
    assert submitter.config.to_dict()["report_writer_max_turns"] == 12


def test_worker_max_turns_runs_a_finish_task_handoff(tmp_path, monkeypatch):
    session = _session(tmp_path)
    calls: list[bool] = []
    worker_sessions: list[RunSession] = []

    async def fake_run_agent(**kwargs: Any) -> AgentRunResult:
        calls.append(bool(kwargs.get("handoff")))
        worker_sessions.append(kwargs["session"])
        if not kwargs.get("handoff"):
            raise MaxTurnsExceeded("worker max turns")
        return AgentRunResult(
            role="scanner",
            final_output=json.dumps(
                {
                    "role": "scanner",
                    "success": False,
                    "summary": "已完成资产发现，验证尚未完成。",
                    "artifacts": ["artifacts/scan/raw.txt"],
                    "error": None,
                    "task_completed": True,
                }
            ),
            usage={"requests": 1, "input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
        )

    monkeypatch.setattr(assessment_module, "run_agent", fake_run_agent)
    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=FakeSandbox(),  # type: ignore[arg-type]
        config=ModelDrivenAssessmentConfig(worker_handoff_max_turns=2),
    )

    result = asyncio.run(submitter.submit_task("scanner", "discover assets"))

    assert calls == [False, True]
    assert result.success is False
    assert result.summary == "已完成资产发现，验证尚未完成。"
    assert result.error == "max_turns_exceeded_after_handoff"
    assert submitter.usage["requests"] == 1
    assert result.worker_id is not None
    assert result.workspace == f"workers/{result.worker_id}"
    assert [item.worker_id for item in worker_sessions] == [result.worker_id, result.worker_id]
    assert [item.workspace_dir for item in worker_sessions] == [
        session.run_root / "workers" / result.worker_id,
        session.run_root / "workers" / result.worker_id,
    ]


def test_worker_missing_finish_task_runs_a_handoff(tmp_path, monkeypatch):
    session = _session(tmp_path)
    calls: list[bool] = []

    async def fake_run_agent(**kwargs: Any) -> AgentRunResult:
        calls.append(bool(kwargs.get("handoff")))
        if not kwargs.get("handoff"):
            return AgentRunResult(role="scanner", final_output=None)
        return AgentRunResult(
            role="scanner",
            final_output=json.dumps(
                {
                    "task_completed": True,
                    "role": "scanner",
                    "success": False,
                    "summary": "已记录资产，原 run 未正常收尾。",
                    "artifacts": [],
                }
            ),
        )

    monkeypatch.setattr(assessment_module, "run_agent", fake_run_agent)
    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=FakeSandbox(),  # type: ignore[arg-type]
        config=ModelDrivenAssessmentConfig(worker_handoff_max_turns=2),
    )

    result = asyncio.run(submitter.submit_task("scanner", "discover assets"))

    assert calls == [False, True]
    assert result.success is False
    assert result.summary == "已记录资产，原 run 未正常收尾。"
    assert result.error == "missing_finish_task_after_handoff"
    log_text = (session.run_root / "run.log").read_text(encoding="utf-8")
    assert "正常 run 未调用 finish_task" in log_text


def test_worker_execution_uses_fresh_sandbox_for_normal_run_and_handoff(tmp_path, monkeypatch):
    session = _session(tmp_path)
    template = SandboxManager(SandboxConfig())
    executions: list[Any] = []
    run_sessions: list[RunSession] = []

    class FakeExecutionSandbox:
        def __init__(self) -> None:
            self.started_with: tuple[RunSession, object] | None = None
            self.stopped = False

        async def start(self, run_session: RunSession, *, shared_published_dir) -> str:
            self.started_with = (run_session, shared_published_dir)
            return f"sandbox-{len(executions)}"

        async def stop(self) -> None:
            self.stopped = True

    def new_execution_manager() -> FakeExecutionSandbox:
        manager = FakeExecutionSandbox()
        executions.append(manager)
        return manager

    async def fake_run_agent(**kwargs: Any) -> AgentRunResult:
        run_sessions.append(kwargs["session"])
        if not kwargs["handoff"]:
            raise MaxTurnsExceeded("worker max turns")
        return AgentRunResult(
            role="scanner",
            final_output=json.dumps(
                {
                    "task_completed": True,
                    "role": "scanner",
                    "success": False,
                    "summary": "handoff completed",
                    "artifacts": [],
                }
            ),
        )

    monkeypatch.setattr(template, "new_execution_manager", new_execution_manager)
    monkeypatch.setattr(assessment_module, "run_agent", fake_run_agent)
    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=template,
        config=ModelDrivenAssessmentConfig(worker_handoff_max_turns=2),
    )

    result = asyncio.run(submitter.submit_task("scanner", "discover assets"))

    assert result.worker_id is not None
    assert len(executions) == 2
    assert all(item.stopped for item in executions)
    assert [item.started_with[0].workspace_dir for item in executions] == [
        session.run_root / "workers" / result.worker_id,
        session.run_root / "workers" / result.worker_id,
    ]
    assert all(
        item.started_with[1] == session.run_root / "shared" / "published" for item in executions
    )
    assert [item.sandbox_id for item in run_sessions] == ["sandbox-1", "sandbox-2"]


def test_orchestrator_max_turns_uses_handoff_output(tmp_path, monkeypatch):
    session = _session(tmp_path)

    def fake_builder(**_kwargs: Any) -> object:
        return object()

    async def fake_runner(*_args: Any, **_kwargs: Any) -> FakeSdkResult:
        raise MaxTurnsExceeded("orchestrator max turns")

    async def fake_handoff(**_kwargs: Any) -> tuple[dict[str, Any], dict[str, int]]:
        return (
            {
                "assessment_completed": True,
                "run_id": session.run_id,
                "success": False,
                "summary": "已完成扫描，报告尚未生成。",
                "report_markdown": None,
                "report_json": None,
            },
            {"requests": 1, "input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
        )

    monkeypatch.setattr(assessment_module, "_run_orchestrator_handoff", fake_handoff)
    result = asyncio.run(
        run_model_driven_assessment(
            session=session,
            sandbox=FakeSandbox(),  # type: ignore[arg-type]
            config=ModelDrivenAssessmentConfig(orchestrator_max_turns=1),
            orchestrator_runner=fake_runner,
            orchestrator_builder=fake_builder,  # type: ignore[arg-type]
        )
    )

    assert result.assessment.success is False
    assert result.assessment.summary == "已完成扫描，报告尚未生成。"
    assert result.orchestrator_final_output["assessment_completed"] is True


def test_orchestrator_missing_finish_assessment_runs_a_handoff(tmp_path, monkeypatch):
    session = _session(tmp_path)

    def fake_builder(**_kwargs: Any) -> object:
        return object()

    async def fake_runner(*_args: Any, **_kwargs: Any) -> FakeSdkResult:
        return FakeSdkResult(final_output={})

    async def fake_handoff(**kwargs: Any) -> tuple[dict[str, Any], dict[str, int]]:
        assert kwargs["reason"] == "正常 run 未调用 finish_assessment"
        return (
            {
                "assessment_completed": True,
                "run_id": session.run_id,
                "success": False,
                "summary": "worker 已运行，评估未正常收尾。",
                "report_markdown": None,
                "report_json": None,
            },
            {"requests": 1, "input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
        )

    monkeypatch.setattr(assessment_module, "_run_orchestrator_handoff", fake_handoff)
    result = asyncio.run(
        run_model_driven_assessment(
            session=session,
            sandbox=FakeSandbox(),  # type: ignore[arg-type]
            orchestrator_runner=fake_runner,
            orchestrator_builder=fake_builder,  # type: ignore[arg-type]
        )
    )

    assert result.assessment.success is False
    assert result.assessment.summary == "worker 已运行，评估未正常收尾。"
    assert result.orchestrator_final_output["assessment_completed"] is True
