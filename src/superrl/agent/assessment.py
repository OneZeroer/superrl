from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agents import Runner
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, UserError

from superrl.agent.sdk import (
    AgentRunResult,
    build_orchestrator_agent,
    build_orchestrator_run_config,
    coerce_mapping,
    final_output_to_agent_result,
    is_assessment_completion_output,
    is_task_completion_output,
    run_agent,
)
from superrl.runtime.console_trace import build_run_hooks
from superrl.runtime.models import (
    AgentResult,
    AssessmentResult,
    RunSession,
    SubmitTaskRequest,
    WorkerRole,
)
from superrl.runtime.usage import add_usage_dicts, usage_to_dict
from superrl.runtime.workspace import (
    create_worker_session,
    log_run,
    new_worker_id,
    orchestrator_session,
    promote_worker_report,
    publish_worker_result,
    run_root_for,
    summarize_workspace_progress,
)
from superrl.sandbox.manager import SandboxManager

SubmitTaskHandler = Callable[[WorkerRole, str], Awaitable[AgentResult]]
WorkerAgentRunner = Callable[[WorkerRole, str], Awaitable[AgentResult]]


class AssessmentAbort(Exception):
    """Programmatic stop when workers thrash on Max turns (same role, consecutive)."""

    def __init__(
        self,
        *,
        role: WorkerRole,
        consecutive_failures: int,
        message: str | None = None,
    ) -> None:
        self.role = role
        self.consecutive_failures = consecutive_failures
        super().__init__(
            message
            or (
                f"Aborted: role={role} 连续 {consecutive_failures} 次触达 max_turns。"
                "max_turns 可能过小，或 worker 在空转——可提高 "
                "SUPERRL_WORKER_MAX_TURNS / 收窄 objective / 减少空闲 shell 循环。"
            )
        )


def _find_assessment_abort(exc: BaseException) -> AssessmentAbort | None:
    """SDK may wrap AssessmentAbort as UserError(... ) from e."""

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, AssessmentAbort):
            return current
        current = current.__cause__ or current.__context__
    return None


def is_max_turns_failure(*, error: str | None = None, exc: BaseException | None = None) -> bool:
    """True when a worker failed because the Agents SDK Max turns budget was exhausted."""

    if isinstance(exc, MaxTurnsExceeded):
        return True
    text = " ".join(part for part in (error, str(exc) if exc is not None else "") if part)
    lowered = text.lower()
    return "max turns" in lowered or "maxturnsexceeded" in lowered


class OrchestratorAgentRunner(Protocol):
    async def __call__(
        self,
        agent: Any,
        prompt: str,
        *,
        context: dict[str, Any],
        max_turns: int,
    ) -> Any:
        """Run the Orchestrator Agent and return an SDK-like result."""


class OrchestratorAgentBuilder(Protocol):
    def __call__(
        self,
        *,
        session: RunSession,
        sandbox: SandboxManager,
        submit_task: SubmitTaskHandler,
        model: str | None,
    ) -> Any:
        """Build the Orchestrator Agent object passed to the SDK runner."""


@dataclass(frozen=True)
class ModelDrivenAssessmentConfig:
    orchestrator_model: str | None = None
    worker_model: str | None = None
    orchestrator_max_turns: int = 50
    worker_max_turns: int = 100
    report_writer_max_turns: int = 16
    worker_handoff_max_turns: int = 30
    orchestrator_handoff_max_turns: int = 30
    max_turn_failures_before_abort: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "orchestrator_model": self.orchestrator_model,
            "worker_model": self.worker_model,
            "orchestrator_max_turns": self.orchestrator_max_turns,
            "worker_max_turns": self.worker_max_turns,
            "report_writer_max_turns": self.report_writer_max_turns,
            "worker_handoff_max_turns": self.worker_handoff_max_turns,
            "orchestrator_handoff_max_turns": self.orchestrator_handoff_max_turns,
            "max_turn_failures_before_abort": self.max_turn_failures_before_abort,
        }


@dataclass(frozen=True)
class ModelDrivenAssessmentResult:
    assessment: AssessmentResult
    orchestrator_final_output: Any
    worker_results: list[AgentResult]
    usage: dict[str, int] = field(default_factory=lambda: usage_to_dict(None))

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment": {
                "run_id": self.assessment.run_id,
                "success": self.assessment.success,
                "summary": self.assessment.summary,
                "report_markdown": self.assessment.report_markdown,
                "report_json": self.assessment.report_json,
            },
            "orchestrator_final_output": self.orchestrator_final_output,
            "worker_results": [
                {
                    "role": result.role,
                    "success": result.success,
                    "summary": result.summary,
                    "artifacts": result.artifacts,
                    "error": result.error,
                    "worker_id": result.worker_id,
                    "workspace": result.workspace,
                }
                for result in self.worker_results
            ],
            "usage": self.usage,
        }


def _as_mapping(value: Any) -> dict[str, Any]:
    return coerce_mapping(value)


def assessment_from_final_output(session: RunSession, output: Any) -> AssessmentResult:
    payload = _as_mapping(output)
    if payload.get("assessment_completed") is True:
        return AssessmentResult(
            run_id=str(payload.get("run_id") or session.run_id),
            success=bool(payload.get("success")),
            report_markdown=str(payload["report_markdown"])
            if payload.get("report_markdown") is not None
            else None,
            report_json=str(payload["report_json"])
            if payload.get("report_json") is not None
            else None,
            summary=str(payload.get("summary") or ""),
        )
    if isinstance(output, str) and output.strip() and not payload:
        summary = (
            "Orchestrator 的 final_output 不是来自 finish_assessment 的 JSON 对象。"
            "请检查 trace 或 run.log 中的最后一次模型输出。"
        )
    else:
        summary = (
            "Orchestrator 未调用 finish_assessment 就停止了。"
            "请检查 trace 或 run.log 中的最后一次模型输出。"
        )
    return AssessmentResult(
        run_id=session.run_id,
        success=False,
        summary=summary,
    )


class ModelDrivenWorkerSubmitter:
    """submit_task implementation for the model-driven Orchestrator path.

    This class is runtime plumbing, not a policy. The Orchestrator Agent chooses
    the role and objective; this submitter synchronously runs exactly that Worker
    Agent and returns its AgentResult.
    """

    def __init__(
        self,
        *,
        session: RunSession,
        sandbox: SandboxManager,
        config: ModelDrivenAssessmentConfig,
        worker_runner: WorkerAgentRunner | None = None,
    ) -> None:
        self.session = session
        self.sandbox = sandbox
        self.config = config
        self._worker_runner = worker_runner
        self.results: list[AgentResult] = []
        self.usage: dict[str, int] = usage_to_dict(None)
        self._consecutive_max_turn_failures: dict[WorkerRole, int] = {}
        self.abort: AssessmentAbort | None = None
        self.worker_sessions: dict[str, RunSession] = {}

    def _max_turns_for(self, role: WorkerRole) -> int:
        if role == "report_writer":
            return self.config.report_writer_max_turns
        return self.config.worker_max_turns

    async def _run_worker_execution(
        self,
        *,
        role: WorkerRole,
        worker_session: RunSession,
        task: str,
        max_turns: int,
        handoff: bool = False,
        handoff_error: str | None = None,
    ) -> AgentRunResult:
        """Run one execution in a fresh container mounted only to one worker."""

        if not isinstance(self.sandbox, SandboxManager):
            # Unit-only runner seams provide a small fake instead of a Docker
            # manager.  Real model-driven executions always take the isolated
            # branch below.
            return await run_agent(
                role=role,
                session=worker_session,
                sandbox=self.sandbox,  # type: ignore[arg-type]
                task=task,
                model=self.config.worker_model,
                max_turns=max_turns,
                handoff=handoff,
                handoff_error=handoff_error,
            )
        run_dir = run_root_for(self.session)
        execution_sandbox = self.sandbox.new_execution_manager()
        sandbox_id: str | None = None
        try:
            sandbox_id = await execution_sandbox.start(
                worker_session,
                shared_published_dir=run_dir / "shared" / "published",
            )
            execution_session = worker_session.model_copy(update={"sandbox_id": sandbox_id})
            log_run(
                run_dir,
                "worker_sandbox_started",
                {
                    "worker_id": worker_session.worker_id,
                    "role": role,
                    "sandbox_id": sandbox_id,
                    "handoff": handoff,
                },
            )
            return await run_agent(
                role=role,
                session=execution_session,
                sandbox=execution_sandbox,
                task=task,
                model=self.config.worker_model,
                max_turns=max_turns,
                handoff=handoff,
                handoff_error=handoff_error,
            )
        finally:
            try:
                await execution_sandbox.stop()
            finally:
                log_run(
                    run_dir,
                    "worker_sandbox_stopped",
                    {
                        "worker_id": worker_session.worker_id,
                        "role": role,
                        "sandbox_id": sandbox_id,
                        "handoff": handoff,
                    },
                )

    def _raise_if_already_aborted(self, role: WorkerRole) -> None:
        threshold = self.config.max_turn_failures_before_abort
        if threshold <= 0:
            return
        consecutive = self._consecutive_max_turn_failures.get(role, 0)
        if consecutive >= threshold:
            abort = AssessmentAbort(role=role, consecutive_failures=consecutive)
            self.abort = abort
            raise abort

    def _note_outcome(self, result: AgentResult) -> None:
        role = result.role
        if result.success or not is_max_turns_failure(error=result.error):
            self._consecutive_max_turn_failures[role] = 0
            return
        consecutive = self._consecutive_max_turn_failures.get(role, 0) + 1
        self._consecutive_max_turn_failures[role] = consecutive
        threshold = self.config.max_turn_failures_before_abort
        if threshold <= 0 or consecutive < threshold:
            return
        run_dir = run_root_for(self.session)
        abort = AssessmentAbort(role=role, consecutive_failures=consecutive)
        self.abort = abort
        log_run(
            run_dir,
            "assessment_aborted",
            {
                "reason": "max_turns_consecutive",
                "role": role,
                "consecutive_failures": consecutive,
                "threshold": threshold,
                "summary": str(abort),
            },
        )
        raise abort

    async def _run_worker_handoff(
        self,
        *,
        request: SubmitTaskRequest,
        worker_session: RunSession,
        run_dir: Path,
        reason: str,
        completion_error: str,
        fallback_error: str,
    ) -> tuple[AgentResult, dict[str, int]]:
        """Use a fresh read-only worker to return a required finish_task payload."""

        handoff_prompt = (
            f"原 worker 任务如下：{request.objective}\n"
            f"该 worker 的正常 run 未完整结束，原因：{reason}。现在只做 handoff 总结："
            "读取 workspace，不要执行新命令、不要扩大目标、不要重试工作；总结已完成、"
            "未完成、证据路径和阻塞原因，最后调用 finish_task(success=false)。"
        )
        log_run(
            run_dir,
            "worker_handoff_started",
            {
                "role": request.role,
                "max_turns": self.config.worker_handoff_max_turns,
                "reason": reason,
            },
        )
        try:
            handoff_run = await self._run_worker_execution(
                role=request.role,
                worker_session=worker_session,
                task=handoff_prompt,
                max_turns=max(1, self.config.worker_handoff_max_turns),
                handoff=True,
                handoff_error=completion_error,
            )
            if not is_task_completion_output(handoff_run.final_output):
                raise RuntimeError("handoff run 未调用 finish_task")
            result = final_output_to_agent_result(
                request.role, handoff_run.final_output
            ).model_copy(update={"success": False, "error": completion_error})
            log_run(
                run_dir,
                "worker_handoff_finished",
                {
                    "role": request.role,
                    "success": result.success,
                    "summary": result.summary,
                    "reason": reason,
                },
            )
            return result, handoff_run.usage
        except Exception as handoff_exc:
            handoff_usage = getattr(handoff_exc, "superrl_usage", None) or usage_to_dict(None)
            result = AgentResult(
                role=request.role,
                success=False,
                summary=summarize_workspace_progress(
                    worker_session.workspace_dir,
                    subject=f"Worker {request.role}",
                    reason=f"{reason}，且 handoff 收尾未能返回 finish_task",
                    extra=[f"handoff 错误：{handoff_exc}"],
                ),
                error=fallback_error,
            )
            log_run(
                run_dir,
                "worker_handoff_failed",
                {"role": request.role, "reason": reason, "error": str(handoff_exc)},
            )
            return result, handoff_usage

    async def submit_task(self, role: WorkerRole, objective: str) -> AgentResult:
        request = SubmitTaskRequest.from_mapping({"role": role, "objective": objective})
        self._raise_if_already_aborted(request.role)
        run_dir = run_root_for(self.session)
        worker_id = new_worker_id(request.role)
        worker_session = create_worker_session(
            self.session,
            worker_id=worker_id,
            objective=request.objective,
        )
        self.worker_sessions[worker_id] = worker_session
        log_run(
            run_dir,
            "task_submitted",
            {
                "runtime": "model_driven",
                "role": request.role,
                "objective": request.objective,
                "worker_id": worker_id,
                "workspace": f"workers/{worker_id}",
            },
        )
        task_usage = usage_to_dict(None)
        try:
            if self._worker_runner is not None:
                result = await self._worker_runner(request.role, request.objective)
            else:
                try:
                    worker_run = await self._run_worker_execution(
                        role=request.role,
                        worker_session=worker_session,
                        task=request.objective,
                        max_turns=self._max_turns_for(request.role),
                    )
                    task_usage = worker_run.usage
                    if is_task_completion_output(worker_run.final_output):
                        result = final_output_to_agent_result(request.role, worker_run.final_output)
                    else:
                        result, handoff_usage = await self._run_worker_handoff(
                            request=request,
                            worker_session=worker_session,
                            run_dir=run_dir,
                            reason="正常 run 未调用 finish_task",
                            completion_error="missing_finish_task_after_handoff",
                            fallback_error="missing_finish_task_handoff_failed",
                        )
                        task_usage = add_usage_dicts(task_usage, handoff_usage)
                except MaxTurnsExceeded as exc:
                    task_usage = getattr(exc, "superrl_usage", None) or usage_to_dict(None)
                    result, handoff_usage = await self._run_worker_handoff(
                        request=request,
                        worker_session=worker_session,
                        run_dir=run_dir,
                        reason=f"达到 max_turns：{exc}",
                        completion_error="max_turns_exceeded_after_handoff",
                        fallback_error="max_turns_exceeded_handoff_failed",
                    )
                    task_usage = add_usage_dicts(task_usage, handoff_usage)
        except AssessmentAbort:
            raise
        except Exception as exc:
            task_usage = getattr(exc, "superrl_usage", None) or usage_to_dict(None)
            result = AgentResult(
                role=request.role,
                success=False,
                summary=f"Worker {request.role} 在 finish_task 之前失败。",
                error=str(exc),
            )
        result = result.model_copy(
            update={"worker_id": worker_id, "workspace": f"workers/{worker_id}"}
        )
        try:
            publish_worker_result(
                run_root=run_dir,
                worker_session=worker_session,
                role=result.role,
                success=result.success,
                summary=result.summary,
                artifacts=result.artifacts,
                error=result.error,
            )
            if request.role == "report_writer":
                promote_worker_report(run_root=run_dir, worker_session=worker_session)
        except Exception as publish_exc:  # Publication must not erase a valid worker result.
            log_run(
                run_dir,
                "worker_result_publish_failed",
                {"worker_id": worker_id, "role": request.role, "error": str(publish_exc)},
            )
        self.usage = add_usage_dicts(self.usage, task_usage)
        self.results.append(result)
        log_run(
            run_dir,
            "task_result_returned",
            {
                "runtime": "model_driven",
                "role": result.role,
                "success": result.success,
                "summary": result.summary,
                "artifacts": result.artifacts,
                "error": result.error,
                "worker_id": result.worker_id,
                "workspace": result.workspace,
                "usage": task_usage,
            },
        )
        self._note_outcome(result)
        return result


def _make_default_orchestrator_runner() -> OrchestratorAgentRunner:
    async def _runner(
        agent: Any,
        prompt: str,
        *,
        context: dict[str, Any],
        max_turns: int,
    ) -> Any:
        hooks = build_run_hooks()
        try:
            return await Runner.run(
                agent,
                prompt,
                context=context,
                max_turns=max_turns,
                run_config=build_orchestrator_run_config(),
                hooks=hooks,
            )
        except Exception as exc:
            exc.superrl_usage = usage_to_dict(hooks.usage)
            raise

    return _runner


def _default_orchestrator_builder(
    *,
    session: RunSession,
    sandbox: SandboxManager,
    submit_task: SubmitTaskHandler,
    model: str | None,
) -> Any:
    return build_orchestrator_agent(
        session=session,
        sandbox=sandbox,
        submit_task=submit_task,
        model=model,
    )


async def _run_orchestrator_handoff(
    *,
    session: RunSession,
    sandbox: SandboxManager,
    submit_task: SubmitTaskHandler,
    model: str | None,
    max_turns: int,
    objective: str,
    reason: str,
) -> tuple[Any, dict[str, int]] | None:
    """Run a fresh, read-only orchestrator to summarize persisted workspace state."""

    run_dir = run_root_for(session)
    orchestrator_workspace = orchestrator_session(session)
    log_run(
        run_dir,
        "orchestrator_handoff_started",
        {"max_turns": max_turns, "objective": objective, "reason": reason},
    )
    try:
        handoff_agent = build_orchestrator_agent(
            session=orchestrator_workspace,
            sandbox=sandbox,
            submit_task=submit_task,
            model=model,
            handoff=True,
        )
        hooks = build_run_hooks()
        handoff_prompt = (
            f"原始评估目标：{objective}\n"
            f"原 orchestrator 未完整结束，原因：{reason}。现在只做最终 handoff：先读取 plan.md，"
            "再读取 workspace 索引、"
            "run.log、worker plans、已发布材料、assets/findings 和已有 report/artifacts，汇总当前已完成、未完成、"
            "worker 结果、证据路径、阻塞原因和下一步建议；不要提交新的 worker。"
            "最后调用 finish_assessment(success=false, summary=...)。"
        )
        result = await Runner.run(
            handoff_agent,
            handoff_prompt,
            context=orchestrator_workspace.to_dict(),
            max_turns=max(1, max_turns),
            run_config=build_orchestrator_run_config(),
            hooks=hooks,
        )
        output = getattr(result, "final_output", result)
        context_wrapper = getattr(result, "context_wrapper", None)
        usage = usage_to_dict(getattr(context_wrapper, "usage", None))
        log_run(
            run_dir,
            "orchestrator_handoff_finished",
            {"success": bool(coerce_mapping(output).get("assessment_completed")), "usage": usage},
        )
        return output, usage
    except Exception as exc:
        log_run(run_dir, "orchestrator_handoff_failed", {"error": str(exc)})
        return None


async def _orchestrator_handoff_or_fallback(
    *,
    session: RunSession,
    sandbox: SandboxManager,
    submit_task: SubmitTaskHandler,
    model: str | None,
    max_turns: int,
    objective: str,
    reason: str,
    worker_count: int,
) -> tuple[Any | None, AssessmentResult, dict[str, int]]:
    """Return a partial finish_assessment payload, or a state-derived fallback."""

    orchestrator_workspace = orchestrator_session(session)
    handoff_result = await _run_orchestrator_handoff(
        session=session,
        sandbox=sandbox,
        submit_task=submit_task,
        model=model,
        max_turns=max_turns,
        objective=objective,
        reason=reason,
    )
    if handoff_result is not None:
        handoff_output, handoff_usage = handoff_result
        if is_assessment_completion_output(handoff_output):
            return (
                handoff_output,
                assessment_from_final_output(session, handoff_output),
                handoff_usage,
            )
    else:
        handoff_usage = usage_to_dict(None)
    return (
        None,
        AssessmentResult(
            run_id=session.run_id,
            success=False,
            summary=summarize_workspace_progress(
                orchestrator_workspace.workspace_dir,
                subject="Orchestrator",
                reason=f"{reason}，且 handoff run 未调用 finish_assessment",
                extra=[f"worker结果数：{worker_count}"],
            ),
        ),
        handoff_usage,
    )


async def run_model_driven_assessment(
    *,
    session: RunSession,
    sandbox: SandboxManager,
    objective: str | None = None,
    config: ModelDrivenAssessmentConfig | None = None,
    worker_runner: WorkerAgentRunner | None = None,
    orchestrator_runner: OrchestratorAgentRunner | None = None,
    orchestrator_builder: OrchestratorAgentBuilder = _default_orchestrator_builder,
) -> ModelDrivenAssessmentResult:
    actual_config = config or ModelDrivenAssessmentConfig()
    actual_runner = orchestrator_runner or _make_default_orchestrator_runner()
    run_dir = run_root_for(session)
    orchestrator_workspace = orchestrator_session(session)
    submitter = ModelDrivenWorkerSubmitter(
        session=session,
        sandbox=sandbox,
        config=actual_config,
        worker_runner=worker_runner,
    )
    log_run(
        run_dir,
        "model_driven_assessment_started",
        {
            "config": actual_config.to_dict(),
            "objective": objective or session.objective,
        },
    )
    orchestrator = orchestrator_builder(
        session=orchestrator_workspace,
        sandbox=sandbox,
        submit_task=submitter.submit_task,
        model=actual_config.orchestrator_model,
    )
    orchestrator_usage = usage_to_dict(None)
    final_output: Any = None
    try:
        result = await actual_runner(
            orchestrator,
            objective or session.objective,
            context=orchestrator_workspace.to_dict(),
            max_turns=actual_config.orchestrator_max_turns,
        )
        final_output = getattr(result, "final_output", result)
        if hasattr(result, "context_wrapper"):
            orchestrator_usage = usage_to_dict(result.context_wrapper.usage)
        if submitter.abort is not None:
            assessment = AssessmentResult(
                run_id=session.run_id,
                success=False,
                summary=summarize_workspace_progress(
                    orchestrator_workspace.workspace_dir,
                    subject="Assessment",
                    reason="worker 连续达到 max_turns 后触发熔断",
                    extra=[str(submitter.abort), f"worker结果数：{len(submitter.results)}"],
                ),
            )
        elif is_assessment_completion_output(final_output):
            assessment = assessment_from_final_output(session, final_output)
        else:
            final_output, assessment, handoff_usage = await _orchestrator_handoff_or_fallback(
                session=session,
                sandbox=sandbox,
                submit_task=submitter.submit_task,
                model=actual_config.orchestrator_model,
                max_turns=actual_config.orchestrator_handoff_max_turns,
                objective=objective or session.objective,
                reason="正常 run 未调用 finish_assessment",
                worker_count=len(submitter.results),
            )
            orchestrator_usage = add_usage_dicts(orchestrator_usage, handoff_usage)
    except Exception as exc:
        orchestrator_usage = getattr(exc, "superrl_usage", None) or usage_to_dict(None)
        abort = _find_assessment_abort(exc) or submitter.abort
        if abort is not None:
            assessment = AssessmentResult(
                run_id=session.run_id,
                success=False,
                summary=summarize_workspace_progress(
                    orchestrator_workspace.workspace_dir,
                    subject="Assessment",
                    reason="worker 连续达到 max_turns 后触发熔断",
                    extra=[str(abort), f"worker结果数：{len(submitter.results)}"],
                ),
            )
        elif isinstance(exc, ModelBehaviorError):
            assessment = AssessmentResult(
                run_id=session.run_id,
                success=False,
                summary=(
                    f"Orchestrator 模型行为错误：{exc}。"
                    "常见原因是幻觉工具名（orchestrator 仅有 "
                    "read_workspace、read_shared_workspace、list_worker_workspaces、"
                    "read_worker_workspace、update_plan、submit_task、finish_assessment）。"
                ),
            )
            log_run(
                run_dir,
                "orchestrator_model_behavior_error",
                {"error": str(exc)},
            )
        elif isinstance(exc, MaxTurnsExceeded):
            final_output, assessment, handoff_usage = await _orchestrator_handoff_or_fallback(
                session=session,
                sandbox=sandbox,
                submit_task=submitter.submit_task,
                model=actual_config.orchestrator_model,
                max_turns=actual_config.orchestrator_handoff_max_turns,
                objective=objective or session.objective,
                reason=f"达到 max_turns：{exc}",
                worker_count=len(submitter.results),
            )
            orchestrator_usage = add_usage_dicts(orchestrator_usage, handoff_usage)
        elif isinstance(exc, UserError) and "Aborted:" in str(exc):
            # Fallback if cause chain was stripped but message remains.
            assessment = AssessmentResult(
                run_id=session.run_id,
                success=False,
                summary=str(exc),
            )
        else:
            raise
    total_usage = add_usage_dicts(submitter.usage, orchestrator_usage)
    log_run(
        run_dir,
        "model_driven_assessment_finished",
        {
            "success": assessment.success,
            "summary": assessment.summary,
            "worker_count": len(submitter.results),
            "aborted": submitter.abort is not None,
            "usage": total_usage,
            "usage_workers": submitter.usage,
            "usage_orchestrator": orchestrator_usage,
        },
    )
    return ModelDrivenAssessmentResult(
        assessment=assessment,
        orchestrator_final_output=final_output,
        worker_results=list(submitter.results),
        usage=total_usage,
    )
