"""One programmatic assessment entry shared by CLI and benchmark execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from superrl.agent.assessment import ModelDrivenAssessmentConfig, run_model_driven_assessment
from superrl.models.backend import close_model_clients, resolve_model
from superrl.runtime.models import ScopePolicy
from superrl.runtime.settings import Settings
from superrl.runtime.workspace import create_run_workspace
from superrl.sandbox.manager import SandboxConfig, SandboxManager


async def run_assessment(
    *,
    objective: str,
    scope: ScopePolicy | dict[str, Any],
    workspace_root: Path,
    model: str | None = None,
    worker_model: str | None = None,
    run_id: str | None = None,
    sandbox: Any | None = None,
    network: Any | None = None,
    assessment_runner: Any | None = None,
) -> tuple[Any, Any]:
    settings = Settings.from_env()
    model = resolve_model(model)
    session = create_run_workspace(
        objective=objective, scope=scope, workspace_root=workspace_root, run_id=run_id
    )
    manager = sandbox or SandboxManager(
        SandboxConfig(
            image=settings.sandbox_image,
            default_timeout_seconds=settings.sandbox_default_timeout_seconds,
            enable_caido=settings.sandbox_enable_caido,
            enable_global_proxy=settings.sandbox_enable_global_proxy,
        ),
        network=network,
    )
    manager.network = network
    config = ModelDrivenAssessmentConfig(
        orchestrator_model=model,
        worker_model=worker_model or model,
        orchestrator_max_turns=settings.orchestrator_max_turns,
        worker_max_turns=settings.worker_max_turns,
        report_writer_max_turns=settings.report_writer_max_turns,
        worker_handoff_max_turns=settings.worker_handoff_max_turns,
        orchestrator_handoff_max_turns=settings.orchestrator_handoff_max_turns,
        max_turn_failures_before_abort=settings.max_turn_failures_before_abort,
    )
    runner = assessment_runner or run_model_driven_assessment
    try:
        result = await runner(session=session, sandbox=manager, objective=objective, config=config)
        return session, result
    finally:
        await close_model_clients()
