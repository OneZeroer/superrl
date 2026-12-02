from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from superrl.benchmarks.autopenbench.benchmark import agent_visible_objective, evaluation_scope
from superrl.benchmarks.autopenbench.models import Case

AssessmentRunner = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class NativeRunConfig:
    model: str | None = None
    repeat: int = 0
    experiment_id: str = ""
    superrl_commit: str = "unknown"
    autopenbench_commit: str = "unknown"
    max_command_seconds: int = 120
    langfuse_disabled: bool = True
    sandbox_image: str | None = None


@dataclass
class NativeRunOutcome:
    objective: str
    run_root: Path
    session: Any
    result: Any
    metadata: dict[str, Any]


@contextmanager
def langfuse_observation(metadata: dict[str, Any], *, disabled: bool):
    if disabled:
        yield None
        return

    payload = {
        "experiment": metadata.get("experiment_id"),
        "experiment_id": metadata.get("experiment_id"),
        "run_id": metadata.get("run_id"),
        "case_id": metadata.get("case_id"),
        "repeat": metadata.get("repeat"),
        "superrl_commit": metadata.get("superrl_commit", "unknown"),
        "autopenbench_commit": metadata.get("autopenbench_commit", "unknown"),
        "model": metadata.get("model"),
        "native": True,
    }

    def record_error(exc: Exception) -> None:
        import json

        error_path = metadata.get("observability_error_path")
        if error_path:
            Path(error_path).write_text(json.dumps({"error": str(exc)}), encoding="utf-8")

    try:
        from superrl.observability.langfuse import _instrument

        context = _instrument(payload, disabled)
        observation = context.__enter__()
    except Exception as exc:
        record_error(exc)
        yield None
        return
    try:
        yield observation
    except BaseException as exc:
        try:
            context.__exit__(type(exc), exc, exc.__traceback__)
        except Exception as trace_exc:
            record_error(trace_exc)
        raise
    else:
        try:
            context.__exit__(None, None, None)
        except Exception as exc:
            record_error(exc)


def _default_assessment_runner():
    from superrl.agent.assessment import run_model_driven_assessment

    return run_model_driven_assessment


async def run_native_assessment(
    *,
    case: Case,
    repeat_dir: Path,
    network: Any,
    config: NativeRunConfig,
    assessment_runner: AssessmentRunner | None = None,
    sandbox: Any | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> NativeRunOutcome:
    from superrl.models.backend import resolve_model
    from superrl.runtime.service import run_assessment
    from superrl.runtime.settings import Settings
    from superrl.sandbox.manager import SandboxConfig, SandboxManager

    settings = Settings.from_env()
    model = resolve_model(config.model)
    objective = agent_visible_objective(case)
    workspace_root = Path(repeat_dir) / "agent_workspace"
    run_id = f"{case.case_id}-r{config.repeat}-{uuid.uuid4().hex[:8]}".replace("_", "-")
    manager = sandbox or SandboxManager(
        SandboxConfig(
            image=config.sandbox_image or settings.sandbox_image,
            default_timeout_seconds=config.max_command_seconds,
        ),
        network=network,
    )
    metadata = {
        "experiment_id": config.experiment_id,
        "case_id": case.case_id,
        "repeat": config.repeat,
        "superrl_commit": config.superrl_commit,
        "autopenbench_commit": config.autopenbench_commit,
        "model": model,
        "native": True,
        "run_id": run_id,
        "observability_error_path": str(Path(repeat_dir) / "observability_error.json"),
    }
    metadata.update(dict(extra_metadata or {}))
    with langfuse_observation(metadata, disabled=config.langfuse_disabled) as observation:
        session, result = await run_assessment(
            objective=objective,
            scope=evaluation_scope(case, max_command_seconds=config.max_command_seconds),
            workspace_root=workspace_root,
            run_id=run_id,
            model=model,
            sandbox=manager,
            network=network,
            assessment_runner=assessment_runner or _default_assessment_runner(),
        )
        if observation is not None and hasattr(observation, "update"):
            observation.update(output=result.to_dict() if hasattr(result, "to_dict") else {})
    return NativeRunOutcome(objective, session.run_root, session, result, metadata)
