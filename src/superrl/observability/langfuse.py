"""Optional Langfuse instrumentation for superrl experiments."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

_agents_instrumented = False


def _ensure_openai_agents_instrumented() -> None:
    """OpenInference warns (and can leak httpx clients) if instrument() runs twice."""
    global _agents_instrumented
    if _agents_instrumented:
        return
    from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

    OpenAIAgentsInstrumentor().instrument()
    _agents_instrumented = True


def _instrument(metadata: dict[str, Any], disabled: bool) -> Any:
    if disabled:
        return nullcontext()

    from langfuse import get_client, propagate_attributes

    langfuse = get_client()
    if not langfuse.auth_check():
        raise RuntimeError(
            "Langfuse authentication failed. Set LANGFUSE_PUBLIC_KEY, "
            "LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL."
        )
    _ensure_openai_agents_instrumented()
    observation = langfuse.start_as_current_observation(
        name="superrl-evaluation-run",
        as_type="span",
        input=metadata,
    )
    attributes = propagate_attributes(
        session_id=str(metadata["run_id"]),
        tags=["superrl", "evaluation", str(metadata["experiment"])],
        metadata=metadata,
        version=str(metadata["superrl_commit"]),
    )

    class _TraceContext:
        def __enter__(self) -> Any:
            self._observation = observation.__enter__()
            attributes.__enter__()
            return self._observation

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            try:
                attributes.__exit__(exc_type, exc, tb)
                if exc is not None:
                    self._observation.update(level="ERROR", status_message=str(exc))
            finally:
                observation.__exit__(exc_type, exc, tb)
                langfuse.flush()

    return _TraceContext()
