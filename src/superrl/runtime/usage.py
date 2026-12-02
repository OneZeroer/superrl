"""LLM token usage helpers (Agents SDK ``Usage``)."""

from __future__ import annotations

from typing import Any

from agents.lifecycle import RunHooks
from agents.run_context import RunContextWrapper
from agents.usage import Usage


def usage_to_dict(usage: Usage | None) -> dict[str, int]:
    if usage is None:
        return {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
    return {
        "requests": int(usage.requests or 0),
        "input_tokens": int(usage.input_tokens or 0),
        "output_tokens": int(usage.output_tokens or 0),
        "total_tokens": int(usage.total_tokens or 0),
    }


def add_usage_dicts(*parts: dict[str, int]) -> dict[str, int]:
    total = usage_to_dict(None)
    for part in parts:
        for key in total:
            total[key] += int(part.get(key, 0) or 0)
    return total


class UsageProbeHooks(RunHooks[Any]):
    """Keep a live reference to the run's accumulating ``Usage``.

    Needed when ``Runner.run`` raises ``MaxTurnsExceeded`` and does not return
    a result object — ``on_llm_end`` still sees the wrapper usage.
    """

    def __init__(self) -> None:
        self.usage: Usage | None = None

    async def on_llm_end(
        self,
        context: RunContextWrapper[Any],
        agent: Any,
        response: Any,
    ) -> None:
        self.usage = context.usage
