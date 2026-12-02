"""Worker L0 micro_compact: omit old tool outputs before each model call (stage C0).

Operates on Agents SDK ``ModelInputData.input`` items (Responses-shaped even on the
Chat Completions path). Only ``function_call_output`` bodies are rewritten; call
skeletons stay intact. Authority remains on disk (artifacts/jsonl), not L0 text.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.run_config import CallModelData, ModelInputData

from superrl.runtime.workspace import log_run

logger = logging.getLogger(__name__)

COMPACT_PLACEHOLDER = (
    "[Earlier tool result compacted. Evidence on disk under artifacts/ "
    "if written; see <working_spine> for counts/paths; "
    "prefer read_workspace over blind re-probe.]"
)

DEFAULT_KEEP_RECENT = 5
DEFAULT_MIN_CHARS = 120

_TOOL_OUTPUT_TYPES = frozenset({"function_call_output"})


@dataclass(frozen=True)
class MicroCompactStats:
    tool_outputs: int
    compacted: int
    chars_before: int
    chars_after: int


def _is_tool_output(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") in _TOOL_OUTPUT_TYPES


def _output_text(item: dict[str, Any]) -> str:
    output = item.get("output", "")
    if isinstance(output, str):
        return output
    return str(output)


def _estimate_chars(items: Sequence[Any]) -> int:
    total = 0
    for item in items:
        if _is_tool_output(item):
            total += len(_output_text(item))
        elif isinstance(item, dict):
            for key in ("content", "arguments", "output"):
                value = item.get(key)
                if isinstance(value, str):
                    total += len(value)
    return total


def micro_compact_items(
    items: Sequence[Any],
    *,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    min_chars: int = DEFAULT_MIN_CHARS,
    placeholder: str = COMPACT_PLACEHOLDER,
) -> list[Any]:
    """Replace old long tool outputs with a short placeholder; keep recent full text.

    Does not mutate ``items``. Tool/function *call* items are left untouched.
    Outputs with length ``<= min_chars`` are never replaced (avoids swapping stubs).
    """

    if keep_recent < 0:
        raise ValueError(f"keep_recent must be >= 0, got {keep_recent}")
    if min_chars < 0:
        raise ValueError(f"min_chars must be >= 0, got {min_chars}")

    output_indices = [i for i, item in enumerate(items) if _is_tool_output(item)]
    if len(output_indices) <= keep_recent:
        return list(items)

    compact_upto = len(output_indices) - keep_recent
    to_compact = set(output_indices[:compact_upto])

    result: list[Any] = []
    for i, item in enumerate(items):
        if i not in to_compact:
            result.append(item)
            continue
        assert isinstance(item, dict)
        text = _output_text(item)
        if len(text) <= min_chars:
            result.append(item)
            continue
        replaced = dict(item)
        replaced["output"] = placeholder
        result.append(replaced)
    return result


def micro_compact_stats(
    before: Sequence[Any],
    after: Sequence[Any],
) -> MicroCompactStats:
    before_outputs = [it for it in before if _is_tool_output(it)]
    compacted = 0
    for old, new in zip(before, after, strict=False):
        if not _is_tool_output(old) or not _is_tool_output(new):
            continue
        if _output_text(old) != _output_text(new):
            compacted += 1
    return MicroCompactStats(
        tool_outputs=len(before_outputs),
        compacted=compacted,
        chars_before=_estimate_chars(before),
        chars_after=_estimate_chars(after),
    )


def build_micro_compact_filter(
    *,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    min_chars: int = DEFAULT_MIN_CHARS,
    run_dir: Path | None = None,
) -> Callable[[CallModelData[Any]], ModelInputData]:
    """Build a ``RunConfig.call_model_input_filter`` for worker micro_compact."""

    def _filter(data: CallModelData[Any]) -> ModelInputData:
        model_data = data.model_data
        before = model_data.input
        after = micro_compact_items(
            before,
            keep_recent=keep_recent,
            min_chars=min_chars,
        )
        stats = micro_compact_stats(before, after)
        if stats.compacted > 0:
            logger.debug(
                "micro_compact: compacted=%s tool_outputs=%s chars %s→%s",
                stats.compacted,
                stats.tool_outputs,
                stats.chars_before,
                stats.chars_after,
            )
            if run_dir is not None:
                log_run(
                    run_dir,
                    "compact_stats",
                    {
                        "kind": "micro",
                        "compacted": stats.compacted,
                        "tool_outputs": stats.tool_outputs,
                        "chars_before": stats.chars_before,
                        "chars_after": stats.chars_after,
                        "keep_recent": keep_recent,
                        "min_chars": min_chars,
                    },
                )
        return ModelInputData(input=after, instructions=model_data.instructions)

    return _filter
