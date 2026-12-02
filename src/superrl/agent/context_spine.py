"""Worker working-spine (Agent status bar) — C0 companion.

Compensates micro_compact forgetting by injecting a short, code-built
disk+trajectory summary at the end of model input each turn.

Aligned with AI Agents in Depth §2.6 (status bar / context distillation):
code-maintained KV facts (not LLM summary), appended at the tail for attention,
paired with a one-line policy so readings become actions.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agents.run_config import CallModelData, ModelInputData

from superrl.runtime.workspace import ensure_run_workspace, latest_findings, read_jsonl

logger = logging.getLogger(__name__)

SPINE_OPEN = "<working_spine>"
SPINE_CLOSE = "</working_spine>"

DEFAULT_MAX_CHARS = 900

_SPINE_POLICY = (
    "policy: Disk (assets/findings/artifacts/report) is authority. "
    "If a tool result was compacted, prefer read_workspace(path) over blind re-probe. "
    "Do not invent findings."
)


def _is_spine_item(item: Any) -> bool:
    if not isinstance(item, dict) or item.get("role") != "user":
        return False
    content = item.get("content")
    return isinstance(content, str) and content.lstrip().startswith(SPINE_OPEN)


def strip_spine_items(items: Sequence[Any]) -> list[Any]:
    return [item for item in items if not _is_spine_item(item)]


def _count_by_key(rows: Sequence[dict[str, Any]], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        value = row.get(key)
        label = str(value) if value is not None else "?"
        counts[label] += 1
    return dict(sorted(counts.items()))


def _tool_call_counts(items: Sequence[Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in items:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        name = item.get("name")
        counts[str(name) if name else "?"] += 1
    return dict(sorted(counts.items()))


def _list_names(path: Path, *, limit: int = 12) -> list[str]:
    if not path.is_dir():
        return []
    names = sorted(child.name for child in path.iterdir())
    if len(names) <= limit:
        return names
    return [*names[: limit - 1], f"...(+{len(names) - limit + 1})"]


def build_working_spine_text(
    run_dir: Path,
    *,
    items: Sequence[Any] | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Build a KV status block from L2 + optional in-flight tool-call counts."""

    if max_chars < 64:
        raise ValueError(f"max_chars must be >= 64, got {max_chars}")

    resolved = ensure_run_workspace(run_dir)
    assets = read_jsonl(resolved / "assets.jsonl")
    findings = [record.to_dict() for record in latest_findings(resolved).values()]
    plan = (resolved / "plan.md").read_text(encoding="utf-8")
    plan_preview = " ".join(plan.split())[:120] if plan.strip() else "(empty)"

    lines = [
        SPINE_OPEN,
        f"assets: {len(assets)}" + (f" by_type={_count_by_key(assets, 'type')}" if assets else ""),
        f"findings: {len(findings)}"
        + (
            f" by_severity={_count_by_key(findings, 'severity')}"
            f" by_status={_count_by_key(findings, 'status')}"
            if findings
            else ""
        ),
        f"artifacts: {_list_names(resolved / 'artifacts') or '(none)'}",
        f"report: {_list_names(resolved / 'report') or '(none)'}",
        f"plan: {plan_preview}",
    ]
    if items is not None:
        tool_counts = _tool_call_counts(items)
        if tool_counts:
            lines.append(f"tool_calls_so_far: {tool_counts}")
    lines.append(_SPINE_POLICY)
    lines.append(SPINE_CLOSE)
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text

    facts = "\n".join(lines[1:-2])
    marker = "…[spine truncated]"

    def _assemble(facts_part: str, policy_part: str) -> str:
        if facts_part:
            body = f"{facts_part}\n{policy_part}"
        else:
            body = policy_part
        return f"{SPINE_OPEN}\n{body}\n{SPINE_CLOSE}"

    # Prefer full policy; shrink facts to fit.
    fixed = len(_assemble("", _SPINE_POLICY))
    room = max_chars - fixed - len(marker) - 1
    if room >= 8:
        candidate = _assemble(f"{facts[:room]}\n{marker}", _SPINE_POLICY)
        if len(candidate) <= max_chars:
            return candidate

    # Extreme: open/close tags + shortened policy (never drop the closing tag).
    frame = len(f"{SPINE_OPEN}\n\n{SPINE_CLOSE}")
    return f"{SPINE_OPEN}\n{_SPINE_POLICY[: max(0, max_chars - frame)]}\n{SPINE_CLOSE}"


def inject_working_spine(
    items: Sequence[Any],
    *,
    run_dir: Path,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Any]:
    """Replace any prior spine user message and append a fresh one at the end."""

    cleaned = strip_spine_items(items)
    spine = build_working_spine_text(run_dir, items=cleaned, max_chars=max_chars)
    return [*cleaned, {"role": "user", "content": spine}]


def build_worker_input_filter(
    *,
    run_dir: Path,
    keep_recent: int,
    min_chars: int,
    compact_enabled: bool = True,
    spine_enabled: bool = True,
    spine_max_chars: int = DEFAULT_MAX_CHARS,
) -> Callable[[CallModelData[Any]], ModelInputData]:
    """Compose C0 micro_compact + working-spine injection for workers."""

    from superrl.agent.context_compact import micro_compact_items, micro_compact_stats
    from superrl.runtime.workspace import log_run

    def _filter(data: CallModelData[Any]) -> ModelInputData:
        model_data = data.model_data
        current = list(model_data.input)

        if compact_enabled:
            after = micro_compact_items(
                current,
                keep_recent=keep_recent,
                min_chars=min_chars,
            )
            stats = micro_compact_stats(current, after)
            if stats.compacted > 0:
                logger.debug(
                    "micro_compact: compacted=%s tool_outputs=%s chars %s→%s",
                    stats.compacted,
                    stats.tool_outputs,
                    stats.chars_before,
                    stats.chars_after,
                )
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
            current = after

        if spine_enabled:
            before_len = len(current)
            current = inject_working_spine(
                current,
                run_dir=run_dir,
                max_chars=spine_max_chars,
            )
            if len(current) != before_len or (current and _is_spine_item(current[-1])):
                logger.debug(
                    "working_spine: injected chars=%s",
                    len(str(current[-1].get("content", "")))
                    if isinstance(current[-1], dict)
                    else 0,
                )

        return ModelInputData(input=current, instructions=model_data.instructions)

    return _filter
