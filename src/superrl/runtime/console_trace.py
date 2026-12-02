"""Agent-run lifecycle tracing: hooks emit ``TraceEvent``, sinks deliver them.

CLI uses ``ConsoleSink`` (Rich/plain). Pass a custom ``EventSink`` to
``build_run_hooks(sink=...)`` for WebSocket/SSE/etc. later.

Controlled by ``SUPERRL_CONSOLE``: ``rich`` (default), ``plain``, or ``off``.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Literal

from agents.run_context import RunContextWrapper
from agents.tool import Tool

from superrl.runtime.event_sink import (
    EventSink,
    NullEventSink,
    TraceEvent,
    build_event_sink,
)
from superrl.runtime.usage import UsageProbeHooks

ConsoleMode = Literal["rich", "plain", "off"]

_PREVIEW_CHARS = 160
_ARGS_CHARS = 200


def resolve_console_mode() -> ConsoleMode:
    raw = os.getenv("SUPERRL_CONSOLE", "rich").strip().lower()
    if raw in {"0", "false", "no", "off", "none", "json"}:
        return "off"
    if raw in {"plain", "text", "simple"}:
        return "plain"
    return "rich"


def console_trace_active() -> bool:
    return resolve_console_mode() != "off"


class ConsoleSink:
    """Render ``TraceEvent`` to stderr (Rich when available, else plain text)."""

    def __init__(self, *, mode: ConsoleMode = "rich") -> None:
        if mode == "off":
            raise ValueError("ConsoleSink does not support mode='off'; use NullEventSink")
        self._mode = mode
        self._rich: Any | None = None
        if mode == "rich":
            try:
                from rich.console import Console
                from rich.theme import Theme

                self._rich = Console(
                    stderr=True,
                    highlight=False,
                    theme=Theme(
                        {
                            "agent": "bold cyan",
                            "llm": "bold blue",
                            "tool": "bold yellow",
                            "tool_ok": "bold green",
                            "dim": "dim",
                            "ok": "green",
                        }
                    ),
                )
            except ImportError:
                self._mode = "plain"

    def emit(self, event: TraceEvent) -> None:
        if self._rich is not None:
            self._emit_rich(event)
        else:
            self._emit_plain(event)

    def _line(self, text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    def _usage_suffix(self, usage: dict[str, int] | None, *, rich: bool) -> str:
        if not usage or not usage.get("total_tokens"):
            return ""
        body = (
            f"tokens={usage.get('total_tokens')} "
            f"(in={usage.get('input_tokens')} out={usage.get('output_tokens')})"
        )
        if rich:
            return f"  [dim]{body}[/]"
        return f"  {body}"

    def _emit_plain(self, event: TraceEvent) -> None:
        agent = event.agent
        preview = f"  {event.preview}" if event.preview else ""
        if event.type == "agent_start":
            self._line(f"[agent] start  {agent}")
        elif event.type == "agent_end":
            self._line(f"[agent] end    {agent}{preview}")
        elif event.type == "llm_start":
            self._line(f"[llm]   start  {agent}")
        elif event.type == "llm_end":
            self._line(f"[llm]   end    {agent}{self._usage_suffix(event.usage, rich=False)}")
        elif event.type == "tool_start":
            self._line(f"[tool]  → {event.tool}  ({agent}){preview}")
        elif event.type == "tool_end":
            self._line(f"[tool]  ← {event.tool}  ({agent}){preview}")

    def _emit_rich(self, event: TraceEvent) -> None:
        assert self._rich is not None
        agent = event.agent
        preview = f"  [dim]{event.preview}[/]" if event.preview else ""
        if event.type == "agent_start":
            self._rich.print(f"[agent]▶ agent[/] [bold]{agent}[/] [dim]started[/]")
        elif event.type == "agent_end":
            self._rich.print(f"[ok]■[/] [agent]agent[/] [bold]{agent}[/] [dim]finished[/]{preview}")
        elif event.type == "llm_start":
            self._rich.print(f"[llm]↻ llm[/]   [bold]{agent}[/] [dim]thinking…[/]")
        elif event.type == "llm_end":
            self._rich.print(
                f"[llm]✓ llm[/]   [bold]{agent}[/]{self._usage_suffix(event.usage, rich=True)}"
            )
        elif event.type == "tool_start":
            self._rich.print(f"[tool]→ tool[/]  [bold]{event.tool}[/] [dim]({agent})[/]{preview}")
        elif event.type == "tool_end":
            self._rich.print(
                f"[tool_ok]← tool[/]  [bold]{event.tool}[/] [dim]({agent})[/]{preview}"
            )


def default_console_sink(mode: ConsoleMode | None = None) -> EventSink:
    """Build the CLI sink from ``SUPERRL_CONSOLE`` (or an explicit mode)."""

    resolved = resolve_console_mode() if mode is None else mode
    if resolved == "off":
        return NullEventSink()
    return ConsoleSink(mode=resolved)


def _agent_name(agent: Any) -> str:
    name = getattr(agent, "name", None)
    return str(name) if name else type(agent).__name__


def _tool_name(tool: Tool, context: RunContextWrapper[Any]) -> str:
    ctx_name = getattr(context, "tool_name", None)
    if isinstance(ctx_name, str) and ctx_name.strip():
        return ctx_name
    name = getattr(tool, "name", None)
    return str(name) if name else type(tool).__name__


def _preview(text: str | None, limit: int = _PREVIEW_CHARS) -> str:
    if not text:
        return ""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1] + "…"


def _args_preview(context: RunContextWrapper[Any]) -> str:
    raw = getattr(context, "tool_arguments", None)
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return _preview(raw, _ARGS_CHARS)
    if isinstance(parsed, dict):
        for key in ("cmd", "command", "path", "role", "objective", "summary", "name"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return f"{key}={_preview(value, _ARGS_CHARS)}"
        return _preview(json.dumps(parsed, ensure_ascii=False), _ARGS_CHARS)
    return _preview(raw, _ARGS_CHARS)


def _usage_snapshot(context: RunContextWrapper[Any]) -> dict[str, int] | None:
    usage = getattr(context, "usage", None)
    if usage is None:
        return None
    return {
        "requests": int(getattr(usage, "requests", 0) or 0),
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


class TracingUsageHooks(UsageProbeHooks):
    """``UsageProbeHooks`` that forwards lifecycle events to an ``EventSink``."""

    def __init__(
        self,
        *,
        sink: EventSink | None = None,
        mode: ConsoleMode | None = None,
    ) -> None:
        super().__init__()
        if sink is not None:
            self._sink = sink
        else:
            self._sink = default_console_sink(mode)

    def _emit(self, event: TraceEvent) -> None:
        self._sink.emit(event)

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        self._emit(TraceEvent(type="agent_start", agent=_agent_name(agent)))

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        if output is None:
            text = ""
        elif isinstance(output, str):
            text = output
        else:
            text = json.dumps(output, ensure_ascii=False, default=str)
        self._emit(
            TraceEvent(
                type="agent_end",
                agent=_agent_name(agent),
                preview=_preview(text),
            )
        )

    async def on_llm_start(
        self,
        context: RunContextWrapper[Any],
        agent: Any,
        system_prompt: str | None,
        input_items: list[Any],
    ) -> None:
        self._emit(TraceEvent(type="llm_start", agent=_agent_name(agent)))

    async def on_llm_end(
        self,
        context: RunContextWrapper[Any],
        agent: Any,
        response: Any,
    ) -> None:
        await super().on_llm_end(context, agent, response)
        self._emit(
            TraceEvent(
                type="llm_end",
                agent=_agent_name(agent),
                usage=_usage_snapshot(context),
            )
        )

    async def on_tool_start(
        self,
        context: RunContextWrapper[Any],
        agent: Any,
        tool: Tool,
    ) -> None:
        self._emit(
            TraceEvent(
                type="tool_start",
                agent=_agent_name(agent),
                tool=_tool_name(tool, context),
                preview=_args_preview(context),
            )
        )

    async def on_tool_end(
        self,
        context: RunContextWrapper[Any],
        agent: Any,
        tool: Tool,
        result: str,
    ) -> None:
        self._emit(
            TraceEvent(
                type="tool_end",
                agent=_agent_name(agent),
                tool=_tool_name(tool, context),
                preview=_preview(result),
            )
        )


def build_run_hooks(
    *,
    sink: EventSink | None = None,
    mode: ConsoleMode | None = None,
) -> UsageProbeHooks:
    """Build hooks for ``Runner.run`` (usage probe + event sink).

    Omit ``sink`` to use the default CLI ``ConsoleSink`` from ``SUPERRL_CONSOLE``.
    Pass a custom sink (or ``build_event_sink(...)``) for Web / tests.
    """

    return TracingUsageHooks(sink=sink, mode=mode)


__all__ = [
    "ConsoleMode",
    "ConsoleSink",
    "TracingUsageHooks",
    "build_event_sink",
    "build_run_hooks",
    "console_trace_active",
    "default_console_sink",
    "resolve_console_mode",
]
