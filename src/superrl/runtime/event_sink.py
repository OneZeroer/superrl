"""Pluggable lifecycle event sinks for Agent runs.

Hooks emit structured ``TraceEvent`` values; sinks decide how to deliver them
(CLI, WebSocket, tests, etc.). Assessment / agent business code stays unaware.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, Sequence

TraceEventType = Literal[
    "agent_start",
    "agent_end",
    "llm_start",
    "llm_end",
    "tool_start",
    "tool_end",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TraceEvent:
    """One agent-run lifecycle event (JSON-serializable)."""

    type: TraceEventType
    agent: str
    ts: str = field(default_factory=_utc_now_iso)
    tool: str | None = None
    preview: str = ""
    usage: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventSink(Protocol):
    """Consumer of ``TraceEvent`` streams."""

    def emit(self, event: TraceEvent) -> None:
        """Handle one event (sync; keep sinks non-blocking or queue internally)."""


class NullEventSink:
    """Drop all events."""

    def emit(self, event: TraceEvent) -> None:
        return None


class CompositeEventSink:
    """Fan-out to multiple sinks (order preserved; sink errors are isolated)."""

    def __init__(self, sinks: Sequence[EventSink]) -> None:
        self._sinks = list(sinks)

    def emit(self, event: TraceEvent) -> None:
        for sink in self._sinks:
            try:
                sink.emit(event)
            except Exception:  # noqa: BLE001 - sinks must not break the agent run
                pass


class RecordingEventSink:
    """In-memory sink for tests and local debugging."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)


def build_event_sink(*sinks: EventSink) -> EventSink:
    """Return a single sink, a composite, or a null sink."""

    active = [s for s in sinks if not isinstance(s, NullEventSink)]
    if not active:
        return NullEventSink()
    if len(active) == 1:
        return active[0]
    return CompositeEventSink(active)
