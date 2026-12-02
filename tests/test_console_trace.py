from __future__ import annotations

import asyncio
from types import SimpleNamespace

from superrl.runtime.console_trace import (
    ConsoleSink,
    TracingUsageHooks,
    build_run_hooks,
    resolve_console_mode,
)
from superrl.runtime.event_sink import RecordingEventSink, TraceEvent, build_event_sink
from superrl.runtime.workspace import create_run_workspace, log_run


def test_resolve_console_mode(monkeypatch):
    monkeypatch.setenv("SUPERRL_CONSOLE", "off")
    assert resolve_console_mode() == "off"
    monkeypatch.setenv("SUPERRL_CONSOLE", "plain")
    assert resolve_console_mode() == "plain"
    monkeypatch.setenv("SUPERRL_CONSOLE", "rich")
    assert resolve_console_mode() == "rich"
    monkeypatch.delenv("SUPERRL_CONSOLE", raising=False)
    assert resolve_console_mode() == "rich"


def test_build_run_hooks_is_usage_probe():
    hooks = build_run_hooks(mode="off")
    assert isinstance(hooks, TracingUsageHooks)
    assert hooks.usage is None


def test_hooks_emit_structured_events_to_sink():
    sink = RecordingEventSink()
    hooks = TracingUsageHooks(sink=sink)
    agent = SimpleNamespace(name="superrl-scanner")
    tool = SimpleNamespace(name="exec_command")
    context = SimpleNamespace(
        tool_name="exec_command",
        tool_arguments='{"cmd": "nmap -Pn 127.0.0.1"}',
        usage=SimpleNamespace(requests=1, input_tokens=10, output_tokens=3, total_tokens=13),
    )

    async def run() -> None:
        await hooks.on_agent_start(context, agent)
        await hooks.on_llm_start(context, agent, None, [])
        await hooks.on_llm_end(context, agent, None)
        await hooks.on_tool_start(context, agent, tool)  # type: ignore[arg-type]
        await hooks.on_tool_end(context, agent, tool, '{"ok": true}')  # type: ignore[arg-type]
        await hooks.on_agent_end(context, agent, {"done": True})

    asyncio.run(run())
    types = [e.type for e in sink.events]
    assert types == [
        "agent_start",
        "llm_start",
        "llm_end",
        "tool_start",
        "tool_end",
        "agent_end",
    ]
    tool_start = sink.events[3]
    assert tool_start.tool == "exec_command"
    assert "nmap -Pn 127.0.0.1" in tool_start.preview
    assert sink.events[2].usage == {
        "requests": 1,
        "input_tokens": 10,
        "output_tokens": 3,
        "total_tokens": 13,
    }
    assert hooks.usage is context.usage
    assert sink.events[0].to_dict()["type"] == "agent_start"


def test_plain_console_sink_prints_lifecycle(capsys):
    sink = ConsoleSink(mode="plain")
    sink.emit(TraceEvent(type="agent_start", agent="superrl-scanner"))
    sink.emit(
        TraceEvent(
            type="tool_start",
            agent="superrl-scanner",
            tool="exec_command",
            preview="cmd=nmap -Pn 127.0.0.1",
        )
    )
    err = capsys.readouterr().err
    assert "[agent] start  superrl-scanner" in err
    assert "[tool]  → exec_command" in err
    assert "cmd=nmap -Pn 127.0.0.1" in err


def test_plain_console_via_hooks(capsys, monkeypatch):
    monkeypatch.setenv("SUPERRL_CONSOLE", "plain")
    hooks = TracingUsageHooks(mode="plain")
    agent = SimpleNamespace(name="superrl-scanner")
    tool = SimpleNamespace(name="exec_command")
    context = SimpleNamespace(
        tool_name="exec_command",
        tool_arguments='{"cmd": "nmap -Pn 127.0.0.1"}',
        usage=SimpleNamespace(requests=1, input_tokens=10, output_tokens=3, total_tokens=13),
    )

    async def run() -> None:
        await hooks.on_agent_start(context, agent)
        await hooks.on_llm_start(context, agent, None, [])
        await hooks.on_llm_end(context, agent, None)
        await hooks.on_tool_start(context, agent, tool)  # type: ignore[arg-type]
        await hooks.on_tool_end(context, agent, tool, '{"ok": true}')  # type: ignore[arg-type]
        await hooks.on_agent_end(context, agent, {"done": True})

    asyncio.run(run())
    err = capsys.readouterr().err
    assert "[agent] start  superrl-scanner" in err
    assert "tokens=13" in err
    assert "[tool]  → exec_command" in err


def test_off_mode_prints_nothing(capsys):
    hooks = TracingUsageHooks(mode="off")
    agent = SimpleNamespace(name="superrl-orchestrator")

    async def run() -> None:
        await hooks.on_agent_start(SimpleNamespace(), agent)
        await hooks.on_llm_start(SimpleNamespace(), agent, None, [])

    asyncio.run(run())
    assert capsys.readouterr().err == ""


def test_composite_sink_fans_out():
    a = RecordingEventSink()
    b = RecordingEventSink()
    sink = build_event_sink(a, b)
    hooks = TracingUsageHooks(sink=sink)
    agent = SimpleNamespace(name="superrl-orch")

    async def run() -> None:
        await hooks.on_agent_start(SimpleNamespace(), agent)

    asyncio.run(run())
    assert len(a.events) == 1 and len(b.events) == 1
    assert a.events[0].type == "agent_start"
    assert b.events[0].agent == "superrl-orch"


def test_log_run_skips_stderr_when_console_active(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("SUPERRL_EVENT_STDERR", raising=False)
    monkeypatch.setenv("SUPERRL_CONSOLE", "plain")
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="console-quiet-jsonl",
    )
    capsys.readouterr()
    log_run(session.workspace_dir, "unit_probe_console", {"ok": True})
    assert "unit_probe_console" not in capsys.readouterr().err
    assert "unit_probe_console" in (session.workspace_dir / "run.log").read_text(encoding="utf-8")


def test_log_run_stderr_explicit_override_with_console(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SUPERRL_CONSOLE", "plain")
    monkeypatch.setenv("SUPERRL_EVENT_STDERR", "1")
    session = create_run_workspace(
        objective="authorized local test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="console-with-jsonl",
    )
    capsys.readouterr()
    log_run(session.workspace_dir, "unit_probe_both", {"ok": True})
    assert "unit_probe_both" in capsys.readouterr().err
