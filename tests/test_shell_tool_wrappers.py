from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from agents.sandbox.capabilities.tools.shell_tool import ExecCommandArgs, WriteStdinArgs
from agents.tool import FunctionTool

from superrl.agent.sdk import (
    _configure_shell_tools,
    _function_tool_with_error_result,
    _oversized_heredoc_reject_message,
    _wrap_exec_command,
    _wrap_write_stdin,
)
from superrl.runtime.workspace import create_run_workspace


def _fake_tool(*, name: str, schema: dict, invoke) -> FunctionTool:
    return FunctionTool(
        name=name,
        description=f"test {name}",
        params_json_schema=schema,
        on_invoke_tool=invoke,
        strict_json_schema=False,
    )


def test_wrap_write_stdin_returns_validation_error_without_raising():
    async def invoke(_ctx: object, raw_input: str) -> str:
        WriteStdinArgs.model_validate_json(raw_input)
        return "ok"

    tool = _fake_tool(
        name="write_stdin",
        schema=WriteStdinArgs.model_json_schema(),
        invoke=invoke,
    )
    wrapped = _wrap_write_stdin(tool)

    result = asyncio.run(wrapped.on_invoke_tool(None, json.dumps({"chars": ""})))

    assert isinstance(result, str)
    assert "session_id" in result
    assert "invalid arguments" in result


def test_wrap_exec_command_defaults_shell_to_bash():
    seen: dict[str, str] = {}

    async def invoke(_ctx: object, raw_input: str) -> str:
        seen["raw"] = raw_input
        return "ok"

    tool = _fake_tool(
        name="exec_command",
        schema=ExecCommandArgs.model_json_schema(),
        invoke=invoke,
    )
    wrapped = _wrap_exec_command(tool)

    result = asyncio.run(wrapped.on_invoke_tool(None, json.dumps({"cmd": "echo hi"})))

    assert result == "ok"
    assert json.loads(seen["raw"])["shell"] == "bash"


def test_wrap_exec_command_returns_validation_error_without_raising():
    async def invoke(_ctx: object, raw_input: str) -> str:
        ExecCommandArgs.model_validate_json(raw_input)
        return "ok"

    tool = _fake_tool(
        name="exec_command",
        schema=ExecCommandArgs.model_json_schema(),
        invoke=invoke,
    )
    wrapped = _wrap_exec_command(tool)

    result = asyncio.run(wrapped.on_invoke_tool(None, json.dumps({})))

    assert isinstance(result, str)
    assert "exec_command: invalid arguments" in result
    assert "cmd" in result


def test_function_tool_with_error_result_returns_exception_text():
    async def invoke(_ctx: object, _raw_input: str) -> str:
        raise RuntimeError("boom from tool")

    tool = _fake_tool(
        name="write_stdin",
        schema=WriteStdinArgs.model_json_schema(),
        invoke=invoke,
    )
    wrapped = _function_tool_with_error_result(tool)

    result = asyncio.run(wrapped.on_invoke_tool(None, json.dumps({"session_id": 1})))

    assert result == "boom from tool"


def test_configure_shell_tools_keeps_names_and_softens_write_stdin():
    async def write_invoke(_ctx: object, raw_input: str) -> str:
        WriteStdinArgs.model_validate_json(raw_input)
        return "ok"

    async def exec_invoke(_ctx: object, raw_input: str) -> str:
        ExecCommandArgs.model_validate_json(raw_input)
        return "ok"

    toolset = SimpleNamespace(
        exec_command=_fake_tool(
            name="exec_command",
            schema=ExecCommandArgs.model_json_schema(),
            invoke=exec_invoke,
        ),
        write_stdin=_fake_tool(
            name="write_stdin",
            schema=WriteStdinArgs.model_json_schema(),
            invoke=write_invoke,
        ),
    )
    _configure_shell_tools(toolset, chat_completions=True)

    assert toolset.write_stdin.name == "write_stdin"
    assert toolset.exec_command.name == "exec_command"

    result = asyncio.run(toolset.write_stdin.on_invoke_tool(None, json.dumps({"chars": ""})))
    assert "session_id" in result


def test_heredoc_reject_message_points_vuln_at_write_script():
    message = _oversized_heredoc_reject_message(command_len=9000, max_chars=8192)
    assert "write_script" in message
    assert "run_script" in message
    assert "write_workspace" in message


def test_wrap_exec_command_soft_rejects_idle_guard(tmp_path):
    from superrl.agent.idle_guard import IDLE_GUARD_BLOCK_MARKER, observe_command_result

    ran = {"count": 0}

    async def invoke(_ctx: object, _raw_input: str) -> str:
        ran["count"] += 1
        return "should not run"

    session = create_run_workspace(
        objective="idle wrap",
        scope={"targets": ["127.0.0.1"]},
        workspace_root=tmp_path,
        run_id="idle-wrap",
    )
    observe_command_result(
        session.workspace_dir,
        "which msfconsole",
        stdout="",
        stderr="",
        exit_code=1,
    )
    tool = _fake_tool(
        name="exec_command",
        schema=ExecCommandArgs.model_json_schema(),
        invoke=invoke,
    )
    wrapped = _wrap_exec_command(tool, run_dir=session.workspace_dir)

    result = asyncio.run(
        wrapped.on_invoke_tool(
            None,
            json.dumps({"cmd": "apt-get install -y metasploit-framework"}),
        )
    )

    assert ran["count"] == 0
    assert IDLE_GUARD_BLOCK_MARKER in result
    assert "msf_missing" in result
