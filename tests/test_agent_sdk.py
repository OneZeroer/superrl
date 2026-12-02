from __future__ import annotations

import json
from types import SimpleNamespace

from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

from superrl.agent.sdk import (
    build_chat_completions_model,
    final_output_to_agent_result,
    finish_tool_use_behavior,
)


def test_finish_tool_use_behavior_stops_on_finish_task_json_string():
    tool_result = SimpleNamespace(
        tool=SimpleNamespace(name="finish_task"),
        output=json.dumps(
            {
                "task_completed": True,
                "role": "scanner",
                "success": True,
                "summary": "done",
                "artifacts": [],
            }
        ),
    )

    result = finish_tool_use_behavior(SimpleNamespace(), [tool_result])  # type: ignore[arg-type]

    assert result.is_final_output is True
    assert isinstance(result.final_output, str)
    assert json.loads(result.final_output)["summary"] == "done"


def test_finish_tool_use_behavior_ignores_dict_output():
    """Lifecycle completion requires JSON text, not an in-memory dict."""

    tool_result = SimpleNamespace(
        tool=SimpleNamespace(name="finish_task"),
        output={
            "task_completed": True,
            "role": "scanner",
            "success": True,
            "summary": "done",
            "artifacts": [],
        },
    )

    result = finish_tool_use_behavior(SimpleNamespace(), [tool_result])  # type: ignore[arg-type]

    assert result.is_final_output is False


def test_finish_tool_use_behavior_continues_for_other_tools():
    tool_result = SimpleNamespace(tool=SimpleNamespace(name="exec_command"), output="ok")

    result = finish_tool_use_behavior(SimpleNamespace(), [tool_result])  # type: ignore[arg-type]

    assert result.is_final_output is False


def test_final_output_to_agent_result_normalizes_payload():
    result = final_output_to_agent_result(
        "scanner",
        {
            "role": "scanner",
            "success": True,
            "summary": "done",
            "artifacts": ["artifacts/a.txt"],
            "error": None,
        },
    )

    assert result.role == "scanner"
    assert result.success is True
    assert result.artifacts == ["artifacts/a.txt"]


def test_final_output_to_agent_result_accepts_json_string():
    from_json = final_output_to_agent_result(
        "scanner",
        '{"role":"scanner","success":true,"summary":"json-ok","artifacts":["a.txt"]}',
    )

    assert from_json.success is True
    assert from_json.summary == "json-ok"
    assert from_json.artifacts == ["a.txt"]


def test_final_output_to_agent_result_rejects_python_repr():
    from_repr = final_output_to_agent_result(
        "vulnerability_agent",
        str(
            {
                "role": "vulnerability_agent",
                "success": True,
                "summary": "repr-ok",
                "artifacts": ["b.txt"],
            }
        ),
    )

    assert from_repr.success is False
    assert from_repr.error == "invalid_finish_payload"
    assert "JSON 对象" in from_repr.summary


def test_final_output_to_agent_result_rejects_empty_output():
    result = final_output_to_agent_result("scanner", None)

    assert result.success is False
    assert result.error == "invalid_finish_payload"
    assert "未返回任何内容" in result.summary


def test_model_string_builds_chat_completions_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm.example.test/v1")

    model = build_chat_completions_model("custom-chat-model")

    assert isinstance(model, OpenAIChatCompletionsModel)
