from __future__ import annotations

import json
from typing import Any

from agents.tool import FunctionTool

from superrl.agent.sdk import (
    _agent_result_payload,
    _finish_task_tool,
    _orchestrator_control_tools,
    _workspace_tools,
    is_tool_not_found_error,
)
from superrl.runtime.models import ASSET_TYPES, FINDING_STATUSES, SEVERITIES, WORKER_ROLES


def _tools_by_name(tools: list[Any]) -> dict[str, FunctionTool]:
    return {tool.name: tool for tool in tools if isinstance(tool, FunctionTool)}


def _schema_text(schema: dict[str, Any]) -> str:
    return json.dumps(schema, ensure_ascii=False)


def test_append_assets_schema_exposes_asset_fields(tmp_path):
    tools = _workspace_tools(
        role="scanner",
        run_dir=tmp_path,
    )
    schema = _tools_by_name(tools)["append_assets"].params_json_schema
    text = _schema_text(schema)

    assert "records" in schema["properties"]
    for asset_type in sorted(ASSET_TYPES):
        assert asset_type in text
    for key in ("type", "source", "artifact", "data"):
        assert key in text
    assert "artifacts/" in text


def test_append_findings_schema_exposes_finding_fields(tmp_path):
    tools = _workspace_tools(
        role="vulnerability_agent",
        run_dir=tmp_path,
    )
    schema = _tools_by_name(tools)["append_findings"].params_json_schema
    text = _schema_text(schema)

    for key in (
        "id",
        "title",
        "target",
        "severity",
        "confidence",
        "status",
        "source",
        "evidence",
    ):
        assert key in text
    for severity in sorted(SEVERITIES):
        assert severity in text
    for status in sorted(FINDING_STATUSES):
        assert status in text
    assert "validated" in text


def test_finish_task_schema_describes_artifacts_constraint(tmp_path):
    tool = _finish_task_tool("scanner", tmp_path)
    assert isinstance(tool, FunctionTool)
    text = _schema_text(tool.params_json_schema)

    assert "summary" in text
    assert "artifacts" in text
    assert "success" in text
    assert "artifacts/" in text
    assert "report/" in text
    assert "600" in text


def test_read_workspace_schemas(tmp_path):
    tools = _workspace_tools(
        role="report_writer",
        run_dir=tmp_path,
    )
    by_name = _tools_by_name(tools)

    read_text = _schema_text(by_name["read_workspace"].params_json_schema)
    assert "scope.json" in read_text
    assert "artifacts/" in read_text
    assert "report/" in read_text
    assert "compact" in read_text.lower() or "index" in read_text.lower()

    assert "load_skill" not in by_name

    assert "write_workspace" in by_name
    write_text = _schema_text(by_name["write_workspace"].params_json_schema)
    assert "report/" in write_text
    assert "content" in write_text
    assert "write_file" in write_text
    assert "write_file" in by_name  # redirect stub for soft recovery
    assert "exec_command" not in by_name
    assert "read_assessment_context" in by_name
    context_text = _schema_text(by_name["read_assessment_context"].params_json_schema)
    assert "shared/published" in context_text
    assert "report/" in context_text


def test_scanner_workspace_tools_do_not_include_write_workspace(tmp_path):
    tools = _workspace_tools(
        role="scanner",
        run_dir=tmp_path,
    )
    by_name = _tools_by_name(tools)
    assert "write_workspace" not in by_name
    assert "write_file" in by_name  # redirect stub only
    plan_text = _schema_text(by_name["update_plan"].params_json_schema)
    for key in (
        "phase",
        "status",
        "completed",
        "current_task",
        "next_actions",
        "findings_summary",
        "evidence_paths",
        "open_questions",
        "blockers",
    ):
        assert key in plan_text
    assert "summary_path" in plan_text
    assert "summary.json" in plan_text
    assert "不是目录" in plan_text


async def _noop_submit(role: str, objective: str) -> Any:
    raise AssertionError("submit_task should not run in schema tests")


def test_orchestrator_control_tool_schemas(tmp_path):
    tools = _orchestrator_control_tools(run_dir=tmp_path, submit_task=_noop_submit)
    by_name = _tools_by_name(tools)

    submit_text = _schema_text(by_name["submit_task"].params_json_schema)
    for role in sorted(WORKER_ROLES):
        assert role in submit_text
    assert "objective" in submit_text
    assert "narrow" in submit_text
    assert "vulnerability_agent" in submit_text
    assert "tool_not_found" in submit_text
    assert "shared/published" in submit_text
    assert "report_writer" in submit_text

    workspace_tools = _workspace_tools(
        role="orchestrator",
        run_dir=tmp_path,
    )
    workspace_by_name = _tools_by_name(workspace_tools)
    assert "update_plan" in workspace_by_name
    assert "list_worker_workspaces" in workspace_by_name
    assert "read_worker_workspace" in workspace_by_name
    assert "read_shared_workspace" in workspace_by_name
    assert "read_assessment_context" in workspace_by_name

    finish_text = _schema_text(by_name["finish_assessment"].params_json_schema)
    assert "summary" in finish_text
    assert "report/final.md" in finish_text
    assert "report/final.json" in finish_text


def test_write_file_stub_soft_redirects_for_report(tmp_path):
    import asyncio

    tools = _workspace_tools(
        role="report_writer",
        run_dir=tmp_path,
    )
    stub = _tools_by_name(tools)["write_file"]
    result = asyncio.run(stub.on_invoke_tool(None, '{"path":"report/final.md","content":"x"}'))
    assert "write_workspace" in result
    assert "not available" in result.lower() or "Unavailable" in stub.description


def test_orchestrator_includes_run_redirect_stub(tmp_path):
    tools = _workspace_tools(
        role="orchestrator",
        run_dir=tmp_path,
    )
    assert "run" in _tools_by_name(tools)


def test_agent_result_payload_tags_tool_not_found():
    from superrl.runtime.models import AgentResult

    assert is_tool_not_found_error("Tool write_file not found in agent superrl-report_writer")
    payload = _agent_result_payload(
        AgentResult(
            role="report_writer",
            success=False,
            summary="Worker report_writer failed before finish_task.",
            error="Tool write_file not found in agent superrl-report_writer",
        )
    )
    assert payload["error_class"] == "tool_not_found"
    assert "narrower" in payload["orch_hint"]
    assert "scanner" in payload["orch_hint"]
