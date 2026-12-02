from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from agents import Agent, Runner, ToolsToFinalOutputResult, function_tool
from agents.models.interface import Model
from agents.run import RunConfig
from agents.run_config import CallModelInputFilter
from agents.run_context import RunContextWrapper
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.sandbox.capabilities import Shell
from agents.sandbox.capabilities.shell import (  # type: ignore[attr-defined]
    ExecCommandTool,
    ShellToolSet,
)
from agents.sandbox.errors import InvalidManifestPathError
from agents.tool import FunctionTool, FunctionToolResult, Tool
from pydantic import Field, ValidationError

from superrl.agent.assessment_context import (
    build_assessment_context,
    read_assessment_context_path,
)
from superrl.agent.context_spine import build_worker_input_filter
from superrl.agent.prompts import role_instructions
from superrl.agent.roles import AgentRoleName, mounted_tool_kits
from superrl.models.backend import build_chat_completions_model
from superrl.runtime.console_trace import build_run_hooks
from superrl.runtime.models import AgentResult, RunSession, WorkerRole
from superrl.runtime.settings import Settings
from superrl.runtime.usage import usage_to_dict
from superrl.runtime.workspace import (
    list_worker_workspaces,
    read_shared_workspace,
    read_worker_workspace,
    run_root_for,
    update_plan,
    write_workspace,
)
from superrl.sandbox.manager import SandboxManager
from superrl.tools import (
    append_assets,
    append_findings,
    finish_assessment,
    finish_task,
    read_workspace,
    record_sdk_shell_output,
)
from superrl.tools.scanner import (
    finish_scan as scanner_finish_scan,
)
from superrl.tools.scanner import (
    publish_asset as scanner_publish_asset,
)
from superrl.tools.scanner import (
    read_evidence as scanner_read_evidence,
)
from superrl.tools.scanner import (
    read_scan_context as scanner_read_scan_context,
)
from superrl.tools.scanner import (
    read_scanner_shared_workspace,
)
from superrl.tools.scanner import (
    run_probe as scanner_run_probe,
)
from superrl.tools.schemas import AssetRecordIn, FindingRecordIn
from superrl.tools.scripts import run_script as execute_written_script
from superrl.tools.scripts import write_script as persist_written_script

logger = logging.getLogger(__name__)

SubmitTaskHandler = Callable[[WorkerRole, str], Awaitable[AgentResult]]
AgentModelInput = str | Model | None


@dataclass(frozen=True)
class AgentRunResult:
    role: AgentRoleName
    final_output: Any
    usage: dict[str, int] = field(default_factory=lambda: usage_to_dict(None))


class ArtifactExecCommandTool(ExecCommandTool):
    def __init__(
        self,
        *,
        sandbox: SandboxManager,
        run_dir: Path,
        workspace_workdir: str,
    ) -> None:
        super().__init__(session=sandbox.sdk_session, user=sandbox.config.run_user)
        self._run_dir = run_dir
        self._workspace_workdir = workspace_workdir

    async def _invoke(self, context: object, raw_input: str) -> str:
        # The SDK shell remains mounted at the whole run root for now, but its
        # normal cwd is always the active logical worker workspace.  This is
        # workflow isolation, not a security boundary against a malicious shell
        # command; independent mounts/containers can strengthen it later without
        # changing the agent-facing tools.
        try:
            parsed = json.loads(raw_input)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            parsed["workdir"] = self._workspace_workdir
            raw_input = json.dumps(parsed)
        output = await super()._invoke(context, raw_input)
        record_sdk_shell_output(self._run_dir, raw_input, output)
        return output


def is_tool_not_found_error(error: str | None) -> bool:
    """True when Agents SDK rejected a hallucinated / unregistered tool name."""

    if not error:
        return False
    lowered = error.lower()
    return "not found in agent" in lowered or "tool " in lowered and " not found" in lowered


def _agent_result_payload(result: AgentResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": result.role,
        "success": result.success,
        "summary": result.summary,
        "artifacts": result.artifacts,
        "error": result.error,
    }
    if not result.success and is_tool_not_found_error(result.error):
        payload["error_class"] = "tool_not_found"
        payload["orch_hint"] = (
            "Worker hit an unknown tool. Retry at most once for this role with a "
            "narrower objective that names only allowed tools for that role; "
            "do not expand scanner scope or start a new broad recon. "
            "If it fails again, finish_assessment(success=false) or move on."
        )
    if result.worker_id is not None:
        payload["worker_id"] = result.worker_id
    if result.workspace is not None:
        payload["workspace"] = result.workspace
    return payload


def _redirect_stub_message(role: AgentRoleName, tool_name: str) -> str:
    if role == "report_writer":
        return (
            f"Tool {tool_name!r} is not available. "
            "Write report/final.md and report/final.json with write_workspace(path, content). "
            "Do not invent write_file/apply_patch. Then call finish_task with short path pointers."
        )
    if role == "orchestrator":
        return (
            f"Tool {tool_name!r} is not available on the orchestrator. "
            "Allowed tools only: read_workspace, submit_task, finish_assessment. "
            "Delegate Kali/CLI work via submit_task to scanner, vulnerability_agent, or report_writer."
        )
    if role == "scanner":
        return (
            f"Tool {tool_name!r} is not available. "
            "Use scanner v2 tools: read_scan_context, run_probe, write_script, run_script, "
            "read_evidence, publish_asset, read_shared_workspace, update_plan, "
            "finish_scan. Do not invent write_file."
        )
    if role == "vulnerability_agent":
        return (
            f"Tool {tool_name!r} is not available. "
            "Use write_script then run_script for Python, exec_command for ssh/nmap/curl, "
            "append_findings for findings.jsonl, read_workspace/finish_task otherwise. "
            "Do not invent write_file."
        )
    return (
        f"Tool {tool_name!r} is not available. "
        "Use only tools listed for this agent; do not invent names."
    )


def _redirect_stub_tools(role: AgentRoleName) -> list[Tool]:
    """Register common hallucinated names so SDK soft-returns instead of killing the run.

    Agents SDK raises ModelBehaviorError for unknown tool names before invoke.
    These stubs exist only as redirects—they never write files or run commands.
    """

    if role == "orchestrator":
        names = ("run", "shell", "bash", "exec_command", "nmap", "write_file", "apply_patch")
    elif role == "scanner":
        names = ("run", "shell", "bash", "exec_command", "nmap", "write_file", "apply_patch")
    elif role == "report_writer":
        names = ("write_file", "apply_patch", "create_file", "save_file", "edit_file")
    else:
        names = ("write_file", "apply_patch", "create_file", "save_file")

    stubs: list[Tool] = []
    for name in names:
        message = _redirect_stub_message(role, name)

        async def _on_invoke(
            _ctx: Any,
            _raw_input: str,
            *,
            _message: str = message,
        ) -> str:
            return _message

        stubs.append(
            FunctionTool(
                name=name,
                description=(
                    f"Unavailable redirect stub for {name}. Do not prefer this tool; "
                    "if called, returns guidance to use the real SG Agent tools."
                ),
                params_json_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": True,
                },
                on_invoke_tool=_on_invoke,
                strict_json_schema=False,
            )
        )
    return stubs


def _dumps_payload(payload: dict[str, Any]) -> str:
    """Serialize lifecycle tool results as JSON text (Strix-style wire format)."""

    return json.dumps(payload, ensure_ascii=False, default=str)


def _finish_task_tool(
    role: WorkerRole,
    run_dir: Path,
    *,
    handoff_error: str | None = None,
) -> Tool:
    from superrl.runtime.settings import Settings

    max_summary_chars = Settings.from_env().max_finish_task_summary_chars

    @function_tool(name_override="finish_task")
    def finish_task_tool(
        summary: Annotated[
            str,
            Field(
                description=(
                    "Non-empty outcome summary for the orchestrator / run.log. "
                    "Hard-capped by finish_task (default 600 chars via "
                    "SUPERRL_MAX_FINISH_TASK_SUMMARY_CHARS). Put narrative details "
                    "under artifacts/ or report/; keep outcome, counts, and evidence "
                    "path pointers only. Task complexity does not raise this limit."
                )
            ),
        ],
        artifacts: Annotated[
            list[str],
            Field(
                description=(
                    "Run-relative output paths under artifacts/ or report/ "
                    "(enforced by finish_task)."
                )
            ),
        ],
        success: Annotated[
            bool,
            Field(description="Whether this worker task completed successfully."),
        ] = True,
    ) -> str:
        """Finish the current worker task and return a structured task result."""

        result = finish_task(
            run_dir=run_dir,
            role=role,
            summary=summary,
            artifacts=artifacts,
            success=success,
            error=handoff_error,
            max_summary_chars=max_summary_chars,
        )
        payload = _agent_result_payload(result)
        payload["task_completed"] = True
        return _dumps_payload(payload)

    return _function_tool_with_error_result(finish_task_tool)


def _workspace_tools(
    *,
    role: AgentRoleName,
    run_dir: Path,
    include_role_tools: bool = True,
    include_plan_update: bool = True,
    include_workspace_read: bool = True,
    include_shared_read: bool = True,
    run_root: Path | None = None,
    actor_id: str | None = None,
) -> list[Tool]:
    @function_tool(name_override="read_workspace")
    def read_workspace_tool(
        path: Annotated[
            str | None,
            Field(
                description=(
                    "Optional run-relative path. Omit or null for a compact workspace "
                    "index (counts, recent asset/finding previews, artifact/report "
                    "names, scripts as script_id/filename, short run_log_tail)—scaled "
                    "for small or large runs. "
                    "If set, must be one of scope.json, plan.md, assets.jsonl, "
                    "findings.jsonl, run.log, or a path under artifacts/ or report/. "
                    "Directories return entry names; large files may be truncated."
                )
            ),
        ] = None,
    ) -> Any:
        """Read a compact workspace index or an allowed run-relative file/directory."""

        return read_workspace(run_dir, path)

    @function_tool(name_override="read_shared_workspace")
    def read_shared_workspace_tool(
        path: Annotated[
            str | None,
            Field(
                description=(
                    "Optional path relative to explicitly published shared material. "
                    "Omit for the publisher/worker directory list. Private worker "
                    "workspaces are never available through this tool."
                )
            ),
        ] = None,
    ) -> Any:
        """Read explicitly published cross-worker material only."""

        return read_shared_workspace(run_root or run_dir, path)

    tools: list[Tool] = [
        *_redirect_stub_tools(role),
    ]
    if include_workspace_read:
        tools.insert(0, _function_tool_with_error_result(read_workspace_tool))
    if include_shared_read:
        insert_at = 1 if include_workspace_read else 0
        tools.insert(insert_at, _function_tool_with_error_result(read_shared_workspace_tool))
    if include_plan_update:

        @function_tool(name_override="update_plan", strict_mode=False)
        def update_plan_tool(
            phase: Annotated[str, Field(description="当前阶段；简短，例如 endpoint discovery。")],
            status: Annotated[
                str,
                Field(
                    description="当前状态，只能是 active、blocked、ready_to_report 或 completed。"
                ),
            ],
            completed: Annotated[list[str], Field(description="已完成的、有恢复价值的事项。")],
            current_task: Annotated[str, Field(description="当前唯一主要任务；无则传空字符串。")],
            next_actions: Annotated[
                list[str], Field(description="下一步，最多三项；无则传空数组。")
            ],
            findings_summary: Annotated[
                list[str], Field(description="已确认事实，不能把假设写成结论；无则传空数组。")
            ],
            evidence_paths: Annotated[
                list[str],
                Field(
                    description=(
                        "当前私有工作区下已存在的 artifacts/ 或 report/ 文件相对路径，"
                        "必须是文件，不是目录；只保存指针，不保存证据正文；无则传空数组。"
                        "Scanner v2 evidence 请使用 run_probe/read_scan_context 返回的 "
                        "summary_path，例如 artifacts/evidence/<ev-id>/summary.json；"
                        "不要传 artifacts/evidence/<ev-id> 目录。"
                        " Orchestrator 还可引用已发布的 shared/published/... 路径。"
                    )
                ),
            ],
            open_questions: Annotated[
                list[str], Field(description="尚待确认的问题；无则传空数组。")
            ],
            blockers: Annotated[list[str], Field(description="阻塞条件；无则传空数组。")],
        ) -> dict[str, Any]:
            """Atomically replace this agent's compact current-state plan."""

            return update_plan(
                run_dir,
                actor_id=actor_id or ("orchestrator" if role == "orchestrator" else role),
                role=role,
                phase=phase,
                status=status,
                completed=completed,
                current_task=current_task,
                next_actions=next_actions,
                findings_summary=findings_summary,
                evidence_paths=evidence_paths,
                open_questions=open_questions,
                blockers=blockers,
                shared_root=(run_root or run_dir) if role == "orchestrator" else None,
            )

        tools.append(_function_tool_with_error_result(update_plan_tool))
    if role in {"orchestrator", "report_writer"}:

        @function_tool(name_override="read_assessment_context")
        def read_assessment_context_tool(
            path: Annotated[
                str | None,
                Field(
                    description=(
                        "Omit for a compact run-level context projection keyed by run_id. "
                        "Use only if detail is needed: shared/published/... or report/..."
                    )
                ),
            ] = None,
        ) -> Any:
            """Read fixed runtime-mapped assessment context; do not guess shared paths."""

            if run_root is None:
                raise RuntimeError("read_assessment_context requires runtime-provided run_root")
            actual_root = run_root
            if path is None:
                return build_assessment_context(actual_root)
            return read_assessment_context_path(actual_root, path)

        tools.append(_function_tool_with_error_result(read_assessment_context_tool))
    if role == "orchestrator":

        @function_tool(name_override="list_worker_workspaces")
        def list_worker_workspaces_tool() -> list[dict[str, Any]]:
            """List logical workers and compact previews of their plans."""

            return list_worker_workspaces(run_root or run_dir)

        @function_tool(name_override="read_worker_workspace")
        def read_worker_workspace_tool(
            worker_id: Annotated[str, Field(description="程序分配的 worker_id。")],
            path: Annotated[
                str | None,
                Field(
                    description=(
                        "Optional private-worker relative path. Omit for that worker's compact index; "
                        "use plan.md first, then only required artifacts or records."
                    )
                ),
            ] = None,
        ) -> Any:
            """Read one worker workspace; available only to the orchestrator."""

            return read_worker_workspace(
                run_root or run_dir, worker_id=worker_id, relative_path=path
            )

        tools.extend(
            [
                _function_tool_with_error_result(list_worker_workspaces_tool),
                _function_tool_with_error_result(read_worker_workspace_tool),
            ]
        )
    if include_role_tools and role == "scanner":

        @function_tool(name_override="append_assets", strict_mode=False)
        def append_assets_tool(
            records: Annotated[
                list[AssetRecordIn],
                Field(description="One or more asset records to append to assets.jsonl."),
            ],
        ) -> dict[str, Any]:
            """Append normalized scanner asset records to assets.jsonl."""

            appended = append_assets(run_dir, [record.model_dump() for record in records])
            return {"appended": [record.to_dict() for record in appended]}

        tools.append(_function_tool_with_error_result(append_assets_tool))
    if include_role_tools and role == "vulnerability_agent":

        @function_tool(name_override="append_findings", strict_mode=False)
        def append_findings_tool(
            records: Annotated[
                list[FindingRecordIn],
                Field(description="One or more finding records to append to findings.jsonl."),
            ],
        ) -> dict[str, Any]:
            """Append candidate, manual-review, validated, or false-positive findings."""

            appended = append_findings(run_dir, [record.model_dump() for record in records])
            return {"appended": [record.to_dict() for record in appended]}

        tools.append(_function_tool_with_error_result(append_findings_tool))
    if include_role_tools and role == "report_writer":

        @function_tool(name_override="write_workspace")
        def write_workspace_tool(
            path: Annotated[
                str,
                Field(
                    description=(
                        "Run-relative file path under report/ or artifacts/ "
                        "(e.g. report/final.md, report/final.json). Do not use "
                        "write_file or other invented tools—this is the write API."
                    )
                ),
            ],
            content: Annotated[
                str,
                Field(
                    description=(
                        "Full UTF-8 file body to write. Prefer writing report/final.md "
                        "and report/final.json via this tool instead of shell heredocs."
                    )
                ),
            ],
        ) -> dict[str, Any]:
            """Write a text file under report/ or artifacts/ in the run workspace."""

            return write_workspace(run_dir, path, content)

        tools.append(_function_tool_with_error_result(write_workspace_tool))
    return tools


def _scanner_runtime_tools(
    *,
    session: RunSession,
    sandbox: SandboxManager,
) -> list[Tool]:
    run_dir = session.workspace_dir
    run_root = run_root_for(session)

    @function_tool(name_override="read_scan_context")
    def read_scan_context_tool() -> dict[str, Any]:
        """Read the compact scanner runtime view: scope, profile, plan, evidence, scripts, and shared summary."""

        return scanner_read_scan_context(session=session)

    @function_tool(name_override="run_probe")
    async def run_probe_tool(
        command: Annotated[
            str,
            Field(
                description=(
                    "Short scoped command to run in the sandbox, e.g. "
                    "nmap -Pn -sT --top-ports 100 127.0.0.1. Do not write "
                    "large reports or manage assets.jsonl from shell."
                )
            ),
        ],
        intent: Annotated[
            str,
            Field(description="What this probe is meant to learn, in one short sentence."),
        ],
        risk: Annotated[
            str,
            Field(description="Risk level: read_only, active, or intrusive."),
        ] = "read_only",
        expected_output: Annotated[
            str,
            Field(description="Optional expected output shape, e.g. open ports or all closed."),
        ] = "",
        timeout_seconds: Annotated[
            int | None,
            Field(description="Optional timeout bounded by scope.max_command_seconds."),
        ] = None,
    ) -> dict[str, Any]:
        """Run one scoped probe and return compact evidence, not raw stdout/stderr."""

        return await scanner_run_probe(
            session=session,
            sandbox=sandbox,
            command=command,
            intent=intent,
            risk=risk,  # type: ignore[arg-type]
            timeout_seconds=timeout_seconds,
            expected_output=expected_output,
        )

    @function_tool(name_override="read_evidence")
    def read_evidence_tool(
        evidence_id: Annotated[str, Field(description="Evidence handle, e.g. ev-ab12cd34.")],
        detail: Annotated[
            str,
            Field(description="summary by default; raw only when full stdout/stderr is necessary."),
        ] = "summary",
    ) -> dict[str, Any]:
        """Read compact evidence by handle, or explicitly request raw output."""

        return scanner_read_evidence(
            run_dir=run_dir,
            evidence_id=evidence_id,
            detail=detail,  # type: ignore[arg-type]
        )

    @function_tool(name_override="publish_asset", strict_mode=False)
    def publish_asset_tool(
        asset_type: Annotated[
            str,
            Field(description="Asset type: host, service, domain, url, or technology."),
        ],
        source: Annotated[str, Field(description="Short source label, e.g. scanner:nmap.")],
        data: Annotated[dict[str, Any], Field(description="Non-empty asset data object.")],
        evidence: Annotated[
            list[str],
            Field(description="One or more evidence handles supporting this asset."),
        ],
    ) -> dict[str, Any]:
        """Publish a semantic scanner asset; runtime writes assets.jsonl."""

        return scanner_publish_asset(
            run_dir=run_dir,
            asset_type=asset_type,  # type: ignore[arg-type]
            source=source,
            data=data,
            evidence=evidence,
        )

    @function_tool(name_override="finish_scan")
    def finish_scan_tool(
        result: Annotated[
            str,
            Field(description="Machine-readable outcome label, e.g. no_open_services."),
        ],
        summary: Annotated[
            str,
            Field(description="Short Chinese outcome summary for the orchestrator."),
        ],
        evidence: Annotated[
            list[str],
            Field(description="Evidence handles that support the final scanner result."),
        ],
        success: Annotated[bool, Field(description="Whether scanner completed its task.")] = True,
    ) -> str:
        """Finish scanner through the runtime lifecycle."""

        result_payload = scanner_finish_scan(
            run_dir=run_dir,
            result=result,
            summary=summary,
            evidence=evidence,
            success=success,
        )
        payload = _agent_result_payload(result_payload)
        payload["task_completed"] = True
        return _dumps_payload(payload)

    @function_tool(name_override="read_shared_workspace")
    def scanner_read_shared_workspace_tool(
        path: Annotated[
            str | None,
            Field(
                description=(
                    "Optional path relative to shared/published/. Omit for compact "
                    "published worker, asset, and finding summary."
                )
            ),
        ] = None,
    ) -> Any:
        """Read published cross-worker material with compact summary by default."""

        return read_scanner_shared_workspace(run_root=run_root, path=path)

    return [
        _function_tool_with_error_result(read_scan_context_tool),
        _function_tool_with_error_result(run_probe_tool),
        _function_tool_with_error_result(read_evidence_tool),
        _function_tool_with_error_result(publish_asset_tool),
        _function_tool_with_error_result(finish_scan_tool),
        _function_tool_with_error_result(scanner_read_shared_workspace_tool),
    ]


def _script_runtime_tools(
    *,
    session: RunSession,
    sandbox: SandboxManager,
) -> list[Tool]:
    """Base write_script / run_script kit. Workers mount it via role tool_kits."""

    run_dir = session.workspace_dir

    @function_tool(name_override="write_script")
    def write_script_tool(
        content: Annotated[
            str,
            Field(description="Full UTF-8 Python source. Runtime stores it; do not echo it back."),
        ],
        intent: Annotated[
            str,
            Field(description="What this script is meant to do, in one short sentence."),
        ],
        filename: Annotated[
            str,
            Field(
                description=(
                    "Basename only, must end with .py, e.g. try_ssh.py. "
                    "No directories, .., or absolute paths."
                )
            ),
        ],
        script_id: Annotated[
            str | None,
            Field(
                description=(
                    "Existing script id to overwrite in the same directory. "
                    "Omit to allocate a new sc-xxxxxxxx."
                )
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Persist a Python file under artifacts/scripts/<id>/; returns script_id and filename."""

        return persist_written_script(
            run_dir=run_dir,
            content=content,
            intent=intent,
            filename=filename,
            script_id=script_id,
        )

    @function_tool(name_override="run_script")
    async def run_script_tool(
        script_id: Annotated[
            str,
            Field(description="Id returned by write_script, e.g. sc-ab12cd34."),
        ],
        argv: Annotated[
            list[str] | None,
            Field(
                description="Optional argv passed after the script path; runtime quotes each item."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Run a previously written Python file with python3; returns compact evidence, not stdout."""

        return await execute_written_script(
            session=session,
            sandbox=sandbox,
            script_id=script_id,
            argv=argv,
        )

    return [
        _function_tool_with_error_result(write_script_tool),
        _function_tool_with_error_result(run_script_tool),
    ]


def coerce_mapping(value: Any) -> dict[str, Any]:
    """Normalize finish payloads into a dict.

    Wire format from ``finish_task`` / ``finish_assessment`` is a JSON object
    string (same convention as Strix). A real dict is still accepted for
    in-process callers and unit tests. Python ``str(dict)`` / repr is not.
    """

    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    text = value.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _as_mapping(value: Any) -> dict[str, Any]:
    return coerce_mapping(value)


def is_task_completion_output(output: Any) -> bool:
    """Whether a final output came from the ``finish_task`` lifecycle tool."""

    return _as_mapping(output).get("task_completed") is True


def is_assessment_completion_output(output: Any) -> bool:
    """Whether a final output came from the ``finish_assessment`` lifecycle tool."""

    return _as_mapping(output).get("assessment_completed") is True


def _lifecycle_tool_completed(tool_name: str, output: Any) -> bool:
    """True only when a finish tool returned a JSON object with its done flag."""

    if tool_name in {"finish_task", "finish_scan"}:
        completion_key = "task_completed"
    elif tool_name == "finish_assessment":
        completion_key = "assessment_completed"
    else:
        return False
    if not isinstance(output, str):
        return False
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return False
    return bool(isinstance(parsed, dict) and parsed.get(completion_key) is True)


def finish_tool_use_behavior(
    _: RunContextWrapper[Any],
    tool_results: list[FunctionToolResult],
) -> ToolsToFinalOutputResult:
    for result in tool_results:
        if not _lifecycle_tool_completed(result.tool.name, result.output):
            continue
        # Keep the JSON string as final_output so the wire format stays one shape.
        return ToolsToFinalOutputResult(is_final_output=True, final_output=result.output)
    return ToolsToFinalOutputResult(is_final_output=False)


def _format_tool_error(exc: Exception) -> str:
    return str(exc) or exc.__class__.__name__


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = err.get("msg", "invalid")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return f"{tool_name}: invalid arguments — " + "; ".join(parts)


def _function_tool_with_error_result(tool: FunctionTool) -> FunctionTool:
    """Return tool exceptions as model-visible results (Chat Completions path)."""

    invoke_tool = tool.on_invoke_tool

    async def invoke(ctx: Any, raw_input: str) -> Any:
        try:
            return await invoke_tool(ctx, raw_input)
        except Exception as exc:  # noqa: BLE001 - tool errors should be model-visible results.
            logger.debug("Tool %s failed; returning error as result", tool.name, exc_info=True)
            return _format_tool_error(exc)

    tool.on_invoke_tool = invoke
    return tool


# Narrow heredoc signal: <<[-]? with a delimiter token (EOF/END/REPORT_EOF/…).
_HEREDOC_MARKER_RE = re.compile(
    r"""<<\s*-?\s*(?:'[^'\n]+'|"[^"\n]+"|\\?\w+)""",
    re.MULTILINE,
)


def _looks_like_shell_heredoc(command: str) -> bool:
    return _HEREDOC_MARKER_RE.search(command) is not None


def _oversized_heredoc_reject_message(*, command_len: int, max_chars: int) -> str:
    return (
        f"exec_command rejected: command looks like a large shell heredoc "
        f"({command_len} chars > {max_chars}). "
        "Huge heredoc bodies enter tool-call arguments and are replayed in later turns. "
        "Do not retry with a truncated heredoc (that writes a half file). "
        "Instead persist files with the role write tool: "
        "vulnerability_agent uses write_script(content, intent, filename) then run_script; "
        "report_writer uses write_workspace(path, content) under report/ or artifacts/. "
        "Then finish_task with short path pointers. "
        "Short shell commands (nmap/curl/mkdir, small configs) remain allowed. "
        "Disable this guard with SUPERRL_HEREDOC_GUARD=0 if needed."
    )


def _heredoc_guard_should_reject(command: str) -> str | None:
    """Return a soft-error string if command is an oversized heredoc; else None."""

    settings = Settings.from_env()
    if not settings.heredoc_guard:
        return None
    max_chars = settings.heredoc_guard_max_chars
    if max_chars <= 0:
        return None
    if len(command) <= max_chars:
        return None
    if not _looks_like_shell_heredoc(command):
        return None
    return _oversized_heredoc_reject_message(command_len=len(command), max_chars=max_chars)


def _wrap_exec_command(tool: FunctionTool, *, run_dir: Path | None = None) -> FunctionTool:
    """Default shell=bash, soft-reject oversized heredocs / idle loops, soften path/arg errors."""

    invoke_tool = tool.on_invoke_tool

    async def invoke(ctx: Any, raw_input: str) -> Any:
        try:
            parsed = json.loads(raw_input)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict) and "shell" not in parsed:
            parsed["shell"] = "bash"
            raw_input = json.dumps(parsed)
        if isinstance(parsed, dict):
            cmd = parsed.get("cmd")
            if isinstance(cmd, str):
                reject = _heredoc_guard_should_reject(cmd)
                if reject is not None:
                    return reject
                if run_dir is not None:
                    from superrl.agent.idle_guard import precheck_command

                    decision = precheck_command(run_dir, cmd)
                    if decision.blocked:
                        return decision.message
        try:
            output = await invoke_tool(ctx, raw_input)
        except ValidationError as exc:
            return _format_validation_error(tool.name, exc)
        except InvalidManifestPathError as exc:
            rel = exc.context.get("rel", "?")
            return (
                "exec_command: workdir must be a path inside /workspace "
                "(or omitted to use the turn's cwd). "
                f"Got: {rel!r}."
            )
        if run_dir is not None and isinstance(parsed, dict):
            cmd = parsed.get("cmd")
            if isinstance(cmd, str):
                from superrl.agent.idle_guard import observe_command_result, split_tool_output

                stdout, stderr, exit_code = split_tool_output(output)
                observe_command_result(
                    run_dir,
                    cmd,
                    stdout=stdout,
                    stderr=stderr,
                    exit_code=exit_code,
                )
        return output

    tool.on_invoke_tool = invoke
    return tool


def _wrap_write_stdin(tool: FunctionTool) -> FunctionTool:
    """Turn WriteStdinArgs validation failures into tool results (do not kill the worker)."""

    invoke_tool = tool.on_invoke_tool

    async def invoke(ctx: Any, raw_input: str) -> Any:
        try:
            return await invoke_tool(ctx, raw_input)
        except ValidationError as exc:
            return _format_validation_error(tool.name, exc)

    tool.on_invoke_tool = invoke
    return tool


def _configure_shell_tools(
    toolset: Any,
    *,
    chat_completions: bool = True,
    run_dir: Path | None = None,
) -> None:
    for name, tool in vars(toolset).items():
        if not isinstance(tool, FunctionTool):
            continue
        wrapped = tool
        if tool.name == "exec_command":
            wrapped = _wrap_exec_command(wrapped, run_dir=run_dir)
        elif tool.name == "write_stdin":
            wrapped = _wrap_write_stdin(wrapped)
        if chat_completions:
            wrapped = _function_tool_with_error_result(wrapped)
        setattr(toolset, name, wrapped)


def _configure_shell_tool(
    sandbox: SandboxManager,
    run_dir: Path,
    *,
    workspace_workdir: str,
) -> Any:
    def configure(toolset: ShellToolSet) -> None:
        toolset.exec_command = ArtifactExecCommandTool(
            sandbox=sandbox,
            run_dir=run_dir,
            workspace_workdir=workspace_workdir,
        )
        _configure_shell_tools(toolset, chat_completions=True, run_dir=run_dir)

    return configure


def build_sandbox_run_config(
    sandbox: SandboxManager,
    *,
    call_model_input_filter: CallModelInputFilter | None = None,
) -> RunConfig:
    """Attach the already-started Kali session to Agents SDK Runner.

    Passing ``session=`` keeps ownership with SandboxManager (Runner will not
    create/delete the container). SandboxAgent requires RunConfig.sandbox.
    Optional ``call_model_input_filter`` composes with the sandbox config (C0).
    """

    settings = Settings.from_env()
    return RunConfig(
        sandbox=SandboxRunConfig(session=sandbox.sdk_session),
        call_model_input_filter=call_model_input_filter,
        tracing_disabled=settings.disable_tracing,
    )


def build_orchestrator_run_config() -> RunConfig:
    """RunConfig for the no-shell orchestrator; it needs no SandboxSession."""

    settings = Settings.from_env()
    return RunConfig(tracing_disabled=settings.disable_tracing)


def build_worker_run_config(sandbox: SandboxManager, *, run_dir: Path) -> RunConfig:
    """Worker RunConfig: sandbox + optional C0 micro_compact + working spine."""

    settings = Settings.from_env()
    input_filter = None
    if settings.compact_workers or settings.spine_workers:
        input_filter = build_worker_input_filter(
            run_dir=run_dir,
            keep_recent=settings.compact_keep_recent,
            min_chars=settings.compact_min_chars,
            compact_enabled=settings.compact_workers,
            spine_enabled=settings.spine_workers,
            spine_max_chars=settings.spine_max_chars,
        )
    return build_sandbox_run_config(sandbox, call_model_input_filter=input_filter)


def build_agent(
    *,
    role: WorkerRole,
    session: RunSession,
    sandbox: SandboxManager,
    model: AgentModelInput = None,
    extra_tools: Sequence[Tool] = (),
    handoff: bool = False,
    handoff_error: str | None = None,
) -> SandboxAgent[Any]:
    run_dir = session.workspace_dir
    root_dir = run_root_for(session)
    workspace_workdir = sandbox.config.workspace_mount
    kits = mounted_tool_kits(role, handoff=handoff)
    base_tools = [
        *_workspace_tools(
            role=role,
            run_dir=run_dir,
            include_role_tools="append_assets" in kits
            or "append_findings" in kits
            or "write_workspace" in kits,
            include_plan_update="plan_update" in kits,
            include_workspace_read="workspace_read" in kits,
            include_shared_read="shared_read" in kits,
            run_root=root_dir,
            actor_id=session.worker_id,
        ),
    ]
    if "scan_runtime" in kits:
        base_tools.extend(_scanner_runtime_tools(session=session, sandbox=sandbox))
    if "finish_task" in kits:
        base_tools.append(
            _finish_task_tool(
                role,
                run_dir,
                handoff_error=handoff_error if handoff else None,
            )
        )
    if "scripts" in kits:
        base_tools.extend(_script_runtime_tools(session=session, sandbox=sandbox))
    capabilities = []
    if "shell" in kits:
        capabilities = [
            # Filesystem capability bundles apply_patch (CustomTool / hosted), which
            # Chat Completions rejects. Workspace IO uses read_workspace + Shell.
            Shell(
                session=sandbox.sdk_session,
                configure_tools=_configure_shell_tool(
                    sandbox,
                    run_dir,
                    workspace_workdir=workspace_workdir,
                ),
            ),
        ]
    return SandboxAgent[Any](
        name=f"superrl-{role}-{session.worker_id}" if session.worker_id else f"superrl-{role}",
        instructions=role_instructions(role, session, handoff=handoff),
        model=build_chat_completions_model(model),
        tools=[*base_tools, *extra_tools],
        capabilities=capabilities,
        tool_use_behavior=finish_tool_use_behavior,
    )


def _orchestrator_control_tools(
    *,
    run_dir: Path,
    submit_task: SubmitTaskHandler,
    allow_submit_task: bool = True,
    run_id: str | None = None,
) -> list[Tool]:
    # failure_error_function=None: AssessmentAbort (and other hard failures) must
    # fail the orchestrator run instead of being returned as a soft tool string.
    @function_tool(name_override="submit_task", failure_error_function=None)
    async def submit_task_tool(
        role: Annotated[
            WorkerRole,
            Field(
                description=(
                    "Worker role to run. Must be one of: scanner, vulnerability_agent, "
                    "report_writer."
                )
            ),
        ],
        objective: Annotated[
            str,
            Field(
                description=(
                    "Non-empty objective for that worker. For vulnerability_agent, keep it "
                    "narrow (one service cluster or theme); do not pack many unrelated "
                    "services into a single objective. On tool_not_found retries, keep the "
                    "same role, narrower wording, and name only allowed tools—never widen "
                    "scanner scope. For report_writer, ask only for report/final.md and "
                    "report/final.json from already-published worker output; do not ask it "
                    "to copy, mkdir, or republish evidence into shared/published."
                )
            ),
        ],
    ) -> dict[str, Any]:
        """Synchronously run one fixed worker role and return its AgentResult."""

        result = await submit_task(role, objective)
        return _agent_result_payload(result)

    @function_tool(name_override="finish_assessment")
    def finish_assessment_tool(
        summary: Annotated[
            str,
            Field(
                description=(
                    "Assessment summary. With success=true, requires report/final.md and "
                    "report/final.json; success=false records a partial handoff."
                )
            ),
        ],
        success: Annotated[
            bool,
            Field(
                description="True only when final reports are complete; false records a partial handoff."
            ),
        ] = True,
    ) -> str:
        """Finish the assessment after final reports have been written."""

        result = finish_assessment(
            run_dir=run_dir,
            summary=summary,
            success=success,
            run_id=run_id,
        )
        return _dumps_payload(
            {
                "run_id": result.run_id,
                "success": result.success,
                "summary": result.summary,
                "report_markdown": result.report_markdown,
                "report_json": result.report_json,
                "assessment_completed": True,
            }
        )

    tools: list[Tool] = [finish_assessment_tool]
    if allow_submit_task:
        tools.insert(0, submit_task_tool)
    return tools


def build_orchestrator_agent(
    *,
    session: RunSession,
    sandbox: SandboxManager,
    submit_task: SubmitTaskHandler,
    model: AgentModelInput = None,
    handoff: bool = False,
) -> Agent[Any]:
    _ = sandbox  # API compatibility; orchestrator no longer owns a Kali sandbox.
    run_dir = session.workspace_dir
    root_dir = run_root_for(session)

    return Agent[Any](
        name="superrl-orchestrator",
        instructions=role_instructions("orchestrator", session, handoff=handoff),
        model=build_chat_completions_model(model),
        tools=[
            *_workspace_tools(
                role="orchestrator",
                run_dir=run_dir,
                include_role_tools=False,
                include_plan_update=not handoff,
                run_root=root_dir,
                actor_id="orchestrator",
            ),
            *_orchestrator_control_tools(
                run_dir=run_dir,
                submit_task=submit_task,
                allow_submit_task=not handoff,
                run_id=session.run_id,
            ),
        ],
        tool_use_behavior=finish_tool_use_behavior,
    )


async def run_agent(
    *,
    role: WorkerRole,
    session: RunSession,
    sandbox: SandboxManager,
    task: str,
    model: AgentModelInput = None,
    max_turns: int = 24,
    handoff: bool = False,
    handoff_error: str | None = None,
) -> AgentRunResult:
    agent = build_agent(
        role=role,
        session=session,
        sandbox=sandbox,
        model=model,
        handoff=handoff,
        handoff_error=handoff_error,
    )
    hooks = build_run_hooks()
    try:
        result = await Runner.run(
            agent,
            task,
            context=session.to_dict(),
            max_turns=max_turns,
            run_config=build_worker_run_config(sandbox, run_dir=session.workspace_dir),
            hooks=hooks,
        )
    except Exception as exc:
        # MaxTurnsExceeded (and similar) do not return RunResult; recover usage via hooks.
        exc.superrl_usage = usage_to_dict(hooks.usage)
        raise
    return AgentRunResult(
        role=role,
        final_output=result.final_output,
        usage=usage_to_dict(result.context_wrapper.usage),
    )


def final_output_to_agent_result(role: WorkerRole, output: Any) -> AgentResult:
    payload = _as_mapping(output)
    if not payload:
        detail = "未返回任何内容" if output is None or output == "" else "不是 JSON 对象"
        return AgentResult(
            role=role,
            success=False,
            summary=f"Worker 的 finish 载荷{detail}。",
            artifacts=[],
            error="invalid_finish_payload",
        )
    return AgentResult(
        role=str(payload.get("role") or role),
        success=bool(payload.get("success")),
        summary=str(payload.get("summary") or ""),
        artifacts=[str(item) for item in payload.get("artifacts") or []],
        error=str(payload["error"]) if payload.get("error") is not None else None,
    )
