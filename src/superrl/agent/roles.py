from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AgentRoleName = Literal["orchestrator", "scanner", "vulnerability_agent", "report_writer"]
ToolKitName = Literal[
    "workspace_read",
    "shared_read",
    "plan_update",
    "scripts",
    "shell",
    "scan_runtime",
    "append_assets",
    "append_findings",
    "write_workspace",
    "assessment_context",
    "worker_inspect",
    "finish_task",
]
_HANDOFF_DROP: frozenset[str] = frozenset(
    {
        "scripts",
        "shell",
        "scan_runtime",
        "append_assets",
        "append_findings",
        "write_workspace",
        "plan_update",
    }
)
_HANDOFF_ENSURE: frozenset[str] = frozenset({"workspace_read", "shared_read", "finish_task"})


@dataclass(frozen=True)
class AgentRoleProfile:
    name: AgentRoleName
    description: str
    tool_kits: tuple[ToolKitName, ...]
    may_execute_commands: bool
    may_write_assets: bool
    may_write_findings: bool
    may_submit_tasks: bool


AGENT_ROLE_PROFILES: dict[AgentRoleName, AgentRoleProfile] = {
    "orchestrator": AgentRoleProfile(
        name="orchestrator",
        description="Autonomously schedules fixed worker roles through synchronous submit_task calls.",
        tool_kits=(
            "workspace_read",
            "shared_read",
            "plan_update",
            "assessment_context",
            "worker_inspect",
        ),
        may_execute_commands=False,
        may_write_assets=False,
        may_write_findings=False,
        may_submit_tasks=True,
    ),
    "scanner": AgentRoleProfile(
        name="scanner",
        description="Discovers assets and writes normalized asset records.",
        tool_kits=("plan_update", "scan_runtime", "scripts"),
        may_execute_commands=True,
        may_write_assets=True,
        may_write_findings=False,
        may_submit_tasks=False,
    ),
    "vulnerability_agent": AgentRoleProfile(
        name="vulnerability_agent",
        description="Finds candidates and performs minimum necessary validation.",
        tool_kits=(
            "workspace_read",
            "shared_read",
            "plan_update",
            "scripts",
            "shell",
            "append_findings",
            "finish_task",
        ),
        may_execute_commands=True,
        may_write_assets=False,
        may_write_findings=True,
        may_submit_tasks=False,
    ),
    "report_writer": AgentRoleProfile(
        name="report_writer",
        description="Reads assets/findings and produces final reports.",
        tool_kits=(
            "workspace_read",
            "shared_read",
            "plan_update",
            "write_workspace",
            "assessment_context",
            "finish_task",
        ),
        may_execute_commands=False,
        may_write_assets=False,
        may_write_findings=False,
        may_submit_tasks=False,
    ),
}


def get_role_profile(role: AgentRoleName) -> AgentRoleProfile:
    return AGENT_ROLE_PROFILES[role]


def mounted_tool_kits(role: AgentRoleName, *, handoff: bool = False) -> frozenset[str]:
    """Base kits declared on the role, with handoff wrapping unmounted."""
    kits = set(get_role_profile(role).tool_kits)
    if not handoff:
        return frozenset(kits)
    kits -= _HANDOFF_DROP
    kits |= _HANDOFF_ENSURE
    return frozenset(kits)
