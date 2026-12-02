"""Role and execution contracts. Task strategy is supplied by the policy model."""

from __future__ import annotations

from superrl.agent.roles import AgentRoleName
from superrl.runtime.models import RunSession
from superrl.runtime.settings import Settings


def role_instructions(role: AgentRoleName, session: RunSession, *, handoff: bool = False) -> str:
    common = (
        f"You are the superrl {role}. Objective: {session.objective}. "
        "Work within scope.json and the mounted workspace. Use registered tools and their schemas. "
        "Keep plan.md current using update_plan when available. Retain evidence under artifacts/. "
        "read_shared_workspace exposes explicitly published worker results. "
        f"Completion summaries must be at most {Settings.from_env().max_finish_task_summary_chars} "
        "characters; return evidence path pointers and keep detailed outputs in files. "
    )
    if handoff:
        return common + (
            "The execution budget was exhausted. Read existing state and summarize completed and "
            "unfinished work. End with finish_assessment(success=false) for orchestrator, or "
            "finish_task(success=false) for workers. No new execution or delegation is available."
        )
    contracts = {
        "orchestrator": (
            "Delegate through synchronous submit_task to scanner, vulnerability_agent, or report_writer. "
            "Inspect worker results with list_worker_workspaces/read_worker_workspace. "
            "You have no shell. The runtime publishes worker evidence. "
            "End with finish_assessment after report/final.md and report/final.json exist."
        ),
        "scanner": (
            "Discover assets using read_scan_context, run_probe, read_evidence, and publish_asset. "
            "Use write_script/run_script for Python helpers. run_probe preserves raw evidence. "
            "This role publishes assets, not validated findings. End with finish_scan."
        ),
        "vulnerability_agent": (
            "Inspect published assets and findings. Use exec_command for CLI tools and "
            "write_script/run_script for Python helpers. append_findings records candidate or "
            "validated findings; validated status requires independent evidence. End with finish_task."
        ),
        "report_writer": (
            "Use read_assessment_context for evidence locations and report write targets. "
            "Use write_workspace to produce report/final.md and report/final.json. "
            "Formal findings must have validated status. You have no shell. "
            "End with finish_task and report path pointers."
        ),
    }
    return common + contracts[role]
