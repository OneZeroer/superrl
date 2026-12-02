from __future__ import annotations

from superrl.agent.roles import get_role_profile, mounted_tool_kits


def test_script_kit_is_base_and_mounted_per_worker():
    scanner = get_role_profile("scanner")
    vuln = get_role_profile("vulnerability_agent")
    reporter = get_role_profile("report_writer")
    orch = get_role_profile("orchestrator")

    assert "scripts" in scanner.tool_kits
    assert "scripts" in vuln.tool_kits
    assert "scripts" not in reporter.tool_kits
    assert "scripts" not in orch.tool_kits
    assert "scan_runtime" in scanner.tool_kits
    assert "scan_runtime" not in vuln.tool_kits
    assert "shell" in vuln.tool_kits
    assert "shell" not in scanner.tool_kits


def test_handoff_unmounts_scripts_and_scan_runtime():
    assert "scripts" not in mounted_tool_kits("scanner", handoff=True)
    assert "scan_runtime" not in mounted_tool_kits("scanner", handoff=True)
    assert "finish_task" in mounted_tool_kits("scanner", handoff=True)
    assert "workspace_read" in mounted_tool_kits("scanner", handoff=True)
    assert "scripts" not in mounted_tool_kits("vulnerability_agent", handoff=True)
    assert "shell" not in mounted_tool_kits("vulnerability_agent", handoff=True)
