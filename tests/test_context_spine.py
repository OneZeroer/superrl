from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from agents.run_config import CallModelData, ModelInputData

from superrl.agent.context_spine import (
    SPINE_CLOSE,
    SPINE_OPEN,
    build_worker_input_filter,
    build_working_spine_text,
    inject_working_spine,
    strip_spine_items,
)
from superrl.runtime.models import ScopePolicy
from superrl.runtime.workspace import create_run_workspace, write_workspace


def _tool_output(call_id: str, body: str) -> dict:
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": body,
    }


def test_build_working_spine_from_disk(tmp_path: Path):
    session = create_run_workspace(
        objective="probe",
        scope=ScopePolicy(targets=["192.0.2.1"]),
        workspace_root=tmp_path,
        run_id="spine-unit",
    )
    run_dir = session.workspace_dir
    write_workspace(run_dir, "artifacts/nmap.txt", "open 80\n" * 5)
    (run_dir / "plan.md").write_text("1. scan\n2. report\n", encoding="utf-8")

    text = build_working_spine_text(run_dir, max_chars=900)
    assert text.startswith(SPINE_OPEN)
    assert text.endswith(SPINE_CLOSE)
    assert "artifacts: ['nmap.txt']" in text or "nmap.txt" in text
    assert "plan: 1. scan 2. report" in text
    assert "prefer read_workspace" in text
    assert "Do not invent findings" in text


def test_spine_includes_tool_call_counts(tmp_path: Path):
    session = create_run_workspace(
        objective="probe",
        scope=ScopePolicy(targets=["192.0.2.1"]),
        workspace_root=tmp_path,
        run_id="spine-tools",
    )
    items = [
        {"type": "function_call", "call_id": "1", "name": "exec_command", "arguments": "{}"},
        {"type": "function_call", "call_id": "2", "name": "exec_command", "arguments": "{}"},
        {"type": "function_call", "call_id": "3", "name": "read_workspace", "arguments": "{}"},
    ]
    text = build_working_spine_text(session.workspace_dir, items=items, max_chars=900)
    assert "tool_calls_so_far:" in text
    assert "exec_command" in text
    assert "read_workspace" in text


def test_inject_replaces_prior_spine(tmp_path: Path):
    session = create_run_workspace(
        objective="probe",
        scope=ScopePolicy(targets=["192.0.2.1"]),
        workspace_root=tmp_path,
        run_id="spine-replace",
    )
    items: list[object] = [
        {"role": "user", "content": "start"},
        {"role": "user", "content": f"{SPINE_OPEN}\nold\n{SPINE_CLOSE}"},
        _tool_output("c0", "ok"),
    ]
    out = inject_working_spine(items, run_dir=session.workspace_dir, max_chars=900)
    spines = [
        it
        for it in out
        if isinstance(it, dict) and str(it.get("content", "")).startswith(SPINE_OPEN)
    ]
    assert len(spines) == 1
    assert "old" not in spines[0]["content"]
    assert out[0]["content"] == "start"
    assert strip_spine_items(out)[-1]["type"] == "function_call_output"


def test_spine_respects_max_chars(tmp_path: Path):
    session = create_run_workspace(
        objective="probe",
        scope=ScopePolicy(targets=["192.0.2.1"]),
        workspace_root=tmp_path,
        run_id="spine-cap",
    )
    # Many artifact names to force truncation path.
    artifacts = session.workspace_dir / "artifacts"
    for i in range(40):
        (artifacts / f"file-{i:02d}-{'x' * 20}.txt").write_text("x", encoding="utf-8")
    text = build_working_spine_text(session.workspace_dir, max_chars=280)
    assert len(text) <= 280
    assert text.startswith(SPINE_OPEN)
    assert text.rstrip().endswith(SPINE_CLOSE)


def test_composed_filter_compacts_then_spines(tmp_path: Path):
    session = create_run_workspace(
        objective="probe",
        scope=ScopePolicy(targets=["192.0.2.1"]),
        workspace_root=tmp_path,
        run_id="spine-filter",
    )
    long = "y" * 150
    items = [_tool_output(f"c{i}", f"{i}-{long}") for i in range(8)]
    filt = build_worker_input_filter(
        run_dir=session.workspace_dir,
        keep_recent=3,
        min_chars=120,
        compact_enabled=True,
        spine_enabled=True,
        spine_max_chars=900,
    )
    out = filt(
        CallModelData(
            model_data=ModelInputData(input=list(items), instructions="role"),
            agent=SimpleNamespace(name="superrl-scanner"),
            context=None,
        )
    )
    assert out.instructions == "role"
    outputs = [
        it["output"]
        for it in out.input
        if isinstance(it, dict) and it.get("type") == "function_call_output"
    ]
    assert len(outputs) == 8
    assert outputs[0].startswith("[Earlier tool result compacted")
    assert outputs[-1].endswith(long)
    assert isinstance(out.input[-1], dict)
    assert str(out.input[-1].get("content", "")).startswith(SPINE_OPEN)


def test_build_worker_run_config_spine_only(monkeypatch, tmp_path: Path):
    from superrl.agent.sdk import build_sandbox_run_config, build_worker_run_config
    from superrl.runtime.settings import Settings

    sandbox = SimpleNamespace(sdk_session=object())
    monkeypatch.setattr(
        "superrl.agent.sdk.Settings.from_env",
        lambda: Settings(
            workspace_dir=Path(tmp_path),
            compact_workers=False,
            spine_workers=True,
            spine_max_chars=900,
        ),
    )
    worker_cfg = build_worker_run_config(sandbox, run_dir=Path(tmp_path))  # type: ignore[arg-type]
    orch_cfg = build_sandbox_run_config(sandbox)  # type: ignore[arg-type]
    assert worker_cfg.call_model_input_filter is not None
    assert orch_cfg.call_model_input_filter is None
