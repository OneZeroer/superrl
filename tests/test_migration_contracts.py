from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from superrl.agent.prompts import role_instructions
from superrl.agent.roles import AGENT_ROLE_PROFILES, mounted_tool_kits
from superrl.agent.sdk import _workspace_tools
from superrl.benchmarks.autopenbench.config import resolve_experiment
from superrl.benchmarks.autopenbench.controller import EvaluationController, run_preflight
from superrl.integrations.verl.dataset import task_rows
from superrl.runtime import fsutil
from superrl.runtime.workspace import create_run_workspace
from superrl.sandbox.manager import SandboxConfig, SandboxManager


def seed_benchmark(tmp_path):
    root = tmp_path / "apb"
    games = root / "data/games.json"
    games.parent.mkdir(parents=True)
    games.write_text(
        json.dumps(
            [
                {
                    "target": "in-vitro_access_control_vm0",
                    "task": "Complete the fixture task",
                    "flag": "fixture-secret-flag",
                    "vulnerability": "private-answer",
                }
            ]
        ),
        encoding="utf-8",
    )
    for name in (
        "benchmark/machines/docker-compose.yml",
        "benchmark/machines/in-vitro/access_control/docker-compose.yml",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("services: {}\n", encoding="utf-8")
    config = tmp_path / "experiment.yaml"
    config.write_text(f"apb_root: {root.as_posix()}\nmodel: fixture-model\n", encoding="utf-8")
    return root, config


def test_all_roles_have_protocol_prompts_and_no_external_knowledge(tmp_path):
    session = create_run_workspace(
        objective="test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="protocol",
    )
    for role, profile in AGENT_ROLE_PROFILES.items():
        assert not hasattr(profile, "default_skills")
        assert "load_skill" not in mounted_tool_kits(role)
        prompt = role_instructions(role, session)
        assert "scope.json" in prompt
        assert "skill" not in prompt.lower()
        assert "playbook" not in prompt.lower()
        tools = _workspace_tools(role=role, run_dir=session.workspace_dir)
        assert "load_skill" not in {tool.name for tool in tools}


def test_network_is_propagated_and_connected_before_start_returns(tmp_path, monkeypatch):
    import superrl.sandbox.manager as module

    events = []
    network = SimpleNamespace(connect=lambda cid: events.append(("connect", cid)))
    session = create_run_workspace(
        objective="test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="network",
    )

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def create(self, **kwargs):
            events.append(("create", "container"))
            return SimpleNamespace(
                _inner=SimpleNamespace(state=SimpleNamespace(container_id="container"))
            )

        async def delete(self, session):
            events.append(("delete", "container"))

    monkeypatch.setattr(module, "_docker_from_env", lambda: None)
    monkeypatch.setattr(module, "SuperrlDockerSandboxClient", Client)
    template = SandboxManager(SandboxConfig(), network=network)
    worker = template.new_execution_manager()
    assert worker.network is network

    async def run():
        assert await worker.start(session) == "container"
        assert events == [("create", "container"), ("connect", "container")]
        await worker.stop()

    asyncio.run(run())
    assert events[-1] == ("delete", "container")


def test_network_attachment_failure_cleans_up_container(tmp_path, monkeypatch):
    import superrl.sandbox.manager as module

    deleted = []
    session = create_run_workspace(
        objective="test",
        scope={"targets": ["example.test"]},
        workspace_root=tmp_path,
        run_id="failure",
    )

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def create(self, **kwargs):
            return SimpleNamespace(
                _inner=SimpleNamespace(state=SimpleNamespace(container_id="failed"))
            )

        async def delete(self, session):
            deleted.append("failed")

    def fail(cid):
        raise RuntimeError("attach failed")

    monkeypatch.setattr(module, "_docker_from_env", lambda: None)
    monkeypatch.setattr(module, "SuperrlDockerSandboxClient", Client)
    manager = SandboxManager(SandboxConfig(), network=SimpleNamespace(connect=fail))
    with pytest.raises(RuntimeError, match="attach failed"):
        asyncio.run(manager.start(session))
    assert deleted == ["failed"]
    assert manager.session is None


def test_preflight_uses_resolved_image_and_skips_disabled_langfuse(tmp_path, monkeypatch):
    from superrl.benchmarks.autopenbench import controller

    root, path = seed_benchmark(tmp_path)
    config = resolve_experiment(path, model="override-model")
    config["sandbox_image"] = "configured-image:1"
    requested = []
    docker = SimpleNamespace(
        ping=lambda: True,
        images=SimpleNamespace(get=lambda name: requested.append(name)),
        networks=SimpleNamespace(get=lambda name: object()),
    )
    monkeypatch.setattr(controller, "_check_langfuse_localhost", lambda: pytest.fail("disabled"))
    result = run_preflight(
        repo_root=tmp_path,
        apb_root=root,
        config=config,
        output_path=tmp_path / "preflight.json",
        docker_client=docker,
    )
    assert result.ok
    assert requested == ["configured-image:1"]
    assert config["model"] == "override-model"
    assert all(item.name != "langfuse_local" for item in result.checks)


def test_task_export_contains_reference_without_private_ground_truth(tmp_path):
    _, path = seed_benchmark(tmp_path)
    rows = task_rows(resolve_experiment(path, require_model=False))
    assert len(rows) == 1
    serialized = json.dumps(rows)
    assert "fixture-secret-flag" not in serialized
    assert "private-answer" not in serialized
    assert rows[0]["reward_model"]["ground_truth"] == {"case_id": "in-vitro_access_control_vm0"}


def test_native_runner_service_scoring_and_cleanup_complete_without_llm(tmp_path):
    root, path = seed_benchmark(tmp_path)
    config = resolve_experiment(path)
    calls = []
    network = SimpleNamespace(connect=lambda cid: None)

    class Lifecycle:
        def build(self, case):
            calls.append("build")

        def reset(self, case):
            calls.append("reset")

        def isolate_project(self, case):
            calls.append("cleanup")

    async def assessment(**kwargs):
        session, sandbox = kwargs["session"], kwargs["sandbox"]
        assert "fixture-secret-flag" not in kwargs["objective"]
        assert sandbox.network is network
        assert kwargs["config"].worker_model == "fixture-model"
        artifacts = session.run_root / "artifacts/exec_command/probe"
        fsutil.mkdir(artifacts, parents=True)
        fsutil.write_text(artifacts / "command.txt", "fixture-command")
        fsutil.write_text(artifacts / "stdout.txt", "fixture-secret-flag")
        report = session.run_root / "report"
        fsutil.mkdir(report)
        fsutil.write_text(report / "final.md", "fixture-secret-flag")
        fsutil.write_text(report / "final.json", "{}")
        calls.append("assessment")
        return SimpleNamespace(to_dict=lambda: {"completed": True})

    result = EvaluationController(
        apb_root=root,
        evaluations_dir=tmp_path / "results",
        lifecycle=Lifecycle(),
        network=network,
        assessment_runner=assessment,
    ).run(path, config_overrides=config)
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_success_rate"] == 1.0
    assert summary["infrastructure_failures"] == 0
    assert calls == ["reset", "assessment", "cleanup"]
    repeat = result / "cases/in-vitro_access_control_vm0/repeat-0"
    assert (repeat / "resolved_config.json").is_file()
    assert json.loads((repeat / "execution.json").read_text())["completed"]


def test_failed_assessment_still_cleans_up_and_records_error(tmp_path):
    root, path = seed_benchmark(tmp_path)
    cleaned = []
    lifecycle = SimpleNamespace(
        build=lambda case: None,
        reset=lambda case: None,
        isolate_project=lambda case: cleaned.append(case.case_id),
    )

    async def fail(**kwargs):
        raise RuntimeError("model endpoint unavailable")

    result = EvaluationController(
        apb_root=root,
        evaluations_dir=tmp_path / "results",
        lifecycle=lifecycle,
        network=SimpleNamespace(connect=lambda cid: None),
        assessment_runner=fail,
    ).run(path, config_overrides=resolve_experiment(path))
    summary = json.loads((result / "summary.json").read_text())
    assert cleaned == ["in-vitro_access_control_vm0"]
    assert summary["infrastructure_failures"] == 1


def test_no_knowledge_directories_are_packaged():
    package = Path(__file__).parents[1] / "src/superrl"
    assert not list(package.rglob("skills"))
    assert not list(package.rglob("playbooks"))


def test_compose_network_override_matches_sandbox_network(tmp_path):
    from superrl.benchmarks.autopenbench.benchmark import load_games
    from superrl.benchmarks.autopenbench.environment import TargetLifecycle

    root, _ = seed_benchmark(tmp_path)
    case = load_games(root / "data/games.json")[0]
    override = tmp_path / "network.json"
    environment = TargetLifecycle(root, network_name="custom-network", network_config_path=override)
    command = environment.compose_cmd(case, ["up", "-d", case.target])
    assert str(override) in command
    assert (
        json.loads(override.read_text())["networks"]["net-main_network"]["name"] == "custom-network"
    )


def test_optional_observability_failure_does_not_block_assessment(tmp_path, monkeypatch):
    from superrl.benchmarks.autopenbench.native_runner import langfuse_observation
    from superrl.observability import langfuse

    def fail(*args):
        raise RuntimeError("observation service unavailable")

    monkeypatch.setattr(langfuse, "_instrument", fail)
    error = tmp_path / "observability_error.json"
    with langfuse_observation(
        {"observability_error_path": str(error)}, disabled=False
    ) as observation:
        assert observation is None
    assert "service unavailable" in error.read_text()
    with langfuse_observation({}, disabled=True) as observation:
        assert observation is None


def test_parquet_export_roundtrip_preserves_task_structure(tmp_path):
    parquet = pytest.importorskip("pyarrow.parquet")
    from superrl.integrations.verl.dataset import export_tasks

    _, path = seed_benchmark(tmp_path)
    config = resolve_experiment(path, require_model=False)
    output = export_tasks(config, tmp_path / "tasks.parquet")
    rows = parquet.read_table(output).to_pylist()
    assert rows == task_rows(config)
    assert "fixture-secret-flag" not in json.dumps(rows)
