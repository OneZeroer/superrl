from __future__ import annotations

import asyncio
import os

import pytest

from superrl.agent.sdk import build_agent
from superrl.runtime.models import ValidationError
from superrl.runtime.workspace import create_run_workspace
from superrl.sandbox.manager import (
    SandboxConfig,
    SandboxManager,
    SuperrlDockerSandboxClient,
    _ContainerOptions,
)
from superrl.tools import exec_command


def test_sandbox_config_defaults_to_kali_image():
    assert SandboxConfig().image == "superrl-kali:local"
    assert SandboxConfig().workspace_mount == "/workspace"


def test_sandbox_manager_requires_start_before_sdk_session():
    manager = SandboxManager(SandboxConfig())
    with pytest.raises(ValidationError):
        _ = manager.sdk_session


def test_worker_container_mounts_private_workspace_rw_and_shared_ro(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class FakeContainers:
        def create(self, **kwargs):
            captured.update(kwargs)
            return object()

    class FakeDockerClient:
        containers = FakeContainers()

    options = _ContainerOptions(
        workspace_dir=tmp_path / "worker",
        workspace_mount="/workspace",
        mounts=[
            __import__("docker").types.Mount(
                target="/shared",
                source=str(tmp_path / "published"),
                type="bind",
                read_only=True,
            )
        ],
    )
    client = SuperrlDockerSandboxClient(FakeDockerClient(), container_options=options)  # type: ignore[arg-type]
    monkeypatch.setattr(client, "image_exists", lambda _image: True)

    asyncio.run(client._create_container("superrl-kali:local"))

    mounts = captured["mounts"]
    assert {mount["Target"] for mount in mounts} == {"/workspace", "/shared"}
    by_target = {mount["Target"]: mount for mount in mounts}
    assert by_target["/workspace"]["ReadOnly"] is False
    assert by_target["/shared"]["ReadOnly"] is True


@pytest.mark.skipif(os.environ.get("SUPERRL_DOCKER_SMOKE") != "1", reason="Docker smoke is opt-in")
def test_sdk_sandbox_can_execute_harmless_command(tmp_path):
    async def run() -> None:
        session = create_run_workspace(
            objective="phase2 docker smoke",
            scope={"targets": ["127.0.0.1"], "max_command_seconds": 30},
            workspace_root=tmp_path,
            run_id="docker-smoke",
        )
        manager = SandboxManager(SandboxConfig(default_timeout_seconds=10))
        await manager.start(session)
        try:
            result = await exec_command(
                run_dir=session.workspace_dir,
                sandbox=manager,
                command="printf phase2-ok",
                timeout_seconds=10,
                risk="read_only",
            )
            assert result["success"] is True
            assert result["stdout_preview"] == "phase2-ok"
            assert (session.workspace_dir / "artifacts" / "exec_command").is_dir()
            agent = build_agent(role="scanner", session=session, sandbox=manager)
            assert agent.name == "superrl-scanner"
        finally:
            await manager.stop()

    asyncio.run(run())
