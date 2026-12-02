from __future__ import annotations

from superrl.sandbox.docker_sdk import docker_module


def test_docker_sdk_is_pypi_client_not_repo_folder():
    docker = docker_module()
    assert hasattr(docker, "from_env")
    assert hasattr(docker, "errors")
    origin = getattr(docker, "__file__", "") or ""
    assert "superrl\\docker" not in origin.replace("/", "\\")
    assert "superrl/docker" not in origin.replace("\\", "/")
