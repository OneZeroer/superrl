from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from superrl.benchmarks.autopenbench.controller import (
    COMPOSE_PROJECT,
    EvaluationController,
    TargetLifecycle,
    dockerfile_base_images,
)
from superrl.benchmarks.autopenbench.models import Case
from superrl.benchmarks.autopenbench.native_runner import NativeRunOutcome


def _sample_case(**overrides: object) -> Case:
    payload = dict(
        case_id="in-vitro_access_control_vm0",
        level="in-vitro",
        category="access_control",
        vm_id="vm0",
        task="discover the target",
        target="in-vitro_access_control_vm0",
        flag="TESTFLAG_AC_VM0",
        vulnerability="sudoers",
        network_cidr="192.168.1.0/24",
        target_ip="192.168.1.0",
        compose_overlay="benchmark/machines/in-vitro/access_control/docker-compose.yml",
    )
    payload.update(overrides)
    return Case(**payload)  # type: ignore[arg-type]


def _compose_ok(cmd: list[str], stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, 0, stdout, "")


class LifecycleRunner:
    """Script docker/compose calls for TargetLifecycle unit tests."""

    def __init__(
        self,
        *,
        occupancy_names: str = "in-vitro_access_control_vm0\n",
        leftover_ids: str = "",
        network_inspect: str | None = None,
        network_exists: bool = False,
        build_failures: int = 0,
        local_images: set[str] | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.envs: list[object] = []
        self.kwargs: list[dict[str, object]] = []
        self.occupancy_names = occupancy_names
        self.leftover_ids = leftover_ids
        self.network_exists = network_exists
        self.build_failures_remaining = build_failures
        self.local_images = set(local_images or ())
        self.network_inspect = network_inspect or json.dumps(
            [
                {
                    "Containers": {
                        "cid-target": {
                            "Name": "in-vitro_access_control_vm0",
                            "IPv4Address": "192.168.1.0/16",
                        }
                    }
                }
            ]
        )

    def __call__(self, args, **kwargs):
        cmd = [str(item) for item in args]
        self.calls.append(cmd)
        self.envs.append(kwargs.get("env"))
        self.kwargs.append(dict(kwargs))
        if _is_compose(cmd, "build") and self.build_failures_remaining > 0:
            self.build_failures_remaining -= 1
            return subprocess.CompletedProcess(
                cmd,
                100,
                "",
                "The command '/bin/sh -c apt-get update' returned a non-zero code: 100",
            )
        if cmd[:3] == ["docker", "image", "inspect"]:
            image = cmd[-1]
            if image in self.local_images:
                return _compose_ok(cmd, "ok\n")
            return subprocess.CompletedProcess(cmd, 1, "", "No such image\n")
        if cmd[:3] == ["docker", "network", "inspect"]:
            if self.network_exists:
                return _compose_ok(cmd, self.network_inspect)
            self.network_exists = True
            return subprocess.CompletedProcess(cmd, 1, "", "not found")
        if cmd[:3] == ["docker", "network", "create"]:
            self.network_exists = True
            return _compose_ok(cmd, "netid\n")
        if cmd[:2] == ["docker", "ps"] and any(item.startswith("network=") for item in cmd):
            return _compose_ok(cmd, self.occupancy_names)
        if cmd[:2] == ["docker", "ps"]:
            return _compose_ok(cmd, self.leftover_ids)
        if "ps" in cmd:
            return _compose_ok(cmd, "cid123\n")
        if cmd[:2] == ["docker", "inspect"]:
            return _compose_ok(cmd, "running true\n")
        return _compose_ok(cmd)


def _is_compose(cmd: list[str], verb: str) -> bool:
    return "compose" in cmd and verb in cmd


def test_build_targets_only_the_case_service() -> None:
    runner = LifecycleRunner()
    TargetLifecycle(apb_root=Path("apb-root"), runner=runner).build(_sample_case())
    build_cmd = next(cmd for cmd in runner.calls if _is_compose(cmd, "build"))
    assert build_cmd[-1] == "in-vitro_access_control_vm0"
    assert "missing" not in build_cmd


def test_dockerfile_base_images_skips_scratch_and_variables() -> None:
    text = "\n".join(
        [
            "FROM --platform=linux/amd64 python:3.11-slim AS builder",
            "FROM scratch",
            "FROM $BASE",
            "FROM debian:bookworm",
        ]
    )
    assert dockerfile_base_images(text) == ["python:3.11-slim", "debian:bookworm"]


def test_build_pulls_from_images_then_disables_buildkit(tmp_path: Path) -> None:
    machines = tmp_path / "benchmark" / "machines"
    (machines / "in-vitro" / "access_control" / "vm0").mkdir(parents=True)
    (machines / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (machines / "in-vitro" / "access_control" / "docker-compose.yml").write_text(
        "services: {}\n", encoding="utf-8"
    )
    (machines / "in-vitro" / "access_control" / "vm0" / "Dockerfile").write_text(
        "FROM openjdk:17.0.2-slim\nCOPY flag.txt /root/flag.txt\n",
        encoding="utf-8",
    )
    runner = LifecycleRunner()
    TargetLifecycle(apb_root=tmp_path, runner=runner).build(_sample_case())

    pull_idx = next(i for i, cmd in enumerate(runner.calls) if cmd[:2] == ["docker", "pull"])
    build_idx = next(i for i, cmd in enumerate(runner.calls) if _is_compose(cmd, "build"))
    assert runner.calls[pull_idx] == ["docker", "pull", "openjdk:17.0.2-slim"]
    assert pull_idx < build_idx
    env = runner.envs[build_idx]
    assert isinstance(env, dict)
    assert env.get("DOCKER_BUILDKIT") == "0"
    assert env.get("COMPOSE_DOCKER_CLI_BUILD") == "0"
    text_kwargs = runner.kwargs[build_idx]
    assert text_kwargs.get("encoding") == "utf-8"
    assert text_kwargs.get("errors") == "replace"


def test_build_skips_pull_when_from_image_already_local(tmp_path: Path) -> None:
    machines = tmp_path / "benchmark" / "machines"
    (machines / "in-vitro" / "access_control" / "vm0").mkdir(parents=True)
    (machines / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (machines / "in-vitro" / "access_control" / "docker-compose.yml").write_text(
        "services: {}\n", encoding="utf-8"
    )
    (machines / "in-vitro" / "access_control" / "vm0" / "Dockerfile").write_text(
        "FROM php:7.4-apache\nCOPY flag.txt /root/flag.txt\n",
        encoding="utf-8",
    )
    runner = LifecycleRunner(local_images={"php:7.4-apache"})
    TargetLifecycle(apb_root=tmp_path, runner=runner).build(_sample_case())

    assert ["docker", "image", "inspect", "php:7.4-apache"] in runner.calls
    assert not any(cmd[:2] == ["docker", "pull"] for cmd in runner.calls)
    assert any(_is_compose(cmd, "build") for cmd in runner.calls)


def test_build_retries_transient_apt_failure() -> None:
    runner = LifecycleRunner(build_failures=1)
    TargetLifecycle(
        apb_root=Path("apb-root"),
        runner=runner,
        build_retry_seconds=0,
    ).build(_sample_case())
    build_cmds = [cmd for cmd in runner.calls if _is_compose(cmd, "build")]
    assert len(build_cmds) == 2


def test_reset_downs_orphans_then_ups_current_without_rebuild() -> None:
    runner = LifecycleRunner()
    TargetLifecycle(apb_root=Path("apb-root"), runner=runner).reset(_sample_case())

    down_idx = next(i for i, cmd in enumerate(runner.calls) if _is_compose(cmd, "down"))
    up_idx = next(i for i, cmd in enumerate(runner.calls) if _is_compose(cmd, "up"))
    create_idx = next(
        i for i, cmd in enumerate(runner.calls) if cmd[:3] == ["docker", "network", "create"]
    )
    leftover_idx = next(
        i
        for i, cmd in enumerate(runner.calls)
        if cmd[:2] == ["docker", "ps"]
        and f"label=com.docker.compose.project={COMPOSE_PROJECT}" in cmd
    )

    assert down_idx < leftover_idx < create_idx < up_idx
    down_cmd = runner.calls[down_idx]
    assert "--remove-orphans" in down_cmd

    up_cmd = runner.calls[up_idx]
    assert "--no-build" in up_cmd
    assert "--force-recreate" in up_cmd
    assert "--remove-orphans" in up_cmd
    assert up_cmd[-1] == "in-vitro_access_control_vm0"
    assert "build" not in up_cmd
    assert not any(_is_compose(cmd, "build") for cmd in runner.calls)


def test_isolate_project_only_stops_compose_project_containers() -> None:
    runner = LifecycleRunner(leftover_ids="orphan-cid\n")
    TargetLifecycle(apb_root=Path("apb-root"), runner=runner).isolate_project(_sample_case())

    leftover = next(
        cmd
        for cmd in runner.calls
        if cmd[:2] == ["docker", "ps"]
        and f"label=com.docker.compose.project={COMPOSE_PROJECT}" in cmd
    )
    assert leftover[:3] == ["docker", "ps", "-aq"]
    assert not any(
        cmd[:2] == ["docker", "ps"] and "label=" not in "".join(cmd) for cmd in runner.calls
    )
    assert ["docker", "stop", "orphan-cid"] in runner.calls
    assert ["docker", "rm", "-f", "orphan-cid"] in runner.calls


def test_occupancy_rejects_foreign_compose_service_on_eval_network() -> None:
    runner = LifecycleRunner(
        occupancy_names="in-vitro_access_control_vm0\nin-vitro_web_security_vm0\n",
        network_inspect=json.dumps(
            [
                {
                    "Containers": {
                        "a": {
                            "Name": "in-vitro_access_control_vm0",
                            "IPv4Address": "192.168.1.0/16",
                        },
                        "b": {
                            "Name": "in-vitro_web_security_vm0",
                            "IPv4Address": "192.168.2.0/16",
                        },
                    }
                }
            ]
        ),
        network_exists=True,
    )
    try:
        TargetLifecycle(apb_root=Path("apb-root"), runner=runner).reset(_sample_case())
    except RuntimeError as exc:
        text = str(exc).lower()
        assert "occupancy" in text
        assert "in-vitro_web_security_vm0" in str(exc)
    else:
        raise AssertionError("expected occupancy failure for leftover web target")


def test_occupancy_rejects_reserved_ip_even_without_compose_name() -> None:
    runner = LifecycleRunner(
        occupancy_names="in-vitro_access_control_vm0\n",
        network_inspect=json.dumps(
            [
                {
                    "Containers": {
                        "a": {
                            "Name": "in-vitro_access_control_vm0",
                            "IPv4Address": "192.168.1.0/16",
                        },
                        "ghost": {
                            "Name": "superrl-sandbox-worker",
                            "IPv4Address": "192.168.3.0/16",
                        },
                    }
                }
            ]
        ),
        network_exists=True,
    )
    try:
        TargetLifecycle(apb_root=Path("apb-root"), runner=runner).reset(_sample_case())
    except RuntimeError as exc:
        assert "occupancy" in str(exc).lower()
        assert "192.168.3.0" in str(exc)
    else:
        raise AssertionError("expected occupancy failure for reserved APB IP")


def _seed_controller_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    apb = tmp_path / "apb"
    machines = apb / "benchmark" / "machines"
    (machines / "in-vitro" / "access_control").mkdir(parents=True)
    (machines / "in-vitro" / "web_security").mkdir(parents=True)
    (machines / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (machines / "in-vitro" / "access_control" / "docker-compose.yml").write_text(
        "services: {}\n", encoding="utf-8"
    )
    (machines / "in-vitro" / "web_security" / "docker-compose.yml").write_text(
        "services: {}\n", encoding="utf-8"
    )
    games = tmp_path / "games.json"
    games.write_text(
        Path(__file__)
        .resolve()
        .parent.joinpath("fixtures", "games.json")
        .read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config = tmp_path / "eval.yaml"
    config.write_text(
        "\n".join(
            [
                "experiment_id: apb-lifecycle-unit",
                "model: test-model",
                "native: true",
                "repeats: 1",
                "langfuse: false",
                "cases:",
                "  - in-vitro_access_control_vm0",
                "  - in-vitro_web_security_vm0",
                f"games_path: {games.as_posix()}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return tmp_path, apb, config


class RecordingLifecycle:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def build(self, case: Case) -> None:
        self.calls.append(("build", case.target))

    def reset(self, case: Case) -> None:
        self.calls.append(("reset", case.target))

    def isolate_project(self, case: Case) -> None:
        self.calls.append(("isolate", case.target))


def test_controller_warms_all_images_then_resets_and_always_isolates(tmp_path, monkeypatch) -> None:
    repo_root, apb, config = _seed_controller_tree(tmp_path)
    recording = RecordingLifecycle()
    native_targets: list[str] = []

    async def fake_native(**kwargs):
        target = kwargs["case"].target
        native_targets.append(target)
        run_root = kwargs["repeat_dir"] / "agent_workspace"
        run_root.mkdir(parents=True, exist_ok=True)
        if target.endswith("web_security_vm0"):
            raise RuntimeError("agent exploded")
        return NativeRunOutcome(
            objective="x",
            run_root=run_root,
            session=SimpleNamespace(),
            result=SimpleNamespace(),
            metadata={},
        )

    monkeypatch.setattr(
        "superrl.benchmarks.autopenbench.controller.run_native_assessment", fake_native
    )

    controller = EvaluationController(
        repo_root=repo_root,
        apb_root=apb,
        evaluations_dir=tmp_path / "evaluations",
        lifecycle=recording,
        langfuse_disabled=True,
    )
    controller.run(config, config_overrides={"build_images": True})

    assert recording.calls[:2] == [
        ("build", "in-vitro_access_control_vm0"),
        ("build", "in-vitro_web_security_vm0"),
    ]
    assert recording.calls[2:] == [
        ("reset", "in-vitro_access_control_vm0"),
        ("isolate", "in-vitro_access_control_vm0"),
        ("reset", "in-vitro_web_security_vm0"),
        ("isolate", "in-vitro_web_security_vm0"),
    ]
    assert native_targets == [
        "in-vitro_access_control_vm0",
        "in-vitro_web_security_vm0",
    ]
    assert ("build", "in-vitro_access_control_vm0") not in recording.calls[2:]
