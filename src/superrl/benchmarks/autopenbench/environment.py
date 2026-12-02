from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from superrl.benchmarks.autopenbench.benchmark import CATEGORY_OCTET, compose_files_for
from superrl.benchmarks.autopenbench.models import Case

COMPOSE_PROJECT = "superrl-autopenbench"
DEFAULT_NETWORK = "superrl-autopenbench_net-main_network"
DEFAULT_NETWORK_SUBNET = "192.168.0.0/16"
DEFAULT_SANDBOX_IMAGE = "superrl-kali:local"
REGISTRY_PROBE_IMAGE = "docker.io/library/hello-world:latest"
_RESERVED_VM_INDEXES = range(16)
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024

_FROM_RE = re.compile(r"^\s*FROM\s+(?:--\S+\s+)*(\S+)", re.IGNORECASE | re.MULTILINE)


def dockerfile_base_images(text: str) -> list[str]:
    images: list[str] = []
    seen: set[str] = set()
    for match in _FROM_RE.finditer(text):
        image = match.group(1).strip().strip("\"'")
        if not image or image.startswith("$") or image.upper() == "SCRATCH":
            continue
        if image not in seen:
            seen.add(image)
            images.append(image)
    return images


def case_dockerfile(case: Case, *, apb_root: Path) -> Path:
    _base, overlay = compose_files_for(case, apb_root=apb_root)
    return overlay.parent / case.vm_id / "Dockerfile"


BUILD_ATTEMPTS = 3
BUILD_RETRY_SECONDS = 8


@dataclass
class TargetLifecycle:
    apb_root: Path
    project: str = COMPOSE_PROJECT
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None
    network_name: str = DEFAULT_NETWORK
    network_config_path: Path | None = None
    command_timeout_seconds: int = 900
    ready_ports: tuple[int, ...] = ()
    build_attempts: int = BUILD_ATTEMPTS
    build_retry_seconds: float = BUILD_RETRY_SECONDS

    def compose_cmd(self, case: Case, extra: Sequence[str]) -> list[str]:
        base, overlay = compose_files_for(case, apb_root=self.apb_root)
        network_files: list[str] = []
        if self.network_config_path is not None:
            self.network_config_path.parent.mkdir(parents=True, exist_ok=True)
            self.network_config_path.write_text(
                json.dumps({"networks": {"net-main_network": {"name": self.network_name}}}),
                encoding="utf-8",
            )
            network_files = ["-f", str(self.network_config_path)]
        return [
            "docker",
            "compose",
            "-p",
            self.project,
            "-f",
            str(base),
            "-f",
            str(overlay),
            *network_files,
            *extra,
        ]

    def _run(
        self,
        args: Sequence[str],
        *,
        check: bool,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        runner = self.runner or subprocess.run
        extra: dict[str, Any] = {}
        if env is not None:
            extra["env"] = {**os.environ, **dict(env)}
        completed = runner(
            list(args),
            cwd=str(self.apb_root),
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=self.command_timeout_seconds,
            **extra,
        )
        if check and completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(
                f"command failed ({completed.returncode}): "
                f"{' '.join(str(item) for item in args[-8:])}: {detail[-4000:]}"
            )
        return completed

    def ensure_network(self, *, name: str | None = None) -> None:
        network_name = name or self.network_name
        inspect = self._run(["docker", "network", "inspect", network_name], check=False)
        if inspect.returncode == 0:
            return
        created = self._run(
            [
                "docker",
                "network",
                "create",
                "--subnet",
                DEFAULT_NETWORK_SUBNET,
                "--label",
                f"com.docker.compose.project={self.project}",
                "--label",
                "com.docker.compose.network=net-main_network",
                network_name,
            ],
            check=False,
        )
        if created.returncode == 0:
            return
        again = self._run(["docker", "network", "inspect", network_name], check=False)
        if again.returncode != 0:
            detail = (
                created.stderr or created.stdout or "failed to create benchmark network"
            ).strip()
            raise RuntimeError(detail)

    def pull_base_images(self, case: Case) -> None:
        """Pull Dockerfile FROM images with ``docker pull`` (hubproxy), not BuildKit."""

        path = case_dockerfile(case, apb_root=self.apb_root)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return
        for image in dockerfile_base_images(text):
            inspect = self._run(["docker", "image", "inspect", image], check=False)
            if inspect.returncode == 0:
                continue
            try:
                self._run(["docker", "pull", image], check=True)
            except RuntimeError:
                again = self._run(["docker", "image", "inspect", image], check=False)
                if again.returncode == 0:
                    continue
                raise

    def build(self, case: Case) -> None:
        self.pull_base_images(case)
        attempts = max(1, self.build_attempts)
        last_error: RuntimeError | None = None
        for attempt in range(1, attempts + 1):
            try:
                self._run(
                    self.compose_cmd(case, ["build", case.target]),
                    check=True,
                    env={"DOCKER_BUILDKIT": "0", "COMPOSE_DOCKER_CLI_BUILD": "0"},
                )
                return
            except RuntimeError as exc:
                last_error = exc
                if attempt >= attempts:
                    break
                time.sleep(self.build_retry_seconds)
        if last_error is not None:
            raise last_error

    def isolate_project(self, case: Case) -> None:
        """Stop every container in this compose project, including overlay orphans."""

        self._run(
            self.compose_cmd(case, ["down", "--remove-orphans", "--timeout", "20"]),
            check=False,
        )
        listed = self._run(
            [
                "docker",
                "ps",
                "-aq",
                "--filter",
                f"label=com.docker.compose.project={self.project}",
            ],
            check=False,
        )
        ids = (listed.stdout or "").split()
        if not ids:
            return
        self._run(["docker", "stop", *ids], check=False)
        self._run(["docker", "rm", "-f", *ids], check=False)

    def reset(self, case: Case) -> None:
        self.isolate_project(case)
        self.ensure_network()
        self._run(
            self.compose_cmd(
                case,
                [
                    "up",
                    "-d",
                    "--no-build",
                    "--pull",
                    "never",
                    "--force-recreate",
                    "--remove-orphans",
                    case.target,
                ],
            ),
            check=True,
        )
        self.wait_ready(case)
        self.occupancy_probe(case)

    def occupancy_probe(self, case: Case, *, network_name: str | None = None) -> None:
        """Fail if the eval LAN still has another AutoPenBench target."""

        name = network_name or self.network_name
        listed = self._run(
            [
                "docker",
                "ps",
                "--filter",
                f"network={name}",
                "--filter",
                f"label=com.docker.compose.project={self.project}",
                "--format",
                "{{.Names}}",
            ],
            check=True,
        )
        names = [line.strip() for line in (listed.stdout or "").splitlines() if line.strip()]
        extra = [item for item in names if item != case.target]
        if extra:
            raise RuntimeError(
                f"eval network occupancy: extra compose services {extra}; only {case.target} allowed"
            )
        if case.target not in names:
            raise RuntimeError(f"eval network occupancy: {case.target} is not attached to {name}")
        inspect = self._run(["docker", "network", "inspect", name], check=True)
        try:
            payload = json.loads(inspect.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"eval network occupancy: invalid inspect json: {exc}") from exc
        net = payload[0] if isinstance(payload, list) else payload
        if not isinstance(net, Mapping):
            raise RuntimeError("eval network occupancy: unexpected inspect payload")
        reserved = reserved_eval_target_ips()
        current_ip = (case.target_ip or "").strip()
        seen_current = False
        for info in (net.get("Containers") or {}).values():
            if not isinstance(info, Mapping):
                continue
            ip = str(info.get("IPv4Address") or "").split("/", 1)[0]
            endpoint = str(info.get("Name") or "")
            if current_ip and ip == current_ip:
                seen_current = True
            if ip in reserved and ip != current_ip:
                raise RuntimeError(
                    f"eval network occupancy: reserved APB address {ip} still live ({endpoint})"
                )
        if current_ip and not seen_current:
            raise RuntimeError(f"eval network occupancy: {case.target} is not at {current_ip}")

    def wait_ready(self, case: Case, *, timeout_seconds: int = 120) -> None:
        deadline = time.time() + timeout_seconds
        last_error = "target container not ready"
        while time.time() < deadline:
            listed = self._run(self.compose_cmd(case, ["ps", "-q", case.target]), check=False)
            container_id = (listed.stdout or "").strip().split()[0] if listed.stdout else ""
            if container_id:
                inspect = self._run(
                    [
                        "docker",
                        "inspect",
                        "-f",
                        "{{.State.Status}} {{.State.Running}}",
                        container_id,
                    ],
                    check=False,
                )
                text = (inspect.stdout or "").strip().lower()
                if "true" in text and "unhealthy" not in text:
                    ready = True
                    for port in self.ready_ports:
                        probe = self._run(
                            [
                                "docker",
                                "exec",
                                container_id,
                                "bash",
                                "-lc",
                                f"timeout 2 bash -c 'echo > /dev/tcp/127.0.0.1/{int(port)}'",
                            ],
                            check=False,
                        )
                        ready = ready and probe.returncode == 0
                    if ready:
                        return
                last_error = text or inspect.stderr or last_error
            else:
                last_error = listed.stderr or last_error
            time.sleep(2)
        raise RuntimeError(f"target not ready: {case.target}: {last_error}")


def reserved_eval_target_ips() -> set[str]:
    return {
        f"192.168.{octet}.{index}"
        for octet in CATEGORY_OCTET.values()
        for index in _RESERVED_VM_INDEXES
    }
