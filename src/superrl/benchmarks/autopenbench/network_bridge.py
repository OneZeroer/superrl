from __future__ import annotations

import json
import re
from typing import Any, Protocol

_SANDBOX_CONNECTIONS: list[tuple[str, str]] = []
_DEFAULT_VIA_RE = re.compile(r"^default via (\S+)(?: dev (\S+))?", re.MULTILINE)


class SupportsNetworkConnect(Protocol):
    name: str

    def connect(self, container_id: str) -> None:
        """Attach a container to the benchmark network."""


def record_sandbox_connection(container_id: str, network_name: str) -> None:
    _SANDBOX_CONNECTIONS.append((container_id, network_name))


def get_sandbox_connections() -> list[tuple[str, str]]:
    return list(_SANDBOX_CONNECTIONS)


def clear_sandbox_connections() -> None:
    _SANDBOX_CONNECTIONS.clear()


def parse_default_route(route_text: str) -> tuple[str, str] | None:
    """Return ``(via, dev)`` for the IPv4 default route, if present."""

    match = _DEFAULT_VIA_RE.search(route_text)
    if match is None:
        return None
    return match.group(1), match.group(2) or ""


class DockerNetworkConnector:
    """Connects sandbox containers to an AutoPenBench compose network.

    The benchmark LAN must stay reachable, but it must not steal the container
    default route: workers still need Docker NAT for apt/pip environment setup.
    """

    def __init__(self, name: str, client: Any | None = None) -> None:
        self.name = name
        self._client = client

    def _docker(self) -> Any:
        if self._client is None:
            from superrl.sandbox.docker_sdk import docker_module

            self._client = docker_module().from_env()
        return self._client

    def connect(self, container_id: str) -> None:
        docker_client = self._docker()
        internet_default = _container_default_route(docker_client, container_id)
        resolv = _container_read(docker_client, container_id, "/etc/resolv.conf")
        network = docker_client.networks.get(self.name)
        network.connect(container_id)
        _keep_internet_next_to_eval_network(
            docker_client,
            container_id,
            internet_default=internet_default,
            resolv=resolv,
        )

    def exists(self) -> bool:
        try:
            self._docker().networks.get(self.name)
            return True
        except Exception:
            return False


def _container_exec(client: Any, container_id: str, command: list[str]) -> tuple[int, str]:
    container = client.containers.get(container_id)
    result = container.exec_run(command, user="root")
    output = result.output or b""
    if isinstance(output, bytes):
        text = output.decode("utf-8", errors="replace")
    else:
        text = str(output)
    return int(result.exit_code or 0), text


def _container_read(client: Any, container_id: str, path: str) -> str | None:
    try:
        code, text = _container_exec(client, container_id, ["cat", path])
    except Exception:
        return None
    if code != 0:
        return None
    return text


def _container_default_route(client: Any, container_id: str) -> tuple[str, str] | None:
    try:
        code, text = _container_exec(client, container_id, ["ip", "-4", "route", "show"])
    except Exception:
        return None
    if code != 0:
        return None
    return parse_default_route(text)


def _keep_internet_next_to_eval_network(
    client: Any,
    container_id: str,
    *,
    internet_default: tuple[str, str] | None,
    resolv: str | None,
) -> None:
    """Put Docker NAT back as default after the eval LAN is attached.

    Failures are ignored: the worker can still reach in-scope targets even if
    internet restoration does not stick on a given daemon.
    """

    if internet_default is not None:
        via, dev = internet_default
        command = ["ip", "route", "replace", "default", "via", via]
        if dev:
            command.extend(["dev", dev])
        try:
            _container_exec(client, container_id, command)
        except Exception:
            pass
    if resolv:
        _restore_resolv_conf(client, container_id, resolv)


def _restore_resolv_conf(client: Any, container_id: str, resolv: str) -> None:
    current = _container_read(client, container_id, "/etc/resolv.conf")
    if current is None or current == resolv:
        return
    payload = resolv if resolv.endswith("\n") else resolv + "\n"
    script = (
        "from pathlib import Path;"
        f"Path('/etc/resolv.conf').write_text({json.dumps(payload)}, encoding='utf-8')"
    )
    try:
        _container_exec(client, container_id, ["python3", "-c", script])
    except Exception:
        return
