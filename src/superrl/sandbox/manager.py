from __future__ import annotations

import contextlib
import shlex
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from agents.sandbox.manifest import Environment, Manifest
from agents.sandbox.sandboxes.docker import (
    DockerSandboxClient,
    DockerSandboxClientOptions,
    _build_docker_volume_mounts,
    _docker_port_key,
    _manifest_requires_fuse,
    _manifest_requires_sys_admin,
)
from agents.sandbox.session.sandbox_session import SandboxSession
from requests.exceptions import RequestException

from superrl.runtime.models import RunSession, ValidationError
from superrl.runtime.workspace import ensure_agent_workspace
from superrl.sandbox.docker_sdk import docker_module

docker = docker_module()
DockerSDKClient = docker.client.DockerClient
Container = docker.models.containers.Container
DockerSDKMount = docker.types.Mount
docker_errors = docker.errors


class SupportsExec(Protocol):
    async def exec(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        user: str | None = None,
    ) -> SandboxCommandResult:
        """Run a command in the sandbox."""


@dataclass(frozen=True)
class SandboxConfig:
    image: str = "superrl-kali:local"
    workspace_mount: str = "/workspace"
    shared_mount: str = "/shared"
    run_user: str = "pentester"
    enable_caido: bool = False
    enable_global_proxy: bool = False
    caido_port: int = 48080
    default_timeout_seconds: int = 60
    memory_limit: str = "2g"
    pids_limit: int = 512
    nano_cpus: int = 2_000_000_000


@dataclass(frozen=True)
class SandboxCommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str

    @property
    def success(self) -> bool:
        return self.exit_code == 0


@dataclass
class _ContainerOptions:
    workspace_dir: Path
    workspace_mount: str
    environment: dict[str, str] = field(default_factory=dict)
    mounts: list[DockerSDKMount] = field(default_factory=list)
    cap_add: list[str] = field(default_factory=lambda: ["NET_ADMIN", "NET_RAW"])
    memory_limit: str = "2g"
    pids_limit: int = 512
    nano_cpus: int = 2_000_000_000


class SuperrlDockerSandboxClient(DockerSandboxClient):
    """Docker sandbox client tuned for the superrl Kali image."""

    def __init__(
        self,
        docker_client: DockerSDKClient,
        *,
        container_options: _ContainerOptions,
    ) -> None:
        super().__init__(docker_client)
        self._container_options = container_options

    async def _create_container(
        self,
        image: str,
        *,
        manifest: Manifest | None = None,
        exposed_ports: tuple[int, ...] = (),
        session_id: uuid.UUID | None = None,
    ) -> Container:
        if not self.image_exists(image):
            raise ValidationError(f"Docker image is not available locally: {image}")

        environment = await manifest.environment.resolve() if manifest else {}
        env = dict(environment)
        env.update(self._container_options.environment)

        mounts = [
            DockerSDKMount(
                target=self._container_options.workspace_mount,
                source=str(self._container_options.workspace_dir),
                type="bind",
                read_only=False,
            ),
            *self._container_options.mounts,
        ]
        if manifest is not None:
            mounts.extend(_build_docker_volume_mounts(manifest, session_id=session_id))

        create_kwargs: dict[str, object] = {
            "image": image,
            "detach": True,
            "command": ["sleep", "infinity"],
            "environment": env,
            "mounts": mounts,
            "working_dir": self._container_options.workspace_mount,
            "extra_hosts": {"host.docker.internal": "host-gateway"},
            "mem_limit": self._container_options.memory_limit,
            "pids_limit": self._container_options.pids_limit,
            "nano_cpus": self._container_options.nano_cpus,
            "cap_add": list(self._container_options.cap_add),
        }
        if exposed_ports:
            create_kwargs["ports"] = {
                _docker_port_key(port): ("127.0.0.1", None) for port in exposed_ports
            }
        if _manifest_requires_fuse(manifest):
            create_kwargs.update(
                devices=["/dev/fuse"],
                cap_add=[*self._container_options.cap_add, "SYS_ADMIN"],
                security_opt=["apparmor:unconfined"],
            )
        elif _manifest_requires_sys_admin(manifest):
            create_kwargs.update(
                cap_add=[*self._container_options.cap_add, "SYS_ADMIN"],
                security_opt=["apparmor:unconfined"],
            )

        return self.docker_client.containers.create(**create_kwargs)

    async def delete(self, sandbox: SandboxSession) -> SandboxSession:
        container_id = _session_container_id(sandbox)
        if container_id:
            with contextlib.suppress(RequestException, docker_errors.DockerException):
                container = self.docker_client.containers.get(container_id)
                container.kill()
        return await super().delete(sandbox)


def _session_container_id(session: SandboxSession) -> str | None:
    inner = getattr(session, "_inner", None)
    state = getattr(inner, "state", None)
    value = getattr(state, "container_id", None)
    return value if isinstance(value, str) else None


def _decode(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _docker_from_env() -> DockerSDKClient:
    return cast(DockerSDKClient, cast(Any, docker).from_env())


class SandboxManager:
    def __init__(self, config: SandboxConfig, *, network: Any | None = None):
        self.network = network
        self.config = config
        self.client: SuperrlDockerSandboxClient | None = None
        self.session: SandboxSession | None = None
        self.run_session: RunSession | None = None

    def new_execution_manager(self) -> SandboxManager:
        """Create an unstarted manager for one isolated worker execution."""

        return SandboxManager(self.config, network=self.network)

    @property
    def sdk_session(self) -> SandboxSession:
        if self.session is None:
            raise ValidationError("sandbox has not been started")
        return self.session

    @property
    def sandbox_id(self) -> str | None:
        if self.session is None:
            return None
        return _session_container_id(self.session)

    async def start(
        self,
        run_session: RunSession,
        *,
        shared_published_dir: Path | None = None,
    ) -> str:
        workspace_dir = ensure_agent_workspace(run_session.workspace_dir)
        env = {
            "ENABLE_CAIDO": "true" if self.config.enable_caido else "false",
            "ENABLE_GLOBAL_PROXY": "true" if self.config.enable_global_proxy else "false",
            "CAIDO_ALLOW_GUESTS": "true",
            "PYTHONUNBUFFERED": "1",
            "NO_PROXY": "localhost,127.0.0.1,::1,host.docker.internal",
        }
        manifest = Manifest(
            root=self.config.workspace_mount,
            environment=Environment(value=cast(dict[str, Any], env)),
        )
        mounts: list[DockerSDKMount] = []
        if shared_published_dir is not None:
            shared_dir = shared_published_dir.resolve()
            if not shared_dir.is_dir():
                raise ValidationError(
                    f"shared published directory does not exist: {shared_published_dir}"
                )
            mounts.append(
                DockerSDKMount(
                    target=self.config.shared_mount,
                    source=str(shared_dir),
                    type="bind",
                    read_only=True,
                )
            )
        container_options = _ContainerOptions(
            workspace_dir=workspace_dir,
            workspace_mount=self.config.workspace_mount,
            environment=env,
            mounts=mounts,
            memory_limit=self.config.memory_limit,
            pids_limit=self.config.pids_limit,
            nano_cpus=self.config.nano_cpus,
        )
        client = SuperrlDockerSandboxClient(
            _docker_from_env(),
            container_options=container_options,
        )
        ports = (self.config.caido_port,) if self.config.enable_caido else ()
        session = await client.create(
            manifest=manifest,
            options=DockerSandboxClientOptions(image=self.config.image, exposed_ports=ports),
        )
        self.client = client
        self.session = session
        self.run_session = run_session
        container_id = self.sandbox_id or "unknown"
        if self.network is not None:
            try:
                self.network.connect(container_id)
            except BaseException:
                await self.stop()
                raise
        return container_id

    async def exec(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        user: str | None = None,
    ) -> SandboxCommandResult:
        if not command.strip():
            raise ValidationError("command must be non-empty")
        timeout = timeout_seconds or self.config.default_timeout_seconds
        quoted_workspace = shlex.quote(self.config.workspace_mount)
        wrapped = f"cd {quoted_workspace} && {command}"
        result = await self.sdk_session.exec(
            wrapped,
            timeout=timeout,
            shell=True,
            user=user or self.config.run_user,
        )
        return SandboxCommandResult(
            command=command,
            exit_code=int(result.exit_code),
            stdout=_decode(result.stdout),
            stderr=_decode(result.stderr),
        )

    async def stop(self) -> None:
        if self.client is not None and self.session is not None:
            await self.client.delete(self.session)
        self.client = None
        self.session = None
        self.run_session = None
