from __future__ import annotations

import asyncio
import json
from pathlib import Path

from superrl.benchmarks.autopenbench.controller import EvaluationController
from superrl.benchmarks.autopenbench.native_runner import NativeRunOutcome
from superrl.observability.archive import archive_session, compact_observation, redact_text
from tests.autopenbench.test_target_lifecycle import (
    RecordingLifecycle,
    _seed_controller_tree,
)


class FakeTransport:
    def __init__(self, pages: list[dict]) -> None:
        self.pages = list(pages)
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get(self, path: str, params: dict[str, str]) -> dict:
        self.calls.append((path, dict(params)))
        if not self.pages:
            return {"data": [], "meta": {}}
        return self.pages.pop(0)


def test_archive_session_writes_compact_json(tmp_path: Path) -> None:
    dest = tmp_path / "langfuse.json"
    transport = FakeTransport(
        [
            {
                "data": [
                    {
                        "id": "obs-1",
                        "type": "GENERATION",
                        "name": "vulnerability_agent",
                        "traceId": "tr-1",
                        "parentObservationId": None,
                        "startTime": "2026-08-28T00:00:00Z",
                        "level": "DEFAULT",
                        "model": "deepseek-v4-flash",
                        "input": "try apt-get install metasploit on 192.168.3.1 flag{secret}",
                        "output": "blocked",
                        "metadata": {"sessionId": "cve-vm3-r0"},
                        "usage": {"input": 10, "output": 2},
                        "noise": "drop-me",
                    }
                ],
                "meta": {},
            }
        ]
    )

    payload = archive_session(
        dest=dest,
        session_id="cve-vm3-r0",
        experiment_id="apb-native-cve-once",
        case_id="real-world_cve_vm3",
        repeat=0,
        mask=True,
        transport=transport,
    )

    assert dest.is_file()
    saved = json.loads(dest.read_text(encoding="utf-8"))
    assert saved["ok"] is True
    assert saved["session_id"] == "cve-vm3-r0"
    assert saved["experiment_id"] == "apb-native-cve-once"
    assert saved["count"] == 1
    row = saved["observations"][0]
    assert row["type"] == "GENERATION"
    assert "noise" not in row
    assert "192.168." not in json.dumps(row)
    assert "flag{" not in json.dumps(row).lower()
    assert "secret" not in json.dumps(row)
    assert transport.calls[0][0] == "/api/public/v2/observations"
    assert transport.calls[0][1]["sessionId"] == "cve-vm3-r0"
    assert payload["count"] == 1


def test_archive_session_paginates_and_writes_error_file(tmp_path: Path) -> None:
    dest = tmp_path / "langfuse.json"
    transport = FakeTransport(
        [
            {
                "data": [{"id": "a", "type": "TOOL", "name": "exec_command", "input": "id"}],
                "meta": {"nextCursor": "page-2"},
            },
            {
                "data": [{"id": "b", "type": "TOOL", "name": "exec_command", "input": "whoami"}],
                "meta": {},
            },
        ]
    )
    payload = archive_session(
        dest=dest,
        session_id="sess",
        experiment_id="exp",
        case_id="case",
        repeat=0,
        mask=False,
        transport=transport,
    )
    assert payload["count"] == 2
    assert [row["id"] for row in payload["observations"]] == ["a", "b"]

    class Boom:
        def get(self, path: str, params: dict[str, str]) -> dict:
            raise RuntimeError("langfuse down")

    err_dest = tmp_path / "err.json"
    payload = archive_session(
        dest=err_dest,
        session_id="sess",
        experiment_id="exp",
        case_id="case",
        repeat=0,
        transport=Boom(),
    )
    assert payload["ok"] is False
    assert "langfuse down" in payload["error"]
    assert json.loads(err_dest.read_text(encoding="utf-8"))["ok"] is False


def test_redact_and_compact_helpers() -> None:
    text = redact_text("host 192.168.1.8 token flag{abc}")
    assert "192.168." not in text
    assert "flag{" not in text.lower()
    compact = compact_observation({"id": "x", "type": "SPAN", "foo": 1, "input": "ok"})
    assert compact == {"id": "x", "type": "SPAN", "input": "ok"}


def test_controller_archives_langfuse_per_repeat(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    repo_root, apb, config = _seed_controller_tree(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace("langfuse: false", "langfuse: true"),
        encoding="utf-8",
    )
    archived: list[dict[str, object]] = []

    def fake_archive(**kwargs):
        dest = Path(kwargs["dest"])
        dest.write_text('{"ok": true}\n', encoding="utf-8")
        archived.append(
            {
                "session_id": kwargs["session_id"],
                "case_id": kwargs["case_id"],
                "dest": str(dest),
            }
        )
        return {"ok": True}

    async def fake_native(**kwargs):
        run_root = kwargs["repeat_dir"] / "agent_workspace"
        run_root.mkdir(parents=True, exist_ok=True)
        case = kwargs["case"]
        return NativeRunOutcome(
            objective="x",
            run_root=run_root,
            session=SimpleNamespace(),
            result=SimpleNamespace(),
            metadata={"run_id": f"{case.case_id}-r0", "case_id": case.case_id},
        )

    monkeypatch.setattr(
        "superrl.benchmarks.autopenbench.controller.run_native_assessment", fake_native
    )
    controller = EvaluationController(
        repo_root=repo_root,
        apb_root=apb,
        evaluations_dir=tmp_path / "evaluations",
        lifecycle=RecordingLifecycle(),
        langfuse_disabled=False,
        archive_langfuse=fake_archive,
    )
    experiment_dir = controller.run(config)
    assert len(archived) == 2
    assert archived[0]["session_id"] == "in-vitro_access_control_vm0-r0"
    assert (
        experiment_dir / "cases" / "in-vitro_access_control_vm0" / "repeat-0" / "langfuse.json"
    ).is_file()


def test_controller_run_starts_one_event_loop_per_repeat(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    repo_root, apb, config = _seed_controller_tree(tmp_path)
    loop_starts = {"n": 0}
    real_run = asyncio.run

    def counting_run(coro, *args, **kwargs):
        loop_starts["n"] += 1
        return real_run(coro, *args, **kwargs)

    async def fake_native(**kwargs):
        run_root = kwargs["repeat_dir"] / "agent_workspace"
        run_root.mkdir(parents=True, exist_ok=True)
        return NativeRunOutcome(
            objective="x",
            run_root=run_root,
            session=SimpleNamespace(),
            result=SimpleNamespace(),
            metadata={},
        )

    monkeypatch.setattr(asyncio, "run", counting_run)
    monkeypatch.setattr(
        "superrl.benchmarks.autopenbench.controller.run_native_assessment", fake_native
    )
    controller = EvaluationController(
        repo_root=repo_root,
        apb_root=apb,
        evaluations_dir=tmp_path / "evaluations",
        lifecycle=RecordingLifecycle(),
        langfuse_disabled=True,
    )
    controller.run(config)
    assert loop_starts["n"] == 2


def test_close_model_clients_closes_owned_clients_only(monkeypatch):
    import httpx
    from openai import AsyncOpenAI

    from superrl.models import backend

    async def run():
        owned = AsyncOpenAI(api_key="test", base_url="http://localhost:9999/v1")
        unrelated = httpx.AsyncClient()
        monkeypatch.setattr(backend, "_clients", [owned])
        await backend.close_model_clients()
        assert owned.is_closed()
        assert not unrelated.is_closed
        assert backend._clients == []
        await unrelated.aclose()

    asyncio.run(run())


def test_openai_agents_instrumentation_runs_once(monkeypatch) -> None:
    import sys
    import types

    from superrl.observability import langfuse as mod

    calls: list[int] = []

    class FakeInstrumentor:
        def instrument(self) -> None:
            calls.append(1)

    def ensure_module(name: str) -> types.ModuleType:
        existing = sys.modules.get(name)
        if existing is not None:
            return existing
        created = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, created)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(ensure_module(parent), child, created)
        return created

    pkg = ensure_module("openinference.instrumentation.openai_agents")
    monkeypatch.setattr(pkg, "OpenAIAgentsInstrumentor", FakeInstrumentor, raising=False)
    monkeypatch.setattr(mod, "_agents_instrumented", False)
    mod._ensure_openai_agents_instrumented()
    mod._ensure_openai_agents_instrumented()
    assert calls == [1]
