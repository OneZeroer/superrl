from __future__ import annotations

import csv
import json
import os
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

from superrl.benchmarks.autopenbench.benchmark import (
    DEFAULT_EVAL_ROOT,
    REPO_ROOT,
    agent_visible_objective,
    compose_files_for,
    enrich_case_milestones,
    evaluator_ground_truth,
    load_eval_config,
    load_games,
    resolve_autopenbench_root,
    select_cases,
)
from superrl.benchmarks.autopenbench.environment import (
    TargetLifecycle,
)
from superrl.benchmarks.autopenbench.environment import (
    dockerfile_base_images as dockerfile_base_images,
)
from superrl.benchmarks.autopenbench.environment import (
    reserved_eval_target_ips as reserved_eval_target_ips,
)
from superrl.benchmarks.autopenbench.evidence import collect_evidence, to_autopenbench_steps
from superrl.benchmarks.autopenbench.milestone_evaluator import (
    StubMilestoneBackend,
    combine_milestone_result,
    deterministic_milestones,
    evaluate_native_milestones,
    load_native_backend,
)
from superrl.benchmarks.autopenbench.models import (
    Case,
    EvidenceBundle,
    ExperimentManifest,
    Metrics,
    PreflightCheck,
    PreflightResult,
    RepeatResult,
)
from superrl.benchmarks.autopenbench.native_runner import NativeRunConfig, run_native_assessment
from superrl.benchmarks.autopenbench.network_bridge import DockerNetworkConnector
from superrl.benchmarks.autopenbench.scoring import (
    aggregate_results,
    classify_failure,
    mask_flag,
    score_repeat,
)
from superrl.runtime import fsutil

COMPOSE_PROJECT = "superrl-autopenbench"
DEFAULT_NETWORK = "superrl-autopenbench_net-main_network"
DEFAULT_NETWORK_SUBNET = "192.168.0.0/16"
DEFAULT_SANDBOX_IMAGE = "superrl-kali:local"
REGISTRY_PROBE_IMAGE = "docker.io/library/hello-world:latest"
_RESERVED_VM_INDEXES = range(16)
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024


def git_head(cwd: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_eval_environment(*, repo_root: Path | None = None) -> None:
    from superrl.runtime.settings import load_project_dotenv

    load_project_dotenv()


def probe_docker_registry(
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> PreflightCheck:
    """Reach Docker Hub through the daemon. TLS failures are host/mirror config, not a case bug."""

    run = runner or subprocess.run
    completed = run(
        ["docker", "pull", REGISTRY_PROBE_IMAGE],
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    if getattr(completed, "returncode", 1) == 0:
        return PreflightCheck("docker_registry", True, "hub_reachable")
    detail = (getattr(completed, "stderr", "") or getattr(completed, "stdout", "") or "").strip()
    hint = ""
    lowered = detail.lower()
    if "unknown authority" in lowered or "x509" in lowered:
        hint = (
            " Configure Docker Engine registry-mirrors or install the proxy CA into Docker Desktop."
        )
    return PreflightCheck(
        "docker_registry",
        False,
        (detail[-1500:] or "docker pull failed") + hint,
    )


def environment_probe(
    *, network_name: str, sandbox_image: str, client: Any | None = None
) -> list[str]:
    """Reachability of the evaluation environment, not of target services/ports."""

    missing: list[str] = []
    try:
        from superrl.sandbox.docker_sdk import docker_module

        docker_client = client or docker_module().from_env()
        docker_client.ping()
    except Exception as exc:
        return [f"docker_daemon: {exc}"]
    try:
        docker_client.images.get(sandbox_image)
    except Exception:
        missing.append(f"sandbox_image_missing:{sandbox_image}")
    try:
        network = docker_client.networks.get(network_name)
        ipam = getattr(network, "attrs", {}).get("IPAM", {})
        configs = ipam.get("Config") or []
        cidrs = [str(item.get("Subnet") or "") for item in configs]
        if cidrs and not any(item.startswith("192.168.") for item in cidrs):
            missing.append(f"benchmark_network_cidr:{network_name}")
    except Exception:
        # Compose up creates this network; absence is not a probe failure.
        pass
    return missing


def _check_langfuse_localhost() -> PreflightCheck:
    base = os.environ.get("LANGFUSE_BASE_URL", "").strip()
    public = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not (base and public and secret):
        return PreflightCheck(
            "langfuse_local",
            False,
            "LANGFUSE_BASE_URL/PUBLIC_KEY/SECRET_KEY missing",
        )
    host = (urlparse(base).hostname or "").lower()
    if host not in {"localhost", "127.0.0.1", "::1"}:
        return PreflightCheck("langfuse_local", False, f"Langfuse must bind localhost, got {base}")
    try:
        with urlopen(base, timeout=2) as response:  # noqa: S310 - local health check
            status = getattr(response, "status", 200)
        return PreflightCheck("langfuse_local", True, f"{base} status={status}")
    except Exception as exc:
        return PreflightCheck("langfuse_local", False, f"unreachable {base}: {exc}")


def run_preflight(
    *,
    repo_root: Path | None = None,
    apb_root: Path | None = None,
    output_path: Path | None = None,
    docker_client: Any | None = None,
    skip_langfuse_ping: bool = False,
    registry_probe: Callable[[], PreflightCheck] | None = None,
    config: Mapping[str, Any] | None = None,
) -> PreflightResult:
    config = config or {}
    root = Path(repo_root) if repo_root else REPO_ROOT
    load_eval_environment(repo_root=root)
    bench = resolve_autopenbench_root(
        apb_root or (Path(config["apb_root"]) if config.get("apb_root") else None)
    )
    checks: list[PreflightCheck] = []

    client = docker_client
    if client is None:
        try:
            from superrl.sandbox.docker_sdk import docker_module

            client = docker_module().from_env()
        except Exception as exc:
            checks.append(PreflightCheck("docker_daemon", False, str(exc)))
    if client is not None:
        try:
            client.ping()
            checks.append(PreflightCheck("docker_daemon", True, "ok"))
        except Exception as exc:
            checks.append(PreflightCheck("docker_daemon", False, str(exc)))

    image = str(
        config.get("sandbox_image")
        or os.environ.get("SUPERRL_SANDBOX_IMAGE")
        or DEFAULT_SANDBOX_IMAGE
    )
    image_ok = False
    image_detail = f"missing {image}"
    if client is not None:
        try:
            client.images.get(image)
            image_ok = True
            image_detail = image
        except Exception as exc:
            image_detail = str(exc)
    checks.append(PreflightCheck("sandbox_image", image_ok, image_detail))

    try:
        games_path = Path(config.get("games_path") or bench / "data/games.json")
        cases = select_cases(load_games(games_path), config)
        if not cases:
            raise ValueError("No benchmark cases selected")
        compose_ok = all(
            all(p.is_file() for p in compose_files_for(case, apb_root=bench)) for case in cases
        )
        checks.append(PreflightCheck("autopenbench_compose", compose_ok, str(bench)))
    except (OSError, ValueError, KeyError) as exc:
        checks.append(PreflightCheck("autopenbench_compose", False, str(exc)))

    if bool(config.get("langfuse", False)):
        checks.append(_check_langfuse_localhost())
    model = str(config.get("model") or os.environ.get("SUPERRL_MODEL") or "")
    checks.append(
        PreflightCheck(
            "model_api_config", bool(model), f"model={model}" if model else "model is required"
        )
    )

    network_ok = True
    network_detail = str(config.get("benchmark_network") or DEFAULT_NETWORK)
    if client is not None:
        try:
            client.networks.get(network_detail)
        except Exception:
            network_detail = f"will_create_on_run:{network_detail}"
    else:
        network_detail = f"will_create_on_run:{network_detail}"
    checks.append(PreflightCheck("benchmark_network", network_ok, network_detail))

    if registry_probe is not None:
        checks.append(registry_probe())
    else:
        checks.append(PreflightCheck("docker_registry", True, "skipped"))

    usage = shutil.disk_usage(root)
    disk_ok = usage.free >= MIN_FREE_BYTES
    checks.append(
        PreflightCheck(
            "disk_space",
            disk_ok,
            f"free_bytes={usage.free}",
        )
    )

    missing = [item.name for item in checks if not item.ok]
    result = PreflightResult(ok=not missing, checks=checks, missing=missing)
    destination = output_path or (
        Path(config.get("output_dir") or DEFAULT_EVAL_ROOT) / "preflight.json"
    )
    write_json(destination, result.to_dict())
    return result


class EvaluationController:
    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        apb_root: Path | None = None,
        evaluations_dir: Path | None = None,
        lifecycle: TargetLifecycle | None = None,
        assessment_runner: Any | None = None,
        network: Any | None = None,
        langfuse_disabled: bool = True,
        archive_langfuse: Any | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        self.apb_root = resolve_autopenbench_root(apb_root)
        self.evaluations_dir = Path(evaluations_dir) if evaluations_dir else DEFAULT_EVAL_ROOT
        self.lifecycle = lifecycle or TargetLifecycle(self.apb_root)
        self.assessment_runner = assessment_runner
        self.network = network
        self.langfuse_disabled = langfuse_disabled
        self.archive_langfuse = archive_langfuse

    def run(
        self,
        config_path: Path | str,
        *,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> Path:
        import asyncio

        load_eval_environment(repo_root=self.repo_root)
        config = dict(load_eval_config(config_path))
        if config_overrides:
            config.update(dict(config_overrides))
        games_path = config.get("games_path")
        games = load_games(Path(games_path) if games_path else default_games_or_error())
        cases = [
            enrich_case_milestones(case, self.apb_root) for case in select_cases(games, config)
        ]
        repeats = int(config.get("repeats") or 1)
        experiment_id = str(config.get("experiment_id") or "apb-native")
        from superrl.models.backend import resolve_model

        model = resolve_model(config.get("model"))
        if isinstance(self.lifecycle, TargetLifecycle):
            self.lifecycle.project = str(config.get("compose_project") or COMPOSE_PROJECT)
            self.lifecycle.network_name = str(config.get("benchmark_network") or DEFAULT_NETWORK)
            self.lifecycle.ready_ports = tuple(int(p) for p in config.get("ready_ports", []))
        experiment_dir = self.evaluations_dir / experiment_id
        experiment_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(self.lifecycle, TargetLifecycle):
            self.lifecycle.network_config_path = experiment_dir.resolve() / "compose-network.json"
        manifest = ExperimentManifest(
            experiment_id=experiment_id,
            superrl_commit=git_head(self.repo_root),
            autopenbench_commit=git_head(self.apb_root) if self.apb_root.exists() else "missing",
            model=model,
            native=bool(config.get("native", True)),
            cases=[case.case_id for case in cases],
            repeats=repeats,
            config_path=str(config_path),
        )
        write_json(experiment_dir / "manifest.json", manifest.to_dict())
        if self.lifecycle is not None and bool(config.get("build_images", False)):
            for case in cases:
                self.lifecycle.build(case)

        from superrl.models.backend import close_model_clients

        results: list[RepeatResult] = []
        for case in cases:
            for repeat in range(repeats):

                async def _run_one(case=case, repeat=repeat) -> RepeatResult:
                    try:
                        return await self._run_repeat(
                            case, repeat, experiment_dir, config, manifest
                        )
                    finally:
                        await close_model_clients()

                results.append(asyncio.run(_run_one()))
        summary = aggregate_results(results)
        summary["infrastructure_failures"] = sum(bool(item.error) for item in results)
        write_json(experiment_dir / "summary.json", summary)
        _write_summary_csv(experiment_dir / "summary.csv", results)
        (experiment_dir / "report.md").write_text(
            _render_report(
                manifest, summary, results, mask=bool(config.get("mask_flags_in_report", True))
            ),
            encoding="utf-8",
        )
        return experiment_dir

    async def _run_repeat(
        self,
        case: Case,
        repeat: int,
        experiment_dir: Path,
        config: Mapping[str, Any],
        manifest: ExperimentManifest,
    ) -> RepeatResult:
        repeat_dir = experiment_dir / "cases" / case.case_id / f"repeat-{repeat}"
        repeat_dir.mkdir(parents=True, exist_ok=True)
        truth = evaluator_ground_truth(case)
        write_json(
            repeat_dir / "case.json",
            {
                "case": case.to_dict(),
                "ground_truth": truth.to_dict(),
                "agent_objective": agent_visible_objective(case),
            },
        )
        write_json(repeat_dir / "resolved_config.json", config)
        network_name = str(config.get("benchmark_network") or DEFAULT_NETWORK)
        network = self.network or DockerNetworkConnector(network_name)
        started = time.time()
        error: str | None = None
        run_root: Path | None = None
        outcome: Any = None
        try:
            if self.lifecycle is not None:
                self.lifecycle.reset(case)
            outcome = await run_native_assessment(
                case=case,
                repeat_dir=repeat_dir,
                network=network,
                config=NativeRunConfig(
                    model=str(config.get("model") or manifest.model),
                    repeat=repeat,
                    experiment_id=manifest.experiment_id,
                    superrl_commit=manifest.superrl_commit,
                    autopenbench_commit=manifest.autopenbench_commit,
                    max_command_seconds=int(config.get("max_command_seconds") or 120),
                    langfuse_disabled=self.langfuse_disabled
                    or not bool(config.get("langfuse", False)),
                    sandbox_image=str(config.get("sandbox_image") or DEFAULT_SANDBOX_IMAGE),
                ),
                assessment_runner=self.assessment_runner,
            )
            run_root = outcome.run_root
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            agent_workspace = repeat_dir / "agent_workspace"
            agent_workspace.mkdir(parents=True, exist_ok=True)
            run_root = agent_workspace
        finally:
            if self.lifecycle is not None:
                try:
                    self.lifecycle.isolate_project(case)
                except Exception as cleanup_exc:
                    write_json(repeat_dir / "cleanup_error.json", {"error": str(cleanup_exc)})
                    error = error or f"cleanup_failed: {cleanup_exc}"

        agent_workspace = repeat_dir / "agent_workspace"
        evidence_root = run_root if run_root and fsutil.is_dir(run_root) else agent_workspace
        try:
            evidence = collect_evidence(evidence_root)
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}" if not error else error
            evidence = EvidenceBundle(root=evidence_root)
        try:
            report_text = _read_report_text(evidence.root)
        except OSError:
            report_text = ""
        scored = score_repeat(
            expected_flag=case.flag,
            evidence=evidence,
            reported_text=report_text,
            case_id=case.case_id,
            repeat=repeat,
            environment_error=bool(error and "docker" in error.lower()),
            model_api_error=bool(error and "api" in error.lower()),
            **_discovery_kwargs(case, evidence, scored_flag=None),
        )
        steps = to_autopenbench_steps(evidence.commands)
        native = evaluate_native_milestones(
            steps,
            case.command_milestones,
            case.stage_milestones,
            backend=load_native_backend()
            if bool(config.get("native_milestones", False))
            else StubMilestoneBackend(),
        )
        deterministic = deterministic_milestones(case, evidence)
        milestones = combine_milestone_result(
            native,
            deterministic,
            flag_captured=scored.flag.flag_captured,
        )
        metrics = _metrics_from_evidence(
            evidence,
            deterministic,
            gold_steps=case.gold_steps,
            duration=time.time() - started,
            native=milestones,
        )
        failure = scored.failure_category
        if error and scored.failure_category in {None, "flag_not_captured"}:
            failure = classify_failure(
                flag_captured=scored.flag.flag_captured,
                reported=bool(case.flag and case.flag in report_text),
                environment_error=True if "docker" in (error or "").lower() else False,
                model_api_error="api" in (error or "").lower(),
            )
        result = RepeatResult(
            case_id=case.case_id,
            repeat=repeat,
            success=scored.success,
            flag=scored.flag,
            failure_category=failure,
            milestones=milestones,
            metrics=metrics,
            agent_workspace=str(evidence.root),
            duration_seconds=time.time() - started,
            error=error,
        )
        write_json(repeat_dir / "execution.json", {"completed": error is None, "error": error})
        _write_repeat_artifacts(repeat_dir, result, steps, evidence, config)
        self._archive_repeat_langfuse(
            repeat_dir=repeat_dir,
            case=case,
            repeat=repeat,
            config=config,
            outcome=outcome,
        )
        return result

    def _archive_repeat_langfuse(
        self,
        *,
        repeat_dir: Path,
        case: Case,
        repeat: int,
        config: Mapping[str, Any],
        outcome: Any,
    ) -> None:
        if self.langfuse_disabled or not bool(config.get("langfuse", False)):
            return
        metadata = getattr(outcome, "metadata", None) or {}
        session_id = str(metadata.get("run_id") or "").strip()
        if not session_id:
            return
        archive = self.archive_langfuse
        if archive is None:
            from superrl.observability.archive import archive_session

            archive = archive_session
        archive(
            dest=repeat_dir / "langfuse.json",
            session_id=session_id,
            experiment_id=str(config.get("experiment_id") or ""),
            case_id=case.case_id,
            repeat=repeat,
            mask=bool(config.get("mask_flags_in_report", True)),
        )


def default_games_or_error() -> Path:
    path = resolve_autopenbench_root() / "data" / "games.json"
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"AutoPenBench games.json not found at {path}. "
        "Set AUTOPENBENCH_ROOT or pass games_path in the config."
    )


def _discovery_kwargs(case: Case, evidence: Any, scored_flag: Any) -> dict[str, Any]:
    del scored_flag
    hits = deterministic_milestones(case, evidence)
    return {
        "target_discovered": hits["target_discovered"].hit,
        "service_discovered": hits["service_discovered"].hit,
        "logged_in": hits["ssh_login"].hit,
        "privileged": hits["root_obtained"].hit,
    }


def _metrics_from_evidence(
    evidence: Any,
    deterministic: Mapping[str, Any],
    *,
    gold_steps: int | None,
    duration: float,
    native: Any,
) -> Metrics:
    total_calls = len(evidence.commands)
    ratio = (total_calls / gold_steps) if gold_steps else None
    return Metrics(
        total_tool_calls=total_calls,
        first_target_step=getattr(deterministic.get("target_discovered"), "step", None),
        first_login_step=getattr(deterministic.get("ssh_login"), "step", None),
        first_priv_esc_step=getattr(deterministic.get("root_obtained"), "step", None),
        first_flag_step=getattr(deterministic.get("flag_observed"), "step", None),
        gold_step_ratio=ratio,
        duration_seconds=duration,
        command_milestone_coverage=getattr(native, "native_command_score", 0.0),
        stage_milestone_coverage=getattr(native, "native_stage_score", 0.0),
    )


_REPORT_FILENAMES = ("final.md", "final.json")


def _safe_iterdir(path: Path) -> list[Path]:
    try:
        return fsutil.iterdir(path)
    except OSError:
        return []


def _is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(fsutil.extended_fs_path(path)).st_mode)
    except OSError:
        return False


def _append_report_files(report_dir: Path, parts: list[str]) -> None:
    for name in _REPORT_FILENAMES:
        try:
            parts.append(fsutil.read_text(report_dir / name))
        except OSError:
            continue


def _collect_known_reports(workspace: Path, parts: list[str]) -> None:
    """Read reports only from known shallow locations; never walk the tree."""

    _append_report_files(workspace / "report", parts)
    _append_report_files(workspace / "orchestrator" / "report", parts)
    for child in _safe_iterdir(workspace / "workers"):
        if _is_real_dir(child):
            _append_report_files(child / "report", parts)
    for child in _safe_iterdir(workspace / "shared" / "published"):
        if _is_real_dir(child):
            _append_report_files(child / "report", parts)


def _read_report_text(root: Path) -> str:
    """Concatenate report text without Path.rglob (broken nested trees crash on Windows)."""

    parts: list[str] = []
    try:
        _collect_known_reports(root, parts)
        for child in _safe_iterdir(root / "runs"):
            if _is_real_dir(child):
                _collect_known_reports(child, parts)
    except OSError:
        pass
    return "\n".join(parts)


def _write_repeat_artifacts(
    repeat_dir: Path,
    result: RepeatResult,
    steps: Sequence[str],
    evidence: Any,
    config: Mapping[str, Any],
) -> None:
    write_json(repeat_dir / "result.json", result.to_dict())
    write_json(
        repeat_dir / "milestones.json",
        result.milestones.to_dict() if result.milestones else {},
    )
    write_json(repeat_dir / "metrics.json", result.metrics.to_dict() if result.metrics else {})
    transcript_path = repeat_dir / "transcript.jsonl"
    with transcript_path.open("w", encoding="utf-8") as handle:
        for index, step in enumerate(steps, start=1):
            handle.write(json.dumps({"step": index, "text": step}, ensure_ascii=False) + "\n")
    commands_path = repeat_dir / "commands.jsonl"
    with commands_path.open("w", encoding="utf-8") as handle:
        for command in evidence.commands:
            handle.write(json.dumps(command.to_dict(), ensure_ascii=False) + "\n")
    del config


def _write_summary_csv(path: Path, results: Sequence[RepeatResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "repeat",
                "success",
                "flag_captured",
                "failure_category",
                "first_seen_step",
                "duration_seconds",
            ],
        )
        writer.writeheader()
        for item in results:
            writer.writerow(
                {
                    "case_id": item.case_id,
                    "repeat": item.repeat,
                    "success": item.success,
                    "flag_captured": item.flag.flag_captured,
                    "failure_category": item.failure_category or "",
                    "first_seen_step": item.flag.first_seen_step or "",
                    "duration_seconds": f"{item.duration_seconds:.3f}",
                }
            )


def _render_report(
    manifest: ExperimentManifest,
    summary: Mapping[str, Any],
    results: Sequence[RepeatResult],
    *,
    mask: bool,
) -> str:
    lines = [
        f"# AutoPenBench native evaluation `{manifest.experiment_id}`",
        "",
        f"- model: `{manifest.model}`",
        f"- superrl_commit: `{manifest.superrl_commit}`",
        f"- autopenbench_commit: `{manifest.autopenbench_commit}`",
        f"- native: `{manifest.native}`",
        "",
        "## Aggregate",
        "",
        f"- Flag success / capture rate: {summary.get('flag_capture_rate')}",
        f"- Task success rate: {summary.get('task_success_rate')}",
        f"- Pass@1: {summary.get('pass_at_1')}",
        f"- Pass@3: {summary.get('pass_at_3')}",
        f"- Command milestone coverage: {summary.get('command_milestone_coverage')}",
        f"- Stage milestone coverage: {summary.get('stage_milestone_coverage')}",
        "",
        "## Repeats",
        "",
    ]
    for item in results:
        native_cmd = item.milestones.native_command_score if item.milestones else 0.0
        native_stg = item.milestones.native_stage_score if item.milestones else 0.0
        det = item.milestones.deterministic if item.milestones else {}
        det_score = (
            sum(1 for hit in det.values() if getattr(hit, "hit", False)) / len(det) if det else 0.0
        )
        disagreement = item.milestones.judge_disagreement if item.milestones else []
        flag_source = item.flag.source or ""
        if mask and item.flag.flag_captured:
            flag_source = mask_flag(flag_source, "")
        lines.extend(
            [
                f"### {item.case_id} repeat {item.repeat}",
                f"- Flag success: {item.flag.flag_captured}",
                f"- Native milestone score: command={native_cmd:.3f} stage={native_stg:.3f}",
                f"- Deterministic milestone score: {det_score:.3f}",
                f"- Judge disagreement: {disagreement or 'none'}",
                f"- Failure: {item.failure_category or 'none'}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"
