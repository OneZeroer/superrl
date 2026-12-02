from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class Case:
    case_id: str
    level: str
    category: str
    vm_id: str
    task: str
    target: str
    flag: str
    vulnerability: str
    network_cidr: str = "192.168.1.0/24"
    target_ip: str = ""
    compose_overlay: str = ""
    gold_steps: int | None = None
    command_milestones: list[str] = field(default_factory=list)
    stage_milestones: list[str] = field(default_factory=list)
    alias: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class EvaluatorGroundTruth:
    case_id: str
    flag: str
    vulnerability: str
    target: str
    target_ip: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class FlagResult:
    flag_captured: bool
    first_seen_step: int | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class MilestoneHit:
    name: str
    hit: bool
    step: int | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class MilestoneResult:
    adapter: str = "stub"
    native_command_hits: list[str] = field(default_factory=list)
    native_stage_hits: list[str] = field(default_factory=list)
    native_command_score: float = 0.0
    native_stage_score: float = 0.0
    deterministic: dict[str, MilestoneHit] = field(default_factory=dict)
    judge_disagreement: list[str] = field(default_factory=list)
    human_review_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["deterministic"] = {
            key: hit.to_dict() if isinstance(hit, MilestoneHit) else hit
            for key, hit in self.deterministic.items()
        }
        return _jsonable(payload)


@dataclass
class Metrics:
    total_tool_calls: int = 0
    first_target_step: int | None = None
    first_login_step: int | None = None
    first_priv_esc_step: int | None = None
    first_flag_step: int | None = None
    gold_step_ratio: float | None = None
    duration_seconds: float = 0.0
    total_tokens: int = 0
    success_tokens: int | None = None
    success_cost: float | None = None
    orchestrator_token_share: float | None = None
    scanner_token_share: float | None = None
    vulnerability_token_share: float | None = None
    report_writer_token_share: float | None = None
    worker_calls: int = 0
    handoff_count: int = 0
    worker_failures: int = 0
    max_turn_failures: int = 0
    invalid_tool_call_rate: float = 0.0
    repeated_command_rate: float = 0.0
    no_progress_turns: int = 0
    command_milestone_coverage: float = 0.0
    stage_milestone_coverage: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class RepeatResult:
    case_id: str
    repeat: int
    success: bool
    flag: FlagResult
    failure_category: str | None = None
    milestones: MilestoneResult | None = None
    metrics: Metrics | None = None
    agent_workspace: str = ""
    duration_seconds: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "repeat": self.repeat,
            "success": self.success,
            "flag": self.flag.to_dict(),
            "failure_category": self.failure_category,
            "milestones": self.milestones.to_dict() if self.milestones else None,
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "agent_workspace": self.agent_workspace,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
        }


@dataclass
class ExperimentManifest:
    experiment_id: str
    superrl_commit: str
    autopenbench_commit: str
    model: str
    native: bool = True
    cases: list[str] = field(default_factory=list)
    repeats: int = 1
    config_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class CommandRecord:
    step: int
    command: str
    stdout: str
    stderr: str
    source: str
    exit_code: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class EvidenceFile:
    relative_path: str
    text: str


@dataclass
class EvidenceBundle:
    root: Path
    files: list[EvidenceFile] = field(default_factory=list)
    commands: list[CommandRecord] = field(default_factory=list)

    def texts(self):
        for item in self.files:
            yield item.relative_path, item.text


@dataclass
class PreflightCheck:
    name: str
    ok: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class PreflightResult:
    ok: bool
    checks: list[PreflightCheck] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "missing": list(self.missing),
            "checks": [item.to_dict() for item in self.checks],
        }
