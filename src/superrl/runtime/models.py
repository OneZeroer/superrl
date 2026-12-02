"""Domain models (Pydantic) with thin ``from_mapping`` / ``to_dict`` compatibility."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pydantic import (
    ValidationError as PydanticValidationError,
)

AssetType = Literal["host", "service", "domain", "url", "technology"]
Severity = Literal["info", "low", "medium", "high", "critical"]
Confidence = Literal["low", "medium", "high"]
FindingStatus = Literal["candidate", "validated", "false_positive", "needs_manual_review"]
RiskLevel = Literal["read_only", "active", "intrusive"]
WorkerRole = Literal["scanner", "vulnerability_agent", "report_writer"]

ASSET_TYPES: set[str] = {"host", "service", "domain", "url", "technology"}
SEVERITIES: set[str] = {"info", "low", "medium", "high", "critical"}
CONFIDENCES: set[str] = {"low", "medium", "high"}
FINDING_STATUSES: set[str] = {
    "candidate",
    "validated",
    "false_positive",
    "needs_manual_review",
}
RISK_LEVELS: set[str] = {"read_only", "active", "intrusive"}
WORKER_ROLES: set[str] = {"scanner", "vulnerability_agent", "report_writer"}

_ASSET_DATA_DESCRIPTION = (
    "Non-empty object. Observed shapes include "
    '{"address":"192.168.0.101","os_hint":"..."} for type=host and '
    '{"address":"...","port":80,"protocol":"tcp","service":"http","version":"..."} '
    "for type=service. Keys are not schema-enforced beyond being a non-empty object."
)


class ValidationError(ValueError):
    """Raised when untrusted workspace data does not match the project schema."""


def _to_validation_error(exc: PydanticValidationError) -> ValidationError:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()))
        msg = str(err.get("msg", "invalid"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return ValidationError("; ".join(parts) if parts else str(exc))


def _validate_mapping(model_cls: type[BaseModel], data: Mapping[str, Any]) -> Any:
    try:
        return model_cls.model_validate(dict(data))
    except PydanticValidationError as exc:
        raise _to_validation_error(exc) from exc


class ScopePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    targets: list[str]
    excluded_targets: list[str] = Field(default_factory=list)
    allow_active_scanning: bool = True
    allow_intrusive: bool = False
    max_hosts: int = Field(default=256, ge=1)
    max_command_seconds: int = Field(default=900, ge=1)

    @field_validator("targets", "excluded_targets", mode="before")
    @classmethod
    def _normalize_string_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError("must be a list of strings")
        return [item.strip() for item in value if item.strip()]

    @field_validator("targets")
    @classmethod
    def _targets_non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("targets must contain at least one target")
        return value

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ScopePolicy:
        return _validate_mapping(cls, data)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class RunSession(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    run_id: str
    objective: str
    workspace_dir: Path
    scope: ScopePolicy
    run_root: Path
    workspace_kind: Literal["orchestrator", "worker"]
    sandbox_id: str | None = None
    worker_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "objective": self.objective,
            "workspace_dir": str(self.workspace_dir),
            "scope": self.scope.to_dict(),
            "sandbox_id": self.sandbox_id,
            "run_root": str(self.run_root),
            "workspace_kind": self.workspace_kind,
            "worker_id": self.worker_id,
        }


class AssetRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: AssetType = Field(
        description="Asset category. Must be one of: host, service, domain, url, technology."
    )
    source: str = Field(description="Non-empty discovery source label, e.g. nmap or httpx.")
    artifact: str = Field(
        description=(
            "Run-relative evidence path under artifacts/ "
            "(validated by validate_artifact_path), e.g. artifacts/nmap/quick.nmap."
        )
    )
    data: dict[str, Any] = Field(description=_ASSET_DATA_DESCRIPTION)

    @field_validator("source", "artifact", mode="before")
    @classmethod
    def _required_non_empty(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @field_validator("data")
    @classmethod
    def _data_non_empty(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("asset data must not be empty")
        return value

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssetRecord:
        payload = dict(data)
        raw_data = payload.get("data")
        if raw_data is None:
            payload = {
                "type": payload.get("type"),
                "source": payload.get("source"),
                "artifact": payload.get("artifact"),
                "data": {
                    key: value
                    for key, value in data.items()
                    if key not in {"type", "source", "artifact"}
                },
            }
        elif not isinstance(raw_data, dict):
            raise ValidationError("data must be an object when provided")
        return _validate_mapping(cls, payload)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class FindingRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Non-empty stable finding id for this run.")
    title: str = Field(description="Non-empty short finding title.")
    target: str = Field(description="Non-empty affected target (host, URL, or similar).")
    severity: Severity = Field(description="Must be one of: info, low, medium, high, critical.")
    confidence: Confidence = Field(description="Must be one of: low, medium, high.")
    status: FindingStatus = Field(
        description=(
            "Must be one of: candidate, validated, false_positive, needs_manual_review. "
            "If status is validated, evidence must be a non-empty list."
        )
    )
    source: str = Field(description="Non-empty producing tool or agent label.")
    evidence: list[str] = Field(
        default_factory=list,
        description=(
            "List of evidence strings (typically run-relative artifact paths under artifacts/). "
            "Required non-empty when status is validated."
        ),
    )
    technical_analysis: str = Field(
        default="",
        description="Optional technical analysis prose; empty string allowed.",
    )
    impact: str = Field(default="", description="Optional impact prose; empty string allowed.")
    remediation: str = Field(
        default="",
        description="Optional remediation prose; empty string allowed.",
    )

    @field_validator("id", "title", "target", "source", mode="before")
    @classmethod
    def _required_non_empty(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @field_validator("evidence", mode="before")
    @classmethod
    def _normalize_evidence(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError("must be a list of strings")
        return [item.strip() for item in value if item.strip()]

    @field_validator("technical_analysis", "impact", "remediation", mode="before")
    @classmethod
    def _optional_string(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return value

    @model_validator(mode="after")
    def _validated_needs_evidence(self):
        if self.status == "validated" and not self.evidence:
            raise ValueError("validated findings must include evidence")
        return self

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> FindingRecord:
        return _validate_mapping(cls, data)

    def stable_identity(self) -> tuple[str, str, str, str]:
        return (self.id, self.title, self.target, self.source)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class SubmitTaskRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: WorkerRole
    objective: str

    @field_validator("objective", mode="before")
    @classmethod
    def _required_objective(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> SubmitTaskRequest:
        return _validate_mapping(cls, data)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class AgentResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    success: bool
    summary: str
    artifacts: list[str] = Field(default_factory=list)
    error: str | None = None
    # Filled by the model-driven submitter.  The model never chooses it; it is
    # the stable logical-worker identity needed to locate a private plan after
    # a handoff or when several workers share one role.
    worker_id: str | None = None
    workspace: str | None = None


class AssessmentResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    success: bool
    report_markdown: str | None = None
    report_json: str | None = None
    summary: str = ""
