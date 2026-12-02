from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from superrl.runtime import fsutil
from superrl.runtime.models import AgentResult, AssetType, RiskLevel, RunSession, ValidationError
from superrl.runtime.workspace import (
    append_assets,
    append_jsonl,
    ensure_run_root,
    ensure_run_workspace,
    latest_findings,
    log_run,
    read_json,
    read_jsonl,
    safe_run_relative_path,
    safe_run_root_relative_path,
    write_json,
)
from superrl.sandbox.manager import SandboxCommandResult, SupportsExec
from superrl.tools import finish_task, validate_command_policy

EvidenceDetail = Literal["summary", "raw"]

ENGINEERING_PREVIEW_CHARS = 1_200
LLM_SUMMARY_THRESHOLD_CHARS = 200
MAX_RAW_READ_CHARS = 8_000
MAX_LINE_CHARS = 500
MAX_REPEAT_LINES = 3

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HOST_PATH_PATTERNS = (
    re.compile(r"(^|\s)/home/"),
    re.compile(r"(^|\s)/mnt/[A-Za-z]/"),
    re.compile(r"(^|\s)[A-Za-z]:\\"),
    re.compile(r"(^|\s)\\\\"),
)


@dataclass(frozen=True)
class ScannerProfile:
    mode: str = "light"
    allowed_tools: tuple[str, ...] = ("nmap", "httpx", "katana", "curl")
    max_commands: int = 6
    max_seconds_per_command: int = 90
    max_stdout_preview_chars: int = ENGINEERING_PREVIEW_CHARS
    nmap_default_top_ports: int = 100
    nmap_allow_full_port_scan: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "allowed_tools": list(self.allowed_tools),
            "default_probe_budget": {
                "max_commands": self.max_commands,
                "max_seconds_per_command": self.max_seconds_per_command,
                "max_stdout_preview_chars": self.max_stdout_preview_chars,
            },
            "nmap": {
                "default_top_ports": self.nmap_default_top_ports,
                "allow_full_port_scan": self.nmap_allow_full_port_scan,
                "default_flags": ["-Pn", "-sT"],
            },
            "httpx": {
                "enabled": True,
                "follow_redirects": True,
                "tech_detect": True,
            },
            "evidence": {
                "default_detail": "summary",
                "raw_requires_explicit_read": True,
                "llm_summary_threshold_chars": LLM_SUMMARY_THRESHOLD_CHARS,
            },
        }


DEFAULT_SCANNER_PROFILE = ScannerProfile()


def _now_id(prefix: str) -> str:
    # Keep generated directory names short: nested eval workspaces on Windows
    # already sit near MAX_PATH before artifacts/scanner/<id>/summary.json.
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _evidence_root(run_dir: Path) -> Path:
    resolved = ensure_run_workspace(run_dir)
    root = resolved / "artifacts" / "evidence"
    fsutil.mkdir(root, parents=True, exist_ok=True)
    index = root / "index.jsonl"
    if not fsutil.exists(index):
        fsutil.write_text(index, "")
    return root


def _relative(run_dir: Path, path: Path) -> str:
    return path.relative_to(ensure_run_workspace(run_dir)).as_posix()


def _strip_control(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ANSI_RE.sub("", text)
    return _CONTROL_RE.sub("", text)


def _fold_repeated_lines(lines: list[str]) -> list[str]:
    folded: list[str] = []
    previous: str | None = None
    count = 0
    for line in lines:
        if line == previous:
            count += 1
            if count <= MAX_REPEAT_LINES:
                folded.append(line)
            elif count == MAX_REPEAT_LINES + 1:
                folded.append(f"[repeated line folded: {line[:80]!r}]")
            continue
        previous = line
        count = 1
        folded.append(line)
    return folded


def _truncate_line(line: str) -> str:
    if len(line) <= MAX_LINE_CHARS:
        return line
    return f"{line[:MAX_LINE_CHARS]} [line truncated: {len(line)} chars]"


def _head_tail_preview(text: str, *, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = max(1, (limit - 80) // 2)
    omitted = len(text) - (half * 2)
    return f"{text[:half]}\n[... {omitted} chars omitted ...]\n{text[-half:]}"


def engineering_compact_output(
    stdout: str,
    stderr: str,
    *,
    preview_chars: int = ENGINEERING_PREVIEW_CHARS,
) -> dict[str, Any]:
    normalized_stdout = _strip_control(stdout)
    normalized_stderr = _strip_control(stderr)

    def compact_one(text: str) -> dict[str, Any]:
        raw_lines = text.splitlines()
        folded_lines = [_truncate_line(line) for line in _fold_repeated_lines(raw_lines)]
        folded = "\n".join(folded_lines)
        return {
            "chars": len(text),
            "lines": len(raw_lines),
            "normalized_chars": len(folded),
            "normalized_lines": len(folded_lines),
            "preview": _head_tail_preview(folded, limit=preview_chars),
            "truncated": len(folded) > preview_chars,
            "repeated_lines_folded": any(
                line.startswith("[repeated line folded:") for line in folded_lines
            ),
        }

    stdout_compact = compact_one(normalized_stdout)
    stderr_compact = compact_one(normalized_stderr)
    preview = "\n".join(
        part
        for part in (
            stdout_compact["preview"],
            f"[stderr]\n{stderr_compact['preview']}" if stderr_compact["preview"] else "",
        )
        if part
    )
    return {
        "stdout": stdout_compact,
        "stderr": stderr_compact,
        "combined_preview": preview,
        "combined_preview_chars": len(preview),
        "needs_llm_summary": len(preview) > LLM_SUMMARY_THRESHOLD_CHARS,
    }


def _command_kind(command: str) -> str:
    first = command.strip().split(maxsplit=1)[0] if command.strip() else "command"
    return first.rsplit("/", 1)[-1]


def _summarize_probe(
    *,
    command: str,
    intent: str,
    exit_code: int,
    engineering: dict[str, Any],
) -> tuple[str, list[str], list[str]]:
    preview = str(engineering.get("combined_preview") or "")
    lower = preview.lower()
    kind = _command_kind(command)
    facts: list[str] = []
    warnings: list[str] = []
    if exit_code != 0:
        warnings.append(f"{kind} exited with code {exit_code}")
    if "host is up" in lower:
        facts.append("target host is up")
    if "all " in lower and " scanned ports " in lower and "closed" in lower:
        facts.append("scanned ports are closed")
    if re.search(r"\b\d+/tcp\s+open\b", preview):
        facts.append("one or more tcp ports are open")
    if "0 hosts up" in lower or "host seems down" in lower:
        facts.append("target host did not respond as up")
    if not facts and preview.strip():
        facts.append(preview.strip().splitlines()[0][:160])
    if not facts:
        facts.append("command produced no stdout facts")

    if exit_code == 0:
        summary = f"{kind} completed for {intent}: " + "; ".join(facts[:3])
    else:
        summary = f"{kind} failed for {intent}: " + "; ".join([*warnings, *facts][:3])
    if engineering.get("needs_llm_summary"):
        warnings.append(
            "engineering preview exceeds semantic threshold; LLM summary hook is recommended"
        )
    return summary[:600], facts, warnings


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


async def _llm_summarize_probe(
    *,
    command: str,
    intent: str,
    exit_code: int,
    engineering: dict[str, Any],
) -> tuple[str, list[str], list[str]] | None:
    if not _env_bool("SUPERRL_ENABLE_EVIDENCE_LLM_SUMMARY", False):
        return None
    model = os.getenv("SUPERRL_EVIDENCE_SUMMARIZER_MODEL") or os.getenv("SUPERRL_MODEL")
    api_key = os.getenv("OPENAI_API_KEY")
    if not model or not api_key:
        return None
    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        prompt = {
            "command": command,
            "intent": intent,
            "exit_code": exit_code,
            "engineering_preview": engineering.get("combined_preview", ""),
        }
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize security scanner command output as compact JSON. "
                        "Return only an object with summary, facts, warnings."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=0,
        )
        content = response.choices[0].message.content or ""
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return None
        summary = str(parsed.get("summary") or "").strip()
        facts = [str(item).strip() for item in parsed.get("facts") or [] if str(item).strip()]
        warnings = [str(item).strip() for item in parsed.get("warnings") or [] if str(item).strip()]
        if not summary:
            return None
        return summary[:600], facts[:12], warnings[:12]
    except Exception:  # noqa: BLE001 - summarization must never break probing.
        return None


def _reject_host_paths(command: str) -> None:
    for pattern in _HOST_PATH_PATTERNS:
        if pattern.search(command):
            raise ValidationError("commands may not reference host filesystem paths")


def _load_evidence_index(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(_evidence_root(run_dir) / "index.jsonl")


def _find_evidence(run_dir: Path, evidence_id: str) -> dict[str, Any]:
    for item in _load_evidence_index(run_dir):
        if item.get("id") == evidence_id:
            return item
    raise ValidationError(f"unknown evidence id: {evidence_id}")


def _shared_summary(run_root: Path) -> dict[str, Any]:
    root = ensure_run_root(run_root)
    published = root / "shared" / "published"
    workers: list[dict[str, Any]] = []
    asset_preview: list[dict[str, Any]] = []
    finding_preview: list[dict[str, Any]] = []
    for child in sorted(fsutil.iterdir(published), key=lambda item: item.name):
        if not fsutil.is_dir(child):
            continue
        manifest_path = child / "task-result.json"
        manifest = read_json(manifest_path) if fsutil.is_file(manifest_path) else {}
        assets = read_jsonl(child / "assets.jsonl")
        findings = read_jsonl(child / "findings.jsonl")
        workers.append(
            {
                "worker_id": child.name,
                "role": manifest.get("role"),
                "success": manifest.get("success"),
                "summary": manifest.get("summary"),
                "asset_count": len(assets),
                "finding_count": len(findings),
            }
        )
        asset_preview.extend(assets[-3:])
        finding_preview.extend(findings[-3:])
    return {
        "published_workers": workers,
        "worker_count": len(workers),
        "asset_count": sum(int(worker["asset_count"]) for worker in workers),
        "finding_count": sum(int(worker["finding_count"]) for worker in workers),
        "global_assets_preview": asset_preview[-8:],
        "global_findings_preview": finding_preview[-8:],
    }


def read_scan_context(
    *,
    session: RunSession,
    profile: ScannerProfile = DEFAULT_SCANNER_PROFILE,
) -> dict[str, Any]:
    from superrl.tools.scripts import list_scripts

    run_dir = ensure_run_workspace(session.workspace_dir)
    evidence = _load_evidence_index(run_dir)
    plan = fsutil.read_text(run_dir / "plan.md")
    assets = read_jsonl(run_dir / "assets.jsonl")
    findings = [record.to_dict() for record in latest_findings(run_dir).values()]
    return {
        "objective": session.objective,
        "scope": session.scope.to_dict(),
        "scanner_profile": profile.to_dict(),
        "plan_summary": {
            "empty": not plan.strip(),
            "chars": len(plan),
            "preview": " ".join(plan.split())[:500],
        },
        "evidence_summary": [
            {
                "id": item.get("id"),
                "kind": item.get("kind"),
                "summary": item.get("summary"),
                "summary_path": (
                    item.get("artifacts", {}).get("summary")
                    if isinstance(item.get("artifacts"), dict)
                    else None
                ),
                "facts": item.get("facts", [])[:5],
                "warnings": item.get("warnings", [])[:3],
            }
            for item in evidence[-8:]
        ],
        "local_assets": {"count": len(assets), "recent": assets[-5:]},
        "local_findings": {"count": len(findings), "recent": findings[-5:]},
        "scripts": list_scripts(run_dir),
        "shared_summary": _shared_summary(session.run_root),
        "suggested_next_actions": [
            "run a scoped probe if current evidence is insufficient",
            "publish semantic assets from evidence handles",
            "finish_scan when scanner evidence is sufficient",
        ],
    }


async def run_probe(
    *,
    session: RunSession,
    sandbox: SupportsExec,
    command: str,
    intent: str,
    risk: RiskLevel = "read_only",
    timeout_seconds: int | None = None,
    expected_output: str = "",
    profile: ScannerProfile = DEFAULT_SCANNER_PROFILE,
) -> dict[str, Any]:
    run_dir = ensure_run_workspace(session.workspace_dir)
    clean_command = command.strip()
    clean_intent = intent.strip()
    if not clean_command:
        raise ValidationError("command must be non-empty")
    if not clean_intent:
        raise ValidationError("intent must be non-empty")
    _reject_host_paths(clean_command)
    actual_timeout = timeout_seconds or min(
        session.scope.max_command_seconds,
        profile.max_seconds_per_command,
    )
    validate_command_policy(
        scope=session.scope,
        timeout_seconds=actual_timeout,
        risk=risk,
    )

    from superrl.agent.idle_guard import observe_command_result, precheck_command

    guard = precheck_command(run_dir, clean_command)
    blocked = guard.blocked
    if blocked:
        result = SandboxCommandResult(
            command=clean_command,
            exit_code=1,
            stdout="",
            stderr=guard.message,
        )
    else:
        result = await sandbox.exec(clean_command, timeout_seconds=actual_timeout)
        observe_command_result(
            run_dir,
            clean_command,
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.exit_code,
        )

    evidence_id = f"ev-{uuid.uuid4().hex[:8]}"
    evidence_dir = _evidence_root(run_dir) / evidence_id
    fsutil.mkdir(evidence_dir, parents=True, exist_ok=False)
    fsutil.write_text(evidence_dir / "command.txt", clean_command + "\n")
    fsutil.write_text(evidence_dir / "stdout.txt", result.stdout)
    fsutil.write_text(evidence_dir / "stderr.txt", result.stderr)

    if blocked:
        summary = guard.message
        facts: list[str] = []
        warnings = [guard.message]
        summary_source = "idle_guard"
        engineering = engineering_compact_output(
            result.stdout,
            result.stderr,
            preview_chars=profile.max_stdout_preview_chars,
        )
    else:
        engineering = engineering_compact_output(
            result.stdout,
            result.stderr,
            preview_chars=profile.max_stdout_preview_chars,
        )
        summary, facts, warnings = _summarize_probe(
            command=clean_command,
            intent=clean_intent,
            exit_code=result.exit_code,
            engineering=engineering,
        )
        summary_source = "engineering"
        if engineering["needs_llm_summary"]:
            summary_source = "engineering_llm_pending"
            llm_summary = await _llm_summarize_probe(
                command=clean_command,
                intent=clean_intent,
                exit_code=result.exit_code,
                engineering=engineering,
            )
            if llm_summary is not None:
                summary, facts, warnings = llm_summary
                summary_source = "llm"

    artifacts = {
        "command": _relative(run_dir, evidence_dir / "command.txt"),
        "stdout": _relative(run_dir, evidence_dir / "stdout.txt"),
        "stderr": _relative(run_dir, evidence_dir / "stderr.txt"),
        "engineering_summary": _relative(run_dir, evidence_dir / "engineering_summary.json"),
        "summary": _relative(run_dir, evidence_dir / "summary.json"),
    }
    engineering_payload = {
        "id": evidence_id,
        "command": clean_command,
        "intent": clean_intent,
        "risk": risk,
        "timeout_seconds": actual_timeout,
        "exit_code": result.exit_code,
        **engineering,
    }
    summary_payload = {
        "id": evidence_id,
        "kind": _command_kind(clean_command),
        "intent": clean_intent,
        "expected_output": expected_output,
        "exit_code": result.exit_code,
        "success": result.exit_code == 0,
        "blocked": blocked,
        "block_reason": guard.reason if blocked else "",
        "summary": summary,
        "facts": facts,
        "warnings": warnings,
        "summary_source": summary_source,
        "artifacts": artifacts,
    }
    write_json(evidence_dir / "engineering_summary.json", engineering_payload)
    write_json(evidence_dir / "summary.json", summary_payload)
    append_jsonl(_evidence_root(run_dir) / "index.jsonl", [summary_payload])
    log_run(
        run_dir,
        "scanner_probe_completed",
        {
            "evidence_id": evidence_id,
            "kind": summary_payload["kind"],
            "exit_code": result.exit_code,
            "summary_source": summary_source,
        },
    )
    return {
        "status": "blocked" if blocked else "completed",
        "exit_code": result.exit_code,
        "success": result.exit_code == 0,
        "blocked": blocked,
        "block_reason": guard.reason if blocked else "",
        "summary": summary,
        "facts": facts,
        "warnings": warnings,
        "evidence": evidence_id,
        "summary_path": artifacts["summary"],
        "artifacts": {"summary": artifacts["summary"]},
        "suggested_next_actions": [
            "publish_asset for discovered assets",
            "run another scoped probe if evidence is insufficient",
            "use summary_path, not the evidence directory, in update_plan.evidence_paths",
            "finish_scan when scanner work is complete",
        ],
    }


def read_evidence(
    *,
    run_dir: Path,
    evidence_id: str,
    detail: EvidenceDetail = "summary",
) -> dict[str, Any]:
    run_dir = ensure_run_workspace(run_dir)
    record = _find_evidence(run_dir, evidence_id)
    if detail == "summary":
        return {
            key: record.get(key)
            for key in (
                "id",
                "kind",
                "intent",
                "exit_code",
                "success",
                "summary",
                "facts",
                "warnings",
                "summary_source",
                "artifacts",
            )
        }
    if detail != "raw":
        raise ValidationError("detail must be summary or raw")
    artifacts = record.get("artifacts") if isinstance(record.get("artifacts"), dict) else {}
    stdout_path = safe_run_relative_path(run_dir, str(artifacts.get("stdout") or ""))
    stderr_path = safe_run_relative_path(run_dir, str(artifacts.get("stderr") or ""))
    stdout = fsutil.read_text(stdout_path)
    stderr = fsutil.read_text(stderr_path)
    return {
        "id": evidence_id,
        "detail": "raw",
        "stdout": _head_tail_preview(stdout, limit=MAX_RAW_READ_CHARS),
        "stderr": _head_tail_preview(stderr, limit=MAX_RAW_READ_CHARS),
        "stdout_truncated": len(stdout) > MAX_RAW_READ_CHARS,
        "stderr_truncated": len(stderr) > MAX_RAW_READ_CHARS,
    }


def publish_asset(
    *,
    run_dir: Path,
    asset_type: AssetType,
    source: str,
    data: dict[str, Any],
    evidence: list[str],
) -> dict[str, Any]:
    run_dir = ensure_run_workspace(run_dir)
    clean_evidence = [item.strip() for item in evidence if item.strip()]
    if not clean_evidence:
        raise ValidationError("publish_asset requires at least one evidence id")
    records: list[dict[str, Any]] = []
    artifact = ""
    for evidence_id in clean_evidence:
        item = _find_evidence(run_dir, evidence_id)
        artifacts = item.get("artifacts") if isinstance(item.get("artifacts"), dict) else {}
        artifact = str(artifacts.get("summary") or "")
        if not artifact:
            raise ValidationError(f"evidence {evidence_id} has no summary artifact")
        break
    records.append(
        {
            "type": asset_type,
            "source": source,
            "artifact": artifact,
            "data": data,
        }
    )
    appended = append_assets(run_dir, records)
    return {
        "published": True,
        "asset": appended[0].to_dict(),
        "evidence": clean_evidence,
    }


def finish_scan(
    *,
    run_dir: Path,
    result: str,
    summary: str,
    evidence: list[str],
    success: bool = True,
) -> AgentResult:
    run_dir = ensure_run_workspace(run_dir)
    clean_evidence = [item.strip() for item in evidence if item.strip()]
    artifacts: list[str] = []
    for evidence_id in clean_evidence:
        item = _find_evidence(run_dir, evidence_id)
        item_artifacts = item.get("artifacts") if isinstance(item.get("artifacts"), dict) else {}
        summary_path = str(item_artifacts.get("summary") or "")
        if summary_path:
            artifacts.append(summary_path)
    scanner_dir = run_dir / "artifacts" / "scanner" / _now_id("ss")
    fsutil.mkdir(scanner_dir, parents=True, exist_ok=False)
    summary_rel = _relative(run_dir, scanner_dir / "summary.json")
    write_json(
        scanner_dir / "summary.json",
        {
            "result": result,
            "summary": summary,
            "success": success,
            "evidence": clean_evidence,
            "evidence_artifacts": artifacts,
            "asset_count": len(read_jsonl(run_dir / "assets.jsonl")),
        },
    )
    final_artifacts = [summary_rel, *artifacts]
    return finish_task(
        run_dir=run_dir,
        role="scanner",
        summary=summary,
        artifacts=final_artifacts,
        success=success,
    )


def read_scanner_shared_workspace(
    *,
    run_root: Path,
    path: str | None = None,
    max_read_chars: int | None = None,
) -> dict[str, Any] | str:
    from superrl.runtime.settings import Settings
    from superrl.runtime.workspace import read_shared_workspace

    root = ensure_run_root(run_root)
    if path is None:
        return _shared_summary(root)
    clean = path.strip()
    if clean.startswith("shared/published/"):
        clean = clean[len("shared/published/") :]
    # Validate here so error messages stay scanner-runtime specific even though
    # the actual file read is delegated to the shared workspace helper.
    safe_run_root_relative_path(root, f"shared/published/{clean}")
    settings = Settings.from_env()
    return read_shared_workspace(
        root,
        clean,
        max_read_chars=max_read_chars or settings.max_workspace_read_chars,
    )
