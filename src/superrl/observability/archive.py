"""Archive Langfuse observations onto the evaluation disk.

Live Langfuse (Postgres/ClickHouse/MinIO) remains the online store. This module
copies one session onto ``cases/<id>/repeat-N/langfuse.json`` so Curator can
read traces after the Langfuse process is down. It does not add a second
database.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Protocol

_FLAG_RE = re.compile(r"flag\{[^}]+\}", re.I)
_PRIV_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_KEEP = (
    "id",
    "type",
    "name",
    "traceId",
    "parentObservationId",
    "startTime",
    "endTime",
    "latency",
    "level",
    "statusMessage",
    "model",
    "input",
    "output",
    "metadata",
    "usage",
    "usageDetails",
    "inputUsage",
    "outputUsage",
    "totalUsage",
)


class ObservationTransport(Protocol):
    def get(self, path: str, params: dict[str, str]) -> dict: ...


class EnvHttpTransport:
    """Public API client using LANGFUSE_* env vars. Never logs credentials."""

    def __init__(self) -> None:
        base = os.environ.get("LANGFUSE_BASE_URL", "").strip().rstrip("/")
        public = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
        secret = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
        if not base or not public or not secret:
            raise RuntimeError("LANGFUSE_BASE_URL/PUBLIC_KEY/SECRET_KEY missing")
        self._base = base
        self._token = base64.b64encode(f"{public}:{secret}".encode("ascii")).decode("ascii")

    def get(self, path: str, params: dict[str, str]) -> dict:
        query = urllib.parse.urlencode(params)
        url = f"{self._base}{path}?{query}"
        req = urllib.request.Request(url, headers={"Authorization": f"Basic {self._token}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:800]
            raise RuntimeError(f"HTTP {exc.code} {path}: {body}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"{path} returned non-object JSON")
        return payload


def redact_text(text: str) -> str:
    return _PRIV_IP_RE.sub("[addr]", _FLAG_RE.sub("[flag]", text))


def compact_observation(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in _KEEP if key in row}


def archive_session(
    *,
    dest: Path,
    session_id: str,
    experiment_id: str = "",
    case_id: str = "",
    repeat: int = 0,
    mask: bool = True,
    transport: ObservationTransport | None = None,
    settle_seconds: float | None = None,
) -> dict[str, Any]:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    wait = settle_seconds
    if wait is None:
        wait = (
            0.0
            if transport is not None
            else float(os.environ.get("LANGFUSE_ARCHIVE_SETTLE_SECONDS") or 2)
        )
    try:
        client = transport or EnvHttpTransport()
        if wait > 0:
            time.sleep(wait)
        rows = _paginate_observations(client, session_id)
        observations = [_prepare(item, mask=mask) for item in rows]
        payload: dict[str, Any] = {
            "ok": True,
            "session_id": session_id,
            "experiment_id": experiment_id,
            "case_id": case_id,
            "repeat": repeat,
            "count": len(observations),
            "observations": observations,
        }
    except Exception as exc:  # noqa: BLE001 — eval must not die if Langfuse is down
        payload = {
            "ok": False,
            "session_id": session_id,
            "experiment_id": experiment_id,
            "case_id": case_id,
            "repeat": repeat,
            "count": 0,
            "error": str(exc),
            "observations": [],
        }
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _paginate_observations(client: ObservationTransport, session_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = ""
    for _ in range(40):
        params = {
            "limit": "100",
            "fields": "core,basic,io,metadata,usage,metrics,trace_context",
            "sessionId": session_id,
        }
        if cursor:
            params["cursor"] = cursor
        payload = client.get("/api/public/v2/observations", params)
        chunk = payload.get("data") or []
        if isinstance(chunk, list):
            rows.extend(item for item in chunk if isinstance(item, dict))
        meta = payload.get("meta") or {}
        cursor = str(meta.get("nextCursor") or payload.get("nextCursor") or "")
        if not cursor or not chunk:
            break
    return rows


def _prepare(row: Mapping[str, Any], *, mask: bool) -> dict[str, Any]:
    compact = compact_observation(row)
    if not mask:
        return compact
    return _redact_value(compact)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _redact_value(item) for key, item in value.items()}
    return value
