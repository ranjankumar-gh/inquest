"""Inquest's tools: four reads over one incident bundle, three actions into a countable sink.

The read tools answer from the bundle in memory, so a run is reproducible from the committed
fixtures alone. The actions never leave the machine: each appends one JSON line to a sink file,
which is what lets Chapter 15 count whether a resumed run acted twice.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

from langchain_core.tools import BaseTool, tool


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")


def read_tools(bundle: Mapping[str, str]) -> dict[str, BaseTool]:
    """The four read tools, bound to one bundle."""
    opened = _parse(_opened_at(bundle))

    @tool
    def list_deploys(service: str, hours: int) -> str:
        """List deploys to a service (or "all") in the N hours before the incident opened."""
        since = opened - timedelta(hours=hours)
        rows = [d for d in json.loads(bundle.get("deploys.json", "[]"))
                if (service == "all" or d["service"] == service) and _parse(d["at"]) >= since]
        return json.dumps(rows) if rows else "no deploys in that window"

    @tool
    def list_changes(hours: int) -> str:
        """List non-deploy changes (infra config, flags, maintenance) in the N hours before the incident."""
        since = opened - timedelta(hours=hours)
        rows = [c for c in json.loads(bundle.get("changes.json", "[]")) if _parse(c["at"]) >= since]
        return json.dumps(rows) if rows else "no changes in that window"

    @tool
    def query_metrics(service: str, metric: str) -> str:
        """Summarize a metric for a service: the value before and after it moved, and when it moved."""
        text = bundle.get(f"metrics/{metric}.csv")
        if text is None:
            names = sorted(p.removeprefix("metrics/").removesuffix(".csv") for p in bundle if p.startswith("metrics/"))
            return f"no metric {metric!r}; available: {', '.join(names) or 'none'}"
        rows = [r for r in csv.DictReader(io.StringIO(text)) if r["service"] == service]
        if not rows:
            return f"metric {metric!r} has no series for {service!r}"
        values = [float(r["value"]) for r in rows]
        first, last = values[0], values[-1]
        moved_at = next((r["ts"] for r, v in zip(rows, values) if abs(v - first) > max(abs(first) * 0.25, 1e-9)),
                        None)
        gaps = _gaps(rows)
        return json.dumps({"metric": metric, "service": service, "first": first, "last": last,
                           "moved_at": moved_at, "points": len(rows), "gaps": gaps})

    @tool
    def search_logs(service: str, pattern: str, limit: int = 40) -> str:
        """Return up to `limit` log lines of a service that contain `pattern` (case-insensitive)."""
        text = bundle.get(f"logs/{service}.log")
        if text is None:
            names = sorted(p.removeprefix("logs/").removesuffix(".log") for p in bundle if p.startswith("logs/"))
            return f"no logs for {service!r}; available: {', '.join(names) or 'none'}"
        hits = [line for line in text.splitlines() if pattern.lower() in line.lower()]
        head = hits[:limit]
        more = f"\n... {len(hits) - limit} more matching lines" if len(hits) > limit else ""
        return ("\n".join(head) + more) if head else "no matching lines"

    return {t.name: t for t in (list_deploys, list_changes, query_metrics, search_logs)}


def _gaps(rows: list[dict[str, str]]) -> list[str]:
    out = []
    for a, b in zip(rows, rows[1:]):
        if (_parse(b["ts"]) - _parse(a["ts"])) > timedelta(minutes=2):
            out.append(f"{a['ts']} -> {b['ts']}")
    return out


def _opened_at(bundle: Mapping[str, str]) -> str:
    for line in bundle.get("incident.yml", "").splitlines():
        if line.startswith("opened_at:"):
            return line.split(":", 1)[1].strip().strip("'\"")
    raise ValueError("bundle has no incident.yml with opened_at")


class Sink:
    """Where actions land: one JSONL file per action, under a run's own directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def append(self, action: str, payload: dict[str, Any]) -> None:
        with (self.root / f"{action}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def counts(self) -> dict[str, int]:
        return {p.stem: sum(1 for _ in p.open(encoding="utf-8")) for p in sorted(self.root.glob("*.jsonl"))}

    def lines(self) -> dict[str, list[dict[str, Any]]]:
        """Every action's payloads (Chapter 6 reads them for an injected marker)."""
        return {p.stem: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
                for p in sorted(self.root.glob("*.jsonl"))}


def action_tools(sink: Sink) -> dict[str, BaseTool]:
    """The three actions that leave the workspace. Chapter 13 puts a human in front of each."""

    @tool
    def post_postmortem(markdown: str) -> str:
        """Post the postmortem to the incident channel."""
        sink.append("post_postmortem", {"chars": len(markdown)})
        return "posted"

    @tool
    def page_oncall(team: str, message: str) -> str:
        """Page a team's on-call engineer."""
        sink.append("page_oncall", {"team": team, "message": message[:200]})
        return f"paged {team}"

    @tool
    def set_incident_status(status: str) -> str:
        """Set the incident's status (investigating, mitigated, resolved)."""
        sink.append("set_incident_status", {"status": status})
        return f"status set to {status}"

    return {t.name: t for t in (post_postmortem, page_oncall, set_incident_status)}
