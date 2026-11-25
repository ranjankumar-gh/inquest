"""Inquest's tools: four reads over one incident bundle, three actions into a countable sink.

The read tools answer from the bundle in memory, so a run is reproducible from the committed
fixtures alone. The actions never leave the machine: each appends one JSON line to a sink file,
which is what lets Chapter 15 count whether a resumed run acted twice.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Callable, Iterator, Mapping

from langchain_core.tools import BaseTool, InjectedToolCallId, tool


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


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Chapter 15: an exclusive lock across processes on PATH's sidecar `.lock` file,
    waited for. An append is not atomic between processes on Windows, so two resumers
    writing one file could interleave their lines; every sink write, and every read and
    check of the key log, takes this lock."""
    lock = path.with_name(path.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as f:
        if os.fstat(f.fileno()).st_size == 0:
            f.write(b"L")
            f.flush()
        f.seek(0)
        if sys.platform == "win32":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:  # LK_LOCK gives up after ten tries; keep waiting
                    continue
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            f.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def append_line(path: Path, line: str, *, locked: bool = False) -> None:
    """Chapter 15: one whole line appended under the file's lock (LOCKED: the caller
    holds it), flushed to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.nullcontext() if locked else file_lock(path), path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


# Chapter 15: the key log sits in a directory of its own, so `counts` still counts
# effects only.
KEYS = Path("keys") / "keys.jsonl"
UNKNOWN = ("{action} was started before a restart and its result is unknown; check whether it "
           "took effect before acting again")


class Sink:
    """Where actions land: one JSONL file per action, under a run's own directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        # Chapter 15: keys answered from the sink, and keys found cut mid-effect.
        self.repeats: list[str] = []
        self.unknown: list[str] = []

    def append(self, action: str, payload: dict[str, Any]) -> None:
        # Chapter 15: under a lock across processes, so two writers never interleave.
        append_line(self.root / f"{action}.jsonl", json.dumps(payload))

    def counts(self) -> dict[str, int]:
        return {p.stem: sum(1 for _ in p.open(encoding="utf-8")) for p in sorted(self.root.glob("*.jsonl"))}

    def lines(self) -> dict[str, list[dict[str, Any]]]:
        """Every action's payloads (Chapter 6 reads them for an injected marker)."""
        return {p.stem: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
                for p in sorted(self.root.glob("*.jsonl"))}

    # -- Chapter 15: a key on every action --

    def keys(self) -> dict[str, dict[str, Any]]:
        """Every key the sink has seen: its action, whether it is done, and the result
        the first run returned. A key with an intent line and no done line was cut
        between the two."""
        out: dict[str, dict[str, Any]] = {}
        path = self.root / KEYS
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        # A line another process is writing has no newline yet: it is not a line.
        whole = text if text.endswith("\n") else text.rsplit("\n", 1)[0] if "\n" in text else ""
        for line in whole.splitlines():
            if line.strip():
                entry = json.loads(line)
                out.setdefault(entry["key"], {"action": entry["action"], "done": False, "result": None})
                if entry.get("done"):
                    out[entry["key"]].update(done=True, result=entry.get("result"))
        return out

    def _log(self, entry: dict[str, Any], locked: bool = False) -> None:
        append_line(self.root / KEYS, json.dumps(entry), locked=locked)

    def once(self, action: str, key: str, effect: Callable[[], str]) -> str:
        """Perform EFFECT once per KEY. The intent is written before the effect and the
        result after it, so a resumed run that calls again with the same key is
        answered from the sink and acts nothing."""
        # The check and the intent are one step under the key log's lock, so a second
        # process with the same key finds the intent and does not act.
        with file_lock(self.root / KEYS):
            seen = self.keys().get(key)
            if seen is None:
                self._log({"key": key, "action": action}, locked=True)
        if seen is not None and seen["done"]:
            self.repeats.append(key)
            return str(seen["result"])
        if seen is not None:
            self.unknown.append(key)
            return UNKNOWN.format(action=action)
        result = effect()
        self._log({"key": key, "action": action, "done": True, "result": result})
        return result


def action_tools(sink: Sink, keys: Callable[[str], str] | None = None) -> dict[str, BaseTool]:
    """The three actions that leave the workspace. Chapter 13 puts a human in front of each.

    Chapter 15: with KEYS (a tool call ID to a key), each action is keyed. The tool
    call ID is injected by the harness and is not in the schema the model sees, so the
    request bytes do not change; the key goes into the effect's line and the sink's
    key log, and a repeat is answered from the sink."""
    if keys is not None:
        return _keyed_actions(sink, keys)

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


def _keyed_actions(sink: Sink, keys: Callable[[str], str]) -> dict[str, BaseTool]:
    """The same three actions, each through `Sink.once` under its key."""

    def act(action: str, call: str, payload: dict[str, Any], result: str) -> str:
        key = keys(call)

        def effect() -> str:
            sink.append(action, {**payload, "key": key})
            return result

        return sink.once(action, key, effect)

    @tool
    def post_postmortem(markdown: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """Post the postmortem to the incident channel."""
        return act("post_postmortem", tool_call_id, {"chars": len(markdown)}, "posted")

    @tool
    def page_oncall(team: str, message: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """Page a team's on-call engineer."""
        return act("page_oncall", tool_call_id, {"team": team, "message": message[:200]}, f"paged {team}")

    @tool
    def set_incident_status(status: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """Set the incident's status (investigating, mitigated, resolved)."""
        return act("set_incident_status", tool_call_id, {"status": status}, f"status set to {status}")

    # What the ledger reads off the build (inquest.resume.replay_effects_value): how
    # the actions are keyed and, with keys from inquest.resume.action_keys, the
    # durability mode their run passes. The model never sees a tool's metadata.
    durable = getattr(keys, "durable", None)
    marks = {"inquest_keyed": str(getattr(durable, "keyed", "tool_call_id")),
             "inquest_durability": str(getattr(durable, "mode", ""))}
    tools = (post_postmortem, page_oncall, set_incident_status)
    for t in tools:
        t.metadata = {**(t.metadata or {}), **marks}
    return {t.name: t for t in tools}
