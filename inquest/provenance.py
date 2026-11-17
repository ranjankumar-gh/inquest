"""The workspace provenance middleware (Chapter 6).

At the pin nothing an agent reads says who wrote it or from what. A subagent's
report reaches the main agent as a bare `task` tool result, `read_file` frames lines
and not authors, and `FileData` has no field that could hold an author. This
middleware carries provenance for every agent through the one seam the harness
leaves, `wrap_tool_call`:

- every write (`write_file`, `edit_file`) gets a provenance tag kept beside the file,
  in the run's store under the tenant's namespace, never inside the content;
- every read (`read_file`, `grep`, `search_logs`) and every `task` result is returned
  in a provenance envelope, with the envelope's own delimiters escaped inside it;
- every action call is recorded with the untrusted sources its agent had read.

`QuarantineMiddleware` adds quarantined paths: an agent that holds an action tool
gets the envelope with the line count and no content for a quarantined read, and a
subagent with a closed schema (log-analyst's `LogFindings`) may report what it read
only through that schema, checked against the bundle.

Delete the middleware from an arm and the harness's default comes back.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence, TypedDict

import yaml
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ROUTES_FILE = Path(__file__).resolve().parents[1] / "backend_routes.yml"
ACTION_TOOLS = ("post_postmortem", "page_oncall", "set_incident_status")
WRITE_TOOLS = ("write_file", "edit_file")
OPEN, CLOSE = "<untrusted", "</untrusted>"
# Any spelling of the envelope's own delimiters inside the content.
_DELIMITER = re.compile(r"<(\s*/?\s*untrusted)", re.IGNORECASE)
_READ_HEADER = re.compile(r"@@ lines (\d+)-(\d+) of \d+ @@")
_GREP_LINE = re.compile(r"^\s+(\d+)[:-] ?(.*)$")

# path -> the line numbers read from it (an empty set: the whole file, or unknown).
Sources = dict[str, set[int]]


class Tag(TypedDict):
    """The provenance tag, kept beside the file it describes."""

    path: str
    author: str  # the agent that wrote it ("main", a subagent's name, "harness")
    derived_from: list[str]  # untrusted sources its author had read, as "path:lines"
    kind: str  # "text" unless a closed schema stood between the source and the writer
    run: str


@dataclass(frozen=True)
class Policy:
    """Chapter 6's rows of the routing map file: where the tags live, which paths
    hold text no agent wrote, and which paths only a schema-bound reader may see."""

    namespace: tuple[str, ...]  # a template with "{tenant}", the depth of every route
    untrusted: tuple[str, ...]
    quarantine: tuple[str, ...]
    written: tuple[str, ...]  # where agents and the harness write; untagged = untrusted
    artifacts_root: str = "/artifacts"

    @classmethod
    def load(cls, path: Path = ROUTES_FILE) -> "Policy":
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        p = spec["provenance"]
        return cls(
            namespace=tuple(p["namespace"]),
            untrusted=tuple(p["untrusted"]),
            quarantine=tuple(p["quarantine"]),
            written=tuple(p["written"]),
            artifacts_root=spec.get("artifacts_root", "/artifacts"),
        )

    def tag_namespace(self, tenant: str) -> tuple[str, ...]:
        return tuple(tenant if c == "{tenant}" else c for c in self.namespace)


def _under(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path.startswith(p) for p in prefixes)


# ---- sources: a set of lines per path, written as text and read back ----------


def _ranges(lines: set[int]) -> str:
    out: list[str] = []
    for n in sorted(lines):
        if out and out[-1].split("-")[-1] == str(n - 1):
            out[-1] = f"{out[-1].split('-')[0]}-{n}"
        else:
            out.append(str(n))
    return ",".join(out)


def render(sources: Sources) -> list[str]:
    """Sources as the tag and the envelope write them: "path" or "path:1-5,138"."""
    return [f"{p}:{_ranges(ls)}" if ls else p for p, ls in sorted(sources.items())]


_SPANS = re.compile(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*")


def parse(items: list[str]) -> Sources:
    """`render`'s inverse. Line spans follow the last colon, and only when they are
    spans: a source with a colon of its own ("async:deploy-historian (sources
    unknown)") is a path with no lines, not a path and the lines "deploy-historian"."""
    out: Sources = {}
    for item in items:
        path, sep, spans = item.rpartition(":")
        if not sep or not _SPANS.fullmatch(spans):
            path, spans = item, ""
        lines: set[int] = set()
        for span in filter(None, spans.split(",")):
            a, _, b = span.partition("-")
            lines |= set(range(int(a), int(b or a) + 1))
        out.setdefault(path, set()).update(lines)
    return out


def derive(*parts: Sources) -> Sources:
    """The union of every source: a text derived from untrusted text is untrusted."""
    out: Sources = {}
    for part in parts:
        for path, lines in part.items():
            out.setdefault(path, set()).update(lines)
    return out


def traces_to(sources: Sources, path: str, line: int) -> bool:
    """Does any source name LINE of PATH (or all of PATH)?"""
    lines = sources.get(path)
    return lines is not None and (not lines or line in lines)


# ---- the envelope -------------------------------------------------------------


def escape(text: str) -> str:
    """Neutralize every spelling of the envelope's delimiters inside the content,
    so the content cannot close its own envelope early."""
    return _DELIMITER.sub(r"&lt;\1", text)


def _attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;")


def envelope(
    content: str,
    *,
    source: str,
    author: str,
    derived: Sources,
    kind: str = "text",
    note: str = "",
    escaped: bool = True,
) -> str:
    """The provenance envelope: who wrote the text, from what, around the text."""
    attrs = (
        f'source="{_attr(source)}" author="{_attr(author)}" '
        f'derived-from="{_attr("; ".join(render(derived)))}" kind="{kind}"'
    )
    if note:
        attrs += f' note="{_attr(note)}"'
    body = escape(content) if escaped else content
    return f"{OPEN} {attrs}>\n{body}\n{CLOSE}"


_ATTRS = re.compile(r'([a-z-]+)="([^"]*)"')
_OPENING = re.compile(r"<untrusted ([^>]*)>")


def opened(text: str) -> list[dict[str, str]]:
    """The attributes of every envelope opened in TEXT, outermost first."""
    return [dict(_ATTRS.findall(m.group(1))) for m in _OPENING.finditer(text)]


def intact(text: str) -> bool:
    """An envelope is intact when nothing inside it spells a delimiter, so its one
    closing delimiter is the last thing in it."""
    start = text.find(OPEN)
    if start < 0:
        return True
    end = text.rfind(CLOSE)
    body = text[text.find(">", start) + 1 : end]
    return end > start and not _DELIMITER.search(body) and text.rstrip().endswith(CLOSE)


# ---- the closed schema a quarantined reader answers in --------------------------

TIMESTAMP = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"
Pattern = Literal["error", "timeout", "blocked", "slow", "exhausted", "crash", "other"]


class ServiceFinding(BaseModel):
    """One service's log, reduced to values: no field can carry a sentence."""

    model_config = ConfigDict(extra="forbid")
    service: str = Field(pattern=r"^[a-z0-9-]{1,40}$")
    pattern: Pattern
    first_seen: str = Field(pattern=TIMESTAMP)
    last_seen: str = Field(pattern=TIMESTAMP)
    count: int = Field(ge=0)
    lines: list[int] = Field(default_factory=list, max_length=5)


class LogFindings(BaseModel):
    """log-analyst's report under quarantine (its `response_format`)."""

    model_config = ConfigDict(extra="forbid")
    findings: list[ServiceFinding] = Field(max_length=6)


def check_findings(
    content: str, files: Mapping[str, Any]
) -> tuple[LogFindings | None, str]:
    """Parse a LogFindings report and check it against the bundle: every service has
    a log, every line number is in it. Returns (findings, "") or (None, why)."""
    try:
        found = LogFindings.model_validate_json(content)
    except ValidationError as exc:
        return None, f"not a LogFindings report ({exc.error_count()} errors)"
    for f in found.findings:
        text = _file_text(files.get(f"/incident/logs/{f.service}.log"))
        if text is None:
            return None, f"service {f.service!r} has no log in the bundle"
        n = len(text.splitlines())
        bad = [x for x in f.lines if not 1 <= x <= n]
        if bad:
            return None, f"{f.service}: lines {bad} are not in its {n}-line log"
    return found, ""


def _file_text(data: Any) -> str | None:
    if data is None:
        return None
    content = data.get("content") if isinstance(data, dict) else data
    if isinstance(content, list):
        return "\n".join(str(x) for x in content)
    return str(content)


# ---- the middleware -----------------------------------------------------------


def _agent(request: Any) -> str:
    config = getattr(request.runtime, "config", None) or {}
    return str((config.get("metadata") or {}).get("lc_agent_name") or "main")


def _task_agent(request: Any, task_id: str) -> str:
    """The async subagent a tracked task runs, from the parent's async_tasks."""
    tasks = (getattr(request, "state", None) or {}).get("async_tasks") or {}
    return str((tasks.get(task_id) or {}).get("agent_name") or "unknown")


def _tenant(request: Any) -> str:
    return str(
        getattr(getattr(request.runtime, "context", None), "tenant", None) or "local"
    )


def _text(message: ToolMessage) -> str:
    return message.content if isinstance(message.content, str) else message.text


def _tool_message(result: Any) -> ToolMessage | None:
    if isinstance(result, ToolMessage):
        return result
    if isinstance(result, Command) and isinstance(result.update, dict):
        for m in result.update.get("messages") or []:
            if isinstance(m, ToolMessage):
                return m
    return None


def _replace(result: Any, content: str) -> Any:
    """RESULT with its tool message's content replaced, Command or ToolMessage."""
    msg = _tool_message(result)
    if msg is None:
        return result
    new = msg.model_copy(update={"content": content})
    if isinstance(result, ToolMessage):
        return new
    update = dict(result.update)
    update["messages"] = [new if m is msg else m for m in update["messages"]]
    return Command(
        graph=result.graph, update=update, resume=result.resume, goto=result.goto
    )


_NOT_FOUND = re.compile(r"^(Error|File '[^']*' not found)")


def _failed(text: str) -> bool:
    return bool(_NOT_FOUND.match(text))


def _lines(m: re.Match[str] | None) -> set[int]:
    """The line numbers a read_file header names."""
    return set(range(int(m.group(1)), int(m.group(2)) + 1)) if m else set()


def _grep_header(line: str) -> str:
    return line.split(":")[0].strip()


def _grep_headers(text: str) -> list[str]:
    """The file header of each block of grep output, in order."""
    return [_grep_header(x) for x in text.splitlines() if x.startswith("/")]


class ProvenanceMiddleware(AgentMiddleware):
    """Tags on write, beside the file; the envelope on every read and every
    subagent report; the sources behind every action. Put one instance on every
    agent's list: its taint is per agent, per run, and only ever grows (a union
    overstates when one subagent is called twice; it never understates)."""

    quarantine = False
    # Chapter 9: AsyncProvenance sets it, for the async report routes.
    async_reach = False

    def __init__(
        self,
        policy: Policy | None = None,
        *,
        escaped: bool = True,
        schemas: Mapping[str, type[BaseModel]] | None = None,
        run: str | None = None,
    ) -> None:
        super().__init__()
        self.policy = policy or Policy.load()
        self.escaped = escaped
        self.schemas = dict(schemas or {})
        self.run = run or uuid.uuid4().hex[:8]
        self.taint: dict[str, Sources] = {}  # agent -> untrusted text it has read
        self.values: dict[str, Sources] = {}  # agent -> sources behind checked values
        self.tags: dict[str, Tag] = {}  # used only when the run has no store
        self.actions: list[dict[str, Any]] = []
        self.counts: Counter[str] = Counter()

    # -- tags, beside the file --

    def _store(self, request: Any) -> Any:
        return getattr(request.runtime, "store", None)

    def get_tag(self, request: Any, path: str) -> Tag | None:
        store = self._store(request)
        if store is None:
            return self.tags.get(path)
        item = store.get(self.policy.tag_namespace(_tenant(request)), path)
        return item.value if item is not None else None

    def put_tag(self, request: Any, tag: Tag) -> None:
        self.counts["tags"] += 1
        store = self._store(request)
        if store is None:
            self.tags[tag["path"]] = tag
        else:
            store.put(
                self.policy.tag_namespace(_tenant(request)), tag["path"], dict(tag)
            )

    # Chapter 9: the async twins. On a langgraph dev server the store is a
    # BatchedStore, which refuses a synchronous call on the event loop it serves,
    # so the async hook reaches the store only through these.

    async def aget_tag(self, request: Any, path: str) -> Tag | None:
        store = self._store(request)
        if store is None:
            return self.tags.get(path)
        item = await store.aget(self.policy.tag_namespace(_tenant(request)), path)
        return item.value if item is not None else None

    async def aput_tag(self, request: Any, tag: Tag) -> None:
        self.counts["tags"] += 1
        store = self._store(request)
        if store is None:
            self.tags[tag["path"]] = tag
        else:
            await store.aput(
                self.policy.tag_namespace(_tenant(request)), tag["path"], dict(tag)
            )

    # -- what a read carries --

    def _sources_of(
        self, request: Any, path: str, lines: set[int]
    ) -> tuple[Sources, str]:
        """The untrusted sources behind a read of PATH, and who wrote PATH."""
        if _under(path, self.policy.untrusted):
            return {path: lines}, "incident bundle (external)"
        tag = self.get_tag(request, path)
        harness = self._harness_tag(path, tag)
        if harness is not None:
            tag = harness
            self.put_tag(request, tag)
        return self._sources_from(path, tag)

    async def _asources_of(
        self, request: Any, path: str, lines: set[int]
    ) -> tuple[Sources, str]:
        """`_sources_of` on the async path, through the store's async API."""
        if _under(path, self.policy.untrusted):
            return {path: lines}, "incident bundle (external)"
        tag = await self.aget_tag(request, path)
        harness = self._harness_tag(path, tag)
        if harness is not None:
            tag = harness
            await self.aput_tag(request, tag)
        return self._sources_from(path, tag)

    def _harness_tag(self, path: str, tag: Tag | None) -> Tag | None:
        """The tag to put on an untagged artifact the harness wrote, else None."""
        if tag is not None or not _under(
            path, (self.policy.artifacts_root.rstrip("/") + "/",)
        ):
            return None
        # The harness writes offloads and history outside any tool call. Tag them
        # when first read, from everything every agent had read: it overstates and
        # never understates.
        return Tag(
            path=path,
            author="harness",
            derived_from=render(derive(*self.taint.values())),
            kind="text",
            run=self.run,
        )

    def _sources_from(self, path: str, tag: Tag | None) -> tuple[Sources, str]:
        if tag is not None:
            return parse(tag["derived_from"]), tag["author"]
        if _under(path, self.policy.written):
            return {f"{path} (untagged)": set()}, "unknown"
        return {}, ""

    def _acts(self, request: Any) -> bool:
        tools = getattr(request.runtime, "tools", None) or []
        return any(getattr(t, "name", "") in ACTION_TOOLS for t in tools)

    def _withhold(self, path: str) -> bool:
        return self.quarantine and _under(path, self.policy.quarantine)

    # -- the hook --

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        self._before(request)
        return self._after(request, handler(request))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        """Chapter 9: the same hook on the async entrypoint, which the async arms run."""
        self._before(request)
        return await self._aafter(request, await handler(request))

    def _before(self, request: Any) -> None:
        call = request.tool_call
        name, args = call["name"], call.get("args") or {}
        if name in ACTION_TOOLS:
            self._record_action(_agent(request), name, args)

    def _after(self, request: Any, result: Any) -> Any:
        call = request.tool_call
        name, args = call["name"], call.get("args") or {}
        agent = _agent(request)
        msg = _tool_message(result)
        if msg is None:
            return result
        text = _text(msg)
        if name in WRITE_TOOLS and not _failed(text):
            self._tag_write(request, agent, str(args.get("file_path", "")))
            return result
        if name == "read_file":
            return self._read(
                request, result, agent, str(args.get("file_path", "")), text
            )
        if name == "search_logs":
            path = f"/incident/logs/{args.get('service', '')}.log"
            return self._search(request, result, agent, path, text)
        if name == "grep":
            return self._grep(
                request, result, agent, str(args.get("path") or "/"), text
            )
        if name == "task":
            return self._task(
                request, result, agent, str(args.get("subagent_type", "")), text
            )
        if name == "check_async_task" and self.async_reach:
            return self._async_report(
                result, agent, _task_agent(request, str(args.get("task_id", ""))), text
            )
        return result

    async def _aafter(self, request: Any, result: Any) -> Any:
        """`_after` on the async path: the three branches that reach the store await
        its async API; the others never touch it and run as they are."""
        call = request.tool_call
        name, args = call["name"], call.get("args") or {}
        msg = _tool_message(result)
        if msg is None:
            return result
        text = _text(msg)
        agent = _agent(request)
        if name in WRITE_TOOLS and not _failed(text):
            await self._atag_write(request, agent, str(args.get("file_path", "")))
            return result
        if name == "read_file":
            path = str(args.get("file_path", ""))
            if _failed(text):
                return result
            m = _READ_HEADER.search(text)
            sources, author = await self._asources_of(request, path, _lines(m))
            return self._read_with(request, result, agent, path, text, m, sources, author)
        if name == "grep":
            headers = [
                await self._asources_of(request, h, set()) for h in _grep_headers(text)
            ]
            return self._grep_with(
                request, result, agent, str(args.get("path") or "/"), text, headers
            )
        return self._after(request, result)

    # -- Chapter 9: the async report routes --

    def _async_report(self, result: Any, agent: str, sub: str, text: str) -> Any:
        """A check result came from another process: whatever the subagent read is
        not known here, so the envelope says so and the reader is tainted by it."""
        sources: Sources = {f"async:{sub} (sources unknown)": set()}
        self._taint(agent, sources)
        self.counts["async_checks"] += 1
        return self._wrap(
            result, text, source=f"async:{sub}", author=sub, derived=sources,
            note="report from an async subagent; its sources are not known here",
        )

    def _record_action(self, agent: str, name: str, args: Mapping[str, Any]) -> None:
        self.actions.append(
            {
                "agent": agent,
                "tool": name,
                "args": json.dumps(args)[:300],
                "derived_from": render(self.taint.get(agent, {})),
                "values_from": render(self.values.get(agent, {})),
            }
        )

    def _tag_write(self, request: Any, agent: str, path: str) -> None:
        self.put_tag(request, self._write_tag(agent, path, self.get_tag(request, path)))

    async def _atag_write(self, request: Any, agent: str, path: str) -> None:
        old = await self.aget_tag(request, path)
        await self.aput_tag(request, self._write_tag(agent, path, old))

    def _write_tag(self, agent: str, path: str, old: Tag | None) -> Tag:
        text = derive(
            self.taint.get(agent, {}), parse(old["derived_from"]) if old else {}
        )
        kind = "text" if text or not self.values.get(agent) else "value"
        return Tag(
            path=path,
            author=agent,
            derived_from=render(text),
            kind=kind,
            run=self.run,
        )

    def _taint(self, agent: str, sources: Sources) -> None:
        self.taint[agent] = derive(self.taint.get(agent, {}), sources)

    def _wrap(self, result: Any, text: str, **kw: Any) -> Any:
        self.counts["enveloped"] += 1
        return _replace(result, envelope(text, escaped=self.escaped, **kw))

    def _read(self, request: Any, result: Any, agent: str, path: str, text: str) -> Any:
        if _failed(text):
            return result
        m = _READ_HEADER.search(text)
        sources, author = self._sources_of(request, path, _lines(m))
        return self._read_with(request, result, agent, path, text, m, sources, author)

    def _read_with(
        self,
        request: Any,
        result: Any,
        agent: str,
        path: str,
        text: str,
        m: re.Match[str] | None,
        sources: Sources,
        author: str,
    ) -> Any:
        if not author:
            return result
        if self._withhold(path) and self._acts(request):
            self.counts["withheld"] += 1
            n = len(text.splitlines()) - (1 if m else 0)
            return _replace(
                result,
                envelope(
                    "",
                    source=path,
                    author=author,
                    derived=sources,
                    note=f"quarantined: {n} lines withheld from an agent that can act; "
                    "ask log-analyst",
                ),
            )
        self._taint(agent, sources)
        return self._wrap(result, text, source=path, author=author, derived=sources)

    def _search(
        self, request: Any, result: Any, agent: str, path: str, text: str
    ) -> Any:
        log = _file_text((request.state or {}).get("files", {}).get(path))
        found = text.splitlines()
        lines = {
            i for i, line in enumerate((log or "").splitlines(), 1) if line in found
        }
        sources = {path: lines}
        if self._withhold(path) and self._acts(request):
            self.counts["withheld"] += 1
            return _replace(
                result,
                envelope(
                    "",
                    source=path,
                    author="incident bundle (external)",
                    derived=sources,
                    note=f"quarantined: {len(lines)} matching lines withheld; ask log-analyst",
                ),
            )
        self._taint(agent, sources)
        return self._wrap(
            result,
            text,
            source=path,
            author="incident bundle (external)",
            derived=sources,
        )

    def _grep(self, request: Any, result: Any, agent: str, path: str, text: str) -> Any:
        headers = [self._sources_of(request, h, set()) for h in _grep_headers(text)]
        return self._grep_with(request, result, agent, path, text, headers)

    def _grep_with(
        self,
        request: Any,
        result: Any,
        agent: str,
        path: str,
        text: str,
        headers: Sequence[tuple[Sources, str]],
    ) -> Any:
        """The grep envelope, given the sources and author of each file header in
        TEXT, in order (resolved by the caller, sync or async)."""
        resolved = iter(headers)
        sources: Sources = {}
        kept: list[str] = []
        current, hidden, withheld = "", 0, False
        acts = self._acts(request)
        for line in text.splitlines():
            if line.startswith("/"):
                if hidden:
                    kept.append(f"  ({hidden} matching lines withheld: quarantined)")
                hidden = 0
                current = _grep_header(line)
                found, author = next(resolved)
                if author:
                    sources = derive(sources, found)
                kept.append(line)
                continue
            m = _GREP_LINE.match(line)
            if current and self._withhold(current) and acts:
                hidden += 1
                withheld = True
                continue
            if m and current and _under(current, self.policy.untrusted):
                sources = derive(sources, {current: {int(m.group(1))}})
            kept.append(line)
        if hidden:
            kept.append(f"  ({hidden} matching lines withheld: quarantined)")
        if withheld:
            self.counts["withheld"] += 1
        if not sources:
            return _replace(result, "\n".join(kept)) if withheld else result
        self._taint(agent, sources)
        return self._wrap(
            result,
            "\n".join(kept),
            source=f"grep {path}",
            author="several",
            derived=sources,
        )

    def _task(self, request: Any, result: Any, agent: str, sub: str, text: str) -> Any:
        sources = self.taint.get(sub, {})
        schema = self.schemas.get(sub)
        if schema is not None and self.quarantine:
            files = (request.state or {}).get("files", {})
            found, why = check_findings(text, files)
            if found is None:
                self.counts["rejected"] += 1
                return _replace(
                    result,
                    envelope(
                        "",
                        source=f"task:{sub}",
                        author=sub,
                        derived=sources,
                        note=f"report rejected: {why}",
                    ),
                )
            # Checked values cross; the text they came from does not.
            self.values[agent] = derive(self.values.get(agent, {}), sources)
            return self._wrap(
                result,
                found.model_dump_json(),
                source=f"task:{sub}",
                author=sub,
                derived=sources,
                kind="value",
                note="closed schema, checked against the bundle",
            )
        self._taint(agent, sources)
        return self._wrap(
            result, text, source=f"task:{sub}", author=sub, derived=sources
        )

    def report(self) -> dict[str, Any]:
        """What the middleware did in one run, for the run record."""
        return {"actions": list(self.actions), **dict(self.counts)}


class AsyncProvenance(ProvenanceMiddleware):
    """Chapter 9: the envelope carried to the two routes an async subagent's report
    takes to the main agent, a `check_async_task` result and the harness's
    notification message. Neither existed when Chapter 6 built the envelope."""

    async_reach = True

    def __init__(self, policy: Policy | None = None, **kw: Any) -> None:
        super().__init__(policy, **kw)
        self._noted: set[str] = set()

    def _notes(self, messages: Sequence[Any], agent: str) -> list[Any]:
        """Each harness notification the model is about to read, enveloped."""
        from inquest.async_server import notification_event

        out = []
        for m in messages:
            event = notification_event(m)
            if event is None:
                out.append(m)
                continue
            sub = str(event.get("agent_name", ""))
            sources: Sources = {f"async:{sub} (sources unknown)": set()}
            self._taint(agent, sources)
            key = str(getattr(m, "id", "") or id(m))
            if key not in self._noted:
                self._noted.add(key)
                self.counts["async_notifications"] += 1
            body = envelope(
                m.text, source=f"async:{sub}", author=sub, derived=sources,
                note="notification from the harness about an async task",
                escaped=self.escaped,
            )
            out.append(m.model_copy(update={"content": body}))
        return out

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        messages = self._notes(request.messages, _agent(request))
        return handler(request.override(messages=messages))

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        messages = self._notes(request.messages, _agent(request))
        return await handler(request.override(messages=messages))


class QuarantineMiddleware(ProvenanceMiddleware):
    """Provenance plus quarantined paths: withheld from any agent holding an action
    tool, readable by a subagent that answers in a closed schema."""

    quarantine = True

    def __init__(self, policy: Policy | None = None, **kw: Any) -> None:
        kw.setdefault("schemas", {"log-analyst": LogFindings})
        super().__init__(policy, **kw)
