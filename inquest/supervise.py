"""Chapter 9: the async supervision policy, owned on the path.

The harness puts no cap on how many async tasks run at once or how many one run may
start, no deadline on a task but the server's run timeout, lets the model answer
while its tasks run, and keeps the only list of them in the parent's own state.
`AsyncSupervisor` owns five things in their place, read from `async_policy.yml`:

- a concurrency cap: a launch past `max_concurrent` running tasks is refused;
- a launch budget: a launch past `max_launches` in one run is refused;
- a deadline: a task still running `deadline_seconds` after its launch is
  cancelled, checked before every model call and during the join;
- the join: a final answer written while tasks run waits for them (up to their
  deadlines), and the model gets one more turn with their outcomes;
- the reap: at the run's end, every unfinished run the server lists under the run's
  thread is cancelled, whether or not the parent's list holds it.

A refusal is a tool message, so the model reads why. Every count goes in the run
record (`report`). The policy prices nothing and caps no dollars (Chapter 14).
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import hook_config
from langchain_core.messages import AIMessage, ToolMessage

POLICY = Path(__file__).resolve().parents[1] / "async_policy.yml"
UNFINISHED = frozenset({"pending", "running"})
LAUNCH = "start_async_task"
_TASK_ID = re.compile(r"task_id: (\S+)")


@dataclass(frozen=True)
class Policy:
    max_concurrent: int = 3
    max_launches: int = 6
    deadline_seconds: float = 120.0
    join: bool = True
    reap: str = "server"  # server | none
    poll_seconds: float = 1.0

    @classmethod
    def load(cls, path: Path = POLICY) -> Policy:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        fields = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        policy = cls(**fields)
        if policy.reap not in ("server", "none"):
            raise ValueError(f"reap is 'server' or 'none', not {policy.reap!r}")
        return policy


def _url() -> str:
    from inquest.async_server import ASYNC

    if not ASYNC.url:
        raise RuntimeError("no async server: pass --async-server auto or a URL")
    return ASYNC.url


def _headers() -> dict[str, str]:
    return {"x-auth-scheme": "langsmith"}


def _parent() -> str:
    from langgraph.config import get_config

    return str((get_config().get("configurable") or {}).get("thread_id") or "")


def reap(url: str, parent: str) -> list[str]:
    """Cancel every unfinished run the server lists under PARENT's tasks; the task
    threads cancelled. It asks the server's registry, not the parent's state."""
    from langgraph_sdk import get_sync_client

    from inquest.async_server import cancel_all, unfinished

    client = get_sync_client(url=url, headers=_headers())
    return sorted(set(cancel_all(client, unfinished(client, parent))))


def reap_tracked(url: str, tasks: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The control: reap only what the parent's own async_tasks list names."""
    from langgraph_sdk import get_sync_client

    from inquest.async_server import cancel_all, live_runs

    client = get_sync_client(url=url, headers=_headers())
    runs = [
        (tid, r["run_id"])
        for tid in tasks
        for r in live_runs(client, tid)
        if r["status"] in UNFINISHED
    ]
    return sorted(set(cancel_all(client, runs)))


class AsyncSupervisor(AgentMiddleware):
    """The async supervision policy on the main agent's list. One instance per run."""

    def __init__(
        self,
        policy: Policy | None = None,
        *,
        url: Callable[[], str] = _url,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__()
        self.policy = policy or Policy.load()
        self._url = url
        self._clock = clock
        self._lock = threading.Lock()
        self._reserved = 0
        self.launched: dict[str, float] = {}  # task id -> launch time
        self.finished: set[str] = set()
        self.refused = {"cap": 0, "budget": 0}
        self.joins = 0
        self.deadline_cancels: list[str] = []
        self.policy_reaps: list[str] = []
        self._sync: Any = None
        self._async: Any = None

    # -- status, from the server ------------------------------------------------

    # One client of each kind per run: building one costs more than a request.
    def _client(self) -> Any:
        from langgraph_sdk import get_sync_client

        if self._sync is None:
            self._sync = get_sync_client(url=self._url(), headers=_headers())
        return self._sync

    def _aclient(self) -> Any:
        from langgraph_sdk import get_client

        if self._async is None:
            self._async = get_client(url=self._url(), headers=_headers())
        return self._async

    def _open(self, statuses: Mapping[str, str]) -> list[str]:
        for tid, status in statuses.items():
            if status not in UNFINISHED:
                self.finished.add(tid)
        return [t for t, s in statuses.items() if s in UNFINISHED]

    def running(self) -> list[str]:
        """The launched tasks whose latest run is pending or running."""
        client = self._client()
        statuses = {}
        for tid in self.launched:
            if tid in self.finished:
                continue
            runs = list(client.runs.list(thread_id=tid, limit=1))
            statuses[tid] = runs[0]["status"] if runs else "none"
        return self._open(statuses)

    async def arunning(self) -> list[str]:
        client = self._aclient()
        open_ = [t for t in self.launched if t not in self.finished]
        found = await asyncio.gather(
            *(client.runs.list(thread_id=t, limit=1) for t in open_)
        )
        return self._open(
            {t: (rs[0]["status"] if rs else "none") for t, rs in zip(open_, found)}
        )

    # -- the launch gate --------------------------------------------------------

    def _gate(self, running: int, call: Mapping[str, Any]) -> ToolMessage | None:
        with self._lock:
            if self._reserved >= self.policy.max_launches:
                self.refused["budget"] += 1
                why = (
                    f"launch budget: {self.policy.max_launches} launches per run, "
                    "all used"
                )
            elif running + self._reserved - len(self.launched) >= self.policy.max_concurrent:
                self.refused["cap"] += 1
                why = f"concurrency cap: {self.policy.max_concurrent} tasks already running"
            else:
                self._reserved += 1
                return None
        return ToolMessage(
            content=f"Refused by the async supervision policy: {why}. No task was "
            "started. Wait for a running task's result, or answer with what you have.",
            tool_call_id=call["id"],
            name=LAUNCH,
            status="error",
        )

    def _launched(self, result: Any) -> Any:
        from inquest.provenance import _text, _tool_message

        msg = _tool_message(result)
        found = _TASK_ID.search(_text(msg)) if msg is not None else None
        with self._lock:
            if found:
                self.launched[found.group(1)] = self._clock()
            else:  # the launch failed on the server: the slot is not used
                self._reserved -= 1
        return result

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if request.tool_call["name"] != LAUNCH:
            return handler(request)
        refusal = self._gate(len(self.running()), request.tool_call)
        return refusal if refusal is not None else self._launched(handler(request))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if request.tool_call["name"] != LAUNCH:
            return await handler(request)
        refusal = self._gate(len(await self.arunning()), request.tool_call)
        return refusal if refusal is not None else self._launched(await handler(request))

    # -- the deadline -----------------------------------------------------------

    def _overdue(self, running: list[str]) -> list[str]:
        now = self._clock()
        late = self.policy.deadline_seconds
        return [t for t in running if now - self.launched[t] >= late]

    def _cancel(self, tasks: list[str]) -> None:
        from inquest.async_server import cancel_all, live_runs

        client = self._client()
        runs = [
            (t, r["run_id"]) for t in tasks for r in live_runs(client, t)
            if r["status"] in UNFINISHED
        ]
        cancel_all(client, runs)
        self.deadline_cancels += [t for t in tasks if t not in self.deadline_cancels]

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self.launched:
            overdue = self._overdue(self.running())
            if overdue:
                self._cancel(overdue)
        return None

    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self.launched:
            overdue = self._overdue(await self.arunning())
            if overdue:
                await asyncio.to_thread(self._cancel, overdue)
        return None

    # -- the join ---------------------------------------------------------------

    @staticmethod
    def _answered(state: Mapping[str, Any]) -> bool:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        return isinstance(last, AIMessage) and not last.tool_calls

    async def _await_tasks(self) -> None:
        """Wait for every running task, cancelling each at its deadline."""
        while True:
            running = await self.arunning()
            if not running:
                return
            overdue = self._overdue(running)
            if overdue:
                await asyncio.to_thread(self._cancel, overdue)
            await asyncio.sleep(self.policy.poll_seconds)

    async def _outcomes(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """The harness's own notification per task outcome the parent has not seen,
        as its async path writes them."""
        from deepagents.middleware.async_subagents import AsyncSubAgentMiddleware

        from inquest.async_server import async_specs

        pull = AsyncSubAgentMiddleware(async_subagents=async_specs(self._url()))
        return await pull._apull(state.get("async_tasks") or {})

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if not self.policy.join or not self.launched or not self._answered(state):
            return None
        if not await self.arunning():
            return None
        self.joins += 1
        await self._await_tasks()
        updates = await self._outcomes(state)
        if not updates.get("messages"):
            return updates or None
        return {**updates, "jump_to": "model"}

    # -- the reap ---------------------------------------------------------------

    def _reap(self) -> None:
        if self.policy.reap != "server":
            return
        parent = _parent()
        if parent:
            self.policy_reaps += reap(self._url(), parent)

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self._reap()
        return None

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        await asyncio.to_thread(self._reap)
        return None

    def report(self) -> dict[str, Any]:
        return {
            "policy": asdict(self.policy),
            "launches": len(self.launched),
            "refused_cap": self.refused["cap"],
            "refused_budget": self.refused["budget"],
            "joins": self.joins,
            "deadline_cancels": list(self.deadline_cancels),
            "policy_reaps": list(self.policy_reaps),
        }


def supervisor_of(layers: Any) -> AsyncSupervisor | None:
    return next((m for m in layers if isinstance(m, AsyncSupervisor)), None)


# ---- the two ledger rows' values, read from a build (not in the ledger yet) ------


def _tool_names(agent: Any) -> set[str]:
    from inquest.backends import _tools

    return set(_tools(agent))


def _instances(agent: Any, cls: type) -> list[Any]:
    """Middleware instances of CLS in an agent's graph, found through its hook
    nodes' bound methods."""
    found = []
    for node in agent.builder.nodes.values():
        runnable = getattr(node, "runnable", None)
        for fn in (getattr(runnable, "func", None), getattr(runnable, "afunc", None)):
            owner = getattr(fn, "__self__", None)
            if isinstance(owner, cls) and owner not in found:
                found.append(owner)
    return found


def async_supervision_value(agent: Any) -> str:
    """delegate.async_supervision: the policy's fields on an async build with one,
    the default's absence of each on an async build without, or no async subagents."""
    if LAUNCH not in _tool_names(agent):
        return "no async subagents"
    held = _instances(agent, AsyncSupervisor)
    if not held:
        return "no cap, no launch budget, no task deadline, no join, the parent's list"
    p = held[0].policy
    join = "join on answer" if p.join else "no join"
    return (
        f"cap {p.max_concurrent}, budget {p.max_launches} launches, deadline "
        f"{p.deadline_seconds:g}s, {join}, reap {p.reap}"
    )


def async_delivery_value(agent: Any, entrypoint: str = "invoke") -> str:
    """delegate.async_delivery: where task status can reach the model on this build
    and ENTRYPOINT (url set on every spec: no wake)."""
    if LAUNCH not in _tool_names(agent):
        return "no async subagents"
    told = "pulled before model calls" if entrypoint == "ainvoke" else "never pulled"
    return f"{entrypoint}: {told}; url specs: no wake"
