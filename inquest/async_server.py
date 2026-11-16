"""Chapter 9: async subagents on a local Agent Server, with no cloud account.

Inquest's main agent stays in this process, as in every earlier chapter. Its three
specialists become graphs on a local `langgraph dev` server (the split topology),
reached over HTTP: each `AsyncSubAgent` spec has the same name and description as
its declared `SUBAGENTS` entry, a `graph_id` of the same name, and the server's
`url`. `langgraph.json` registers the graphs; `local_server` starts the server on a
free port for one command and stops it at the end.

The server graphs are what the docs build: a `create_deep_agent` per specialist,
its own prompt and tools, no subagents, the general-purpose subagent removed in the
server process too. Each run seeds its incident's bundle into its own state files,
read from the parent's thread id in the run's metadata: with `url` set nothing else
crosses (deepagents issue #6581).

After a run's answer the measurement harness settles its tasks (`settle`): it waits
until every task the server lists under the run's thread has finished, up to
SETTLE_SECONDS, cancels the rest, and reads each task's model calls back from the
server, each stamped with its time, so the calls made after the answer can be
priced (the tail bill).
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "langgraph.json"
# The three specialists, by the names SUBAGENTS gives them; each is a server graph.
SPECIALISTS = ("log-analyst", "deploy-historian", "metrics-reader")
# The drill's no-model worker: a scripted deep agent that waits, then reports.
DRILL_GRAPH = "drill-worker"
# What a server graph's tools are bound to when its run names no incident.
NO_BUNDLE = {"incident.yml": "opened_at: '1970-01-01T00:00:00Z'" + chr(10)}
# The measurement harness's wait for a run's tasks after its answer.
SETTLE_SECONDS = 300.0
POLL_SECONDS = 1.0
# The server's per-worker job count, as the docs recommend for local development.
JOBS_PER_WORKER = 10
# Set in the server's environment by local_server: the arm whose subagent layers
# the server graphs carry, and the model they run.
ARM_VAR = "INQUEST_SERVER_ARM"
MODEL_VAR = "INQUEST_SERVER_MODEL"
# The stamp each server-side model call carries, in its response metadata.
STAMP = "inquest_at"
UNFINISHED = frozenset({"pending", "running"})


@dataclass
class AsyncSettings:
    """Where the async arms find their server; set by the CLI for one command."""

    url: str | None = None
    # The drill points every spec at its no-model worker graph.
    graph: str | None = None


ASYNC = AsyncSettings()


def async_specs(url: str, graph: str | None = None) -> list[Any]:
    """The three SUBAGENTS as AsyncSubAgent specs: same names and descriptions, so
    the model's routing text is unchanged; a graph_id of the same name on URL
    (GRAPH, or ASYNC.graph, for every spec when set)."""
    from deepagents import AsyncSubAgent

    from inquest.agent import SUBAGENTS

    graph = graph or ASYNC.graph
    return [
        AsyncSubAgent(
            name=s["name"],
            description=s["description"],
            graph_id=graph or s["name"],
            url=url,
        )
        for s in SUBAGENTS
    ]


# ---- the server graphs -------------------------------------------------------


def parent_thread(config: Mapping[str, Any] | None) -> str:
    """The parent's thread id a task's run carries: deepagents' parent reference in
    `configurable`, else the task thread's `parent_thread_id` metadata."""
    config = config or {}
    ref = (config.get("configurable") or {}).get("deepagents_parent") or {}
    return str(
        ref.get("thread_id") or (config.get("metadata") or {}).get("parent_thread_id") or ""
    )


def incident_of(thread_id: str) -> tuple[str, str] | None:
    """(tenant, incident) from a routed thread id, `{tenant}:{incident}:{run}`."""
    parts = thread_id.split(":")
    return (parts[0], parts[1]) if len(parts) == 3 and parts[1] else None


class SeedBundle(AgentMiddleware):
    """Puts the incident bundle in the subagent's own state files before its first
    model call, as `initial_state` does for the main agent."""

    def __init__(self, bundle: Mapping[str, str]) -> None:
        super().__init__()
        self.bundle = dict(bundle)

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        from deepagents.backends.utils import create_file_data

        files = state.get("files") or {}
        if not self.bundle or any(p.startswith("/incident/") for p in files):
            return None
        return {
            "files": {
                f"/incident/{p}": create_file_data(t) for p, t in self.bundle.items()
            }
        }


class Stamp(AgentMiddleware):
    """Measurement harness on the server graphs: each model reply gets the wall time
    it arrived, so a call can be dated against the parent's answer."""

    def _stamp(self, response: Any) -> Any:
        for m in getattr(response, "result", None) or []:
            if isinstance(m, AIMessage):
                m.response_metadata[STAMP] = time.time()
        return response

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return self._stamp(handler(request))

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        return self._stamp(await handler(request))


# create_deep_agent reads the process-wide harness profile registry; two runs on
# two worker threads must not interleave their switch and restore.
_BUILD = threading.Lock()


def _server_model(config: Mapping[str, Any] | None) -> BaseChatModel:
    from inquest.cli import DEFAULT_MODEL, _offline_client, model_factory

    name = os.environ.get(MODEL_VAR) or DEFAULT_MODEL
    executing = bool(((config or {}).get("configurable") or {}).get("__is_for_execution__"))
    if not executing:
        # The server also builds a graph to read a thread or draw a schema; that
        # build never calls the model.
        return _offline_client(name)  # type: ignore[no-any-return]
    return model_factory(name)()


def _arm_layers(model: BaseChatModel) -> list[AgentMiddleware]:
    """The subagent layers of the arm the server runs for (the context budget
    profile and the provenance middleware on Inquest's async arms)."""
    from inquest.diff import ARMS

    arm = ARMS.get(os.environ.get(ARM_VAR) or "async")
    if arm is None or arm.context is None:
        return []
    return list(arm.context(model, None)[1])


def server_graph(
    name: str,
    config: Mapping[str, Any] | None = None,
    *,
    model: BaseChatModel | None = None,
    layers: Sequence[AgentMiddleware] | None = None,
) -> Any:
    """One specialist as a server graph: a deep agent with its prompt and its tools,
    no subagents, the general-purpose subagent removed, the measurement harness's
    stamp and retry, a 200-call guard (the watchdog's number), the arm's subagent
    layers, and the bundle seeded from the parent's thread id."""
    from deepagents import create_deep_agent
    from langchain.agents.middleware import ModelCallLimitMiddleware

    from inquest.agent import SUBAGENTS
    from inquest.delegate import no_general_purpose
    from inquest.fixtures import load_bundle
    from inquest.measure import retry
    from inquest.tools import read_tools
    from inquest.watchdog import MAX_MODEL_CALLS

    spec = next(s for s in SUBAGENTS if s["name"] == name)
    found = incident_of(parent_thread(config))
    bundle = load_bundle(found[1], tenant=found[0]) if found else {}
    model = model or _server_model(config)
    # With no parent thread (the server also builds a graph to read a thread's
    # state) the tools are bound to an empty bundle and nothing is seeded.
    reads = read_tools(bundle or NO_BUNDLE)
    stack: list[Any] = [
        Stamp(),
        retry(),
        ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS),
        *(_arm_layers(model) if layers is None else layers),
        SeedBundle(bundle),
    ]
    with _BUILD, no_general_purpose(model):
        return create_deep_agent(
            model=model,
            tools=[reads[t] for t in spec["tools"]],
            system_prompt=spec["system_prompt"],
            subagents=[],
            middleware=stack,
            name=name,
        )


def log_analyst(config: Any) -> Any:
    return server_graph("log-analyst", config)


def deploy_historian(config: Any) -> Any:
    return server_graph("deploy-historian", config)


def metrics_reader(config: Any) -> Any:
    return server_graph("metrics-reader", config)


# ---- the drill's worker: no model, no key ----------------------------------

# What each scripted call reports as its usage, so the drill can price a tail.
DRILL_USAGE = {"input_tokens": 4_000, "output_tokens": 120, "total_tokens": 4_120}


def _drill_seconds(text: str) -> float:
    """`wait 6` in a task description waits six seconds; no number waits one."""
    from itertools import pairwise

    for a, b in pairwise(text.split()):
        if a == "wait":
            with contextlib.suppress(ValueError):
                return float(b)
    return 1.0


class DrillModel(BaseChatModel):
    """A scripted model for the async drill, on the server and in this process: its
    replies in order (an AIMessage, or a function of the messages it is sent that
    returns one), each after DELAYS[i] seconds and each with DRILL_USAGE. It has no
    streaming path, so a streamed run (as the server runs every graph) gets each
    reply whole, usage included. SEEN keeps the text of every prompt it was sent."""

    replies: list[Any]
    delays: list[float] = Field(default_factory=list)
    index: int = 0
    seen: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "inquest-drill"

    def bind_tools(self, tools: Any, **kwargs: Any) -> DrillModel:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        from langchain_core.outputs import ChatGeneration, ChatResult

        i = self.index
        self.index += 1
        self.seen = [*self.seen, [str(getattr(m, "text", m)) for m in messages]]
        if i < len(self.delays) and self.delays[i]:
            time.sleep(self.delays[i])
        reply = self.replies[min(i, len(self.replies) - 1)]
        if callable(reply):
            reply = reply(messages)
        message = reply.model_copy(update={"usage_metadata": dict(DRILL_USAGE)})
        return ChatResult(generations=[ChatGeneration(message=message)])


def drill_worker(config: Any = None) -> Any:
    """A scripted deep agent: one call asks for `pause`, the tool sleeps for the
    seconds the description names, a second call reports. Each call reports
    DRILL_USAGE; nothing is sent to a model. Its run is cancellable at each step."""
    from deepagents import create_deep_agent
    from langchain_core.tools import tool

    from inquest.delegate import no_general_purpose

    @tool
    async def pause(runtime: ToolRuntime) -> str:
        """Wait as long as the task says."""
        import asyncio

        first = (runtime.state.get("messages") or [None])[0]
        seconds = _drill_seconds(str(getattr(first, "content", "")))
        # Asleep without blocking: the dev server runs every graph on one shared
        # event loop, and a blocking wait would stall every other request.
        await asyncio.sleep(seconds)
        return f"waited {seconds:g}s"

    model = DrillModel(
        replies=[
            AIMessage(content="", tool_calls=[{"name": "pause", "args": {}, "id": "p1"}]),
            AIMessage(content="drill-worker report: done"),
        ]
    )
    with _BUILD, no_general_purpose(model):
        return create_deep_agent(
            model=model,
            tools=[pause],
            system_prompt="You are drill-worker.",
            subagents=[],
            middleware=[Stamp()],
            name=DRILL_GRAPH,
        )


# ---- the local server's lifecycle -----------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/ok", timeout=2) as r:
            return bool(r.status == 200)
    except OSError:
        return False


def server_env(arm: str, model: str) -> dict[str, str]:
    """The server's environment: tracing off, no LangSmith key, the arm and model
    its graphs build with. The model key Inquest reads is the only key it gets."""
    env = dict(os.environ)
    for key in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "LANGGRAPH_API_KEY"):
        env.pop(key, None)
    env.update(
        {
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
            ARM_VAR: arm,
            MODEL_VAR: model,
            "PYTHONUTF8": "1",
        }
    )
    return env


def server_command(port: int, jobs: int = JOBS_PER_WORKER) -> list[str]:
    return [
        sys.executable, "-m", "langgraph_cli", "dev",
        "--config", str(CONFIG),
        "--host", "127.0.0.1", "--port", str(port),
        "--no-browser", "--no-reload",
        "--n-jobs-per-worker", str(jobs),
        "--allow-blocking",
    ]


@dataclass
class LocalServer:
    """A `langgraph dev` server this process started, in a fresh working folder (the
    dev server flushes its threads there, so a new folder is a server with no
    threads)."""

    url: str
    process: subprocess.Popen[bytes]
    folder: Path
    log: Path

    def stop(self) -> None:
        if self.process.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                self.process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=15)


def start_server(
    arm: str = "async",
    model: str | None = None,
    *,
    port: int | None = None,
    jobs: int = JOBS_PER_WORKER,
    timeout: float = 120.0,
) -> LocalServer:
    """Start `langgraph dev` on a free port and wait for its /ok."""
    from inquest.cli import DEFAULT_MODEL

    try:
        import langgraph_api  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "the local Agent Server is not installed: run `uv sync --group async`"
        ) from exc
    port = port or free_port()
    folder = Path(tempfile.mkdtemp(prefix="inquest-server-"))
    log = folder / "server.log"
    with log.open("wb") as out:
        process = subprocess.Popen(
            server_command(port, jobs),
            cwd=folder,
            env=server_env(arm, model or DEFAULT_MODEL),
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    server = LocalServer(f"http://127.0.0.1:{port}", process, folder, log)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _ok(server.url):
            return server
        if process.poll() is not None:
            break
        time.sleep(0.5)
    server.stop()
    tail = log.read_text(encoding="utf-8", errors="replace")[-2000:]
    raise RuntimeError(f"the local server did not start; its log ends:\n{tail}")


@contextlib.contextmanager
def local_server(
    arm: str = "async", model: str | None = None, *, jobs: int = JOBS_PER_WORKER
) -> Iterator[LocalServer]:
    """One server for one command: started, pointed at by ASYNC.url, stopped."""
    server = start_server(arm, model, jobs=jobs)
    before = ASYNC.url
    ASYNC.url = server.url
    try:
        yield server
    finally:
        ASYNC.url = before
        server.stop()


# ---- the harness settle and the read-back ------------------------------------


def _epoch(stamp: Any) -> float:
    if not stamp:
        return 0.0
    return datetime.fromisoformat(str(stamp)).timestamp()


def task_threads(client: Any, parent: str) -> list[dict[str, Any]]:
    """The server's registry of a parent's tasks: every thread whose metadata names
    PARENT, whether or not the parent ever recorded it."""
    return list(
        client.threads.search(metadata={"parent_thread_id": parent}, limit=1000)
    )


def live_runs(client: Any, thread_id: str) -> list[dict[str, Any]]:
    return list(client.runs.list(thread_id=thread_id, limit=100))


def unfinished(client: Any, parent: str) -> list[tuple[str, str]]:
    """(thread, run) for every run under PARENT's tasks that is pending or running."""
    out = []
    for t in task_threads(client, parent):
        for r in live_runs(client, t["thread_id"]):
            if r["status"] in UNFINISHED:
                out.append((t["thread_id"], r["run_id"]))
    return out


def cancel_all(client: Any, runs: Sequence[tuple[str, str]]) -> list[str]:
    """Cancel each run; the threads whose runs were cancelled."""
    done = []
    for thread_id, run_id in runs:
        with contextlib.suppress(Exception):
            client.runs.cancel(thread_id, run_id, wait=False, action="interrupt")
            done.append(thread_id)
    return done


@dataclass
class Settled:
    """What the settle found: each task's status at the answer, which it reaped,
    and how long it waited."""

    at_answer: dict[str, str] = field(default_factory=dict)
    reaped: list[str] = field(default_factory=list)
    waited: float = 0.0


def settle(
    url: str,
    parent: str,
    *,
    timeout: float = SETTLE_SECONDS,
    poll: float = POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> Settled:
    """Wait until every task the server lists under PARENT has finished, up to
    TIMEOUT, then cancel what is left ("reaped by harness")."""
    from langgraph_sdk import get_sync_client

    client = get_sync_client(url=url, headers={"x-auth-scheme": "langsmith"})
    out = Settled()
    for t in task_threads(client, parent):
        runs = live_runs(client, t["thread_id"])
        out.at_answer[t["thread_id"]] = runs[0]["status"] if runs else "none"
    started = time.monotonic()
    left = unfinished(client, parent)
    while left and time.monotonic() - started < timeout:
        sleep(poll)
        left = unfinished(client, parent)
    out.waited = round(time.monotonic() - started, 1)
    if left:
        out.reaped = sorted(set(cancel_all(client, left)))
        # The cancel is a request: give the runs their next step to stop on.
        for _ in range(30):
            if not unfinished(client, parent):
                break
            sleep(poll)
    return out


def _calls(messages: Sequence[Mapping[str, Any]], answered_at: float) -> list[dict[str, Any]]:
    calls = []
    for m in messages:
        if m.get("type") != "ai":
            continue
        # The server's thread state can carry the usage under additional_kwargs,
        # with the top-level field None (langgraph-api at the pin).
        usage = (
            m.get("usage_metadata")
            or (m.get("additional_kwargs") or {}).get("usage_metadata")
            or {}
        )
        details = usage.get("input_token_details") or {}
        write = int(details.get("cache_creation") or 0) + sum(
            int(details.get(k) or 0)
            for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
        )
        at = float((m.get("response_metadata") or {}).get(STAMP) or 0.0)
        calls.append(
            {
                "input_tokens": int(usage.get("input_tokens", 0)),
                "output_tokens": int(usage.get("output_tokens", 0)),
                "cache_read": int(details.get("cache_read") or 0),
                "cache_write": write,
                "at": round(at, 3),
                "after_answer": bool(at and at > answered_at),
            }
        )
    return calls


def read_back(
    url: str,
    parent: str,
    answered_at: float,
    settled: Settled,
    *,
    model: str,
    main_messages: Sequence[Any] = (),
    policy_cancels: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Each task under PARENT as the record keeps it: agent, launch time, status at
    the answer and at the end, who ended it, its model calls dated against the
    answer and priced before and after it, and whether its result ever reached
    the main agent's model."""
    from langgraph_sdk import get_sync_client

    from inquest.records import RATES, Rate, _call_cost

    client = get_sync_client(url=url, headers={"x-auth-scheme": "langsmith"})
    rate = RATES.get(model, Rate(0.0, 0.0))
    seen, cancelled_by_model = delivered(main_messages)
    out = []
    for t in task_threads(client, parent):
        tid = t["thread_id"]
        runs = sorted(live_runs(client, tid), key=lambda r: str(r.get("created_at")))
        state = client.threads.get_state(tid)
        values = state.get("values") if isinstance(state, dict) else None
        messages = (values or {}).get("messages") or [] if isinstance(values, dict) else []
        calls = _calls(messages, answered_at)
        final = runs[-1]["status"] if runs else "none"
        if tid in settled.reaped:
            ended = "reaped by harness"
        elif tid in policy_cancels:
            ended = "cancelled by policy"
        elif tid in cancelled_by_model:
            ended = "cancelled by the model"
        else:
            ended = "itself"

        def price(cs: Sequence[Mapping[str, Any]]) -> float:
            return round(
                sum(
                    _call_cost(rate, c["input_tokens"], c["output_tokens"], c["cache_read"], c["cache_write"])
                    for c in cs
                ),
                6,
            )

        out.append(
            {
                "task_id": tid,
                "agent": str((t.get("metadata") or {}).get("subagent_name", "")),
                "launched_at": round(_epoch(t.get("created_at")), 3),
                "runs": [
                    {
                        "status": r["status"],
                        "created_at": round(_epoch(r.get("created_at")), 3),
                        "ended_at": round(_epoch(r.get("updated_at")), 3),
                    }
                    for r in runs
                ],
                "status_at_answer": settled.at_answer.get(tid, "unknown"),
                "final_status": final,
                "ended_by": ended,
                "calls": calls,
                "before_usd": price([c for c in calls if not c["after_answer"]]),
                "after_usd": price([c for c in calls if c["after_answer"]]),
                "read": tid in seen,
            }
        )
    return sorted(out, key=lambda x: x["launched_at"])


def delivered(messages: Sequence[Any]) -> tuple[set[str], set[str]]:
    """From the main agent's final messages: the tasks whose finished result reached
    its model (a check that returned it, or a notification that carried it), and
    the tasks the model cancelled."""
    from langchain_core.messages import ToolMessage

    from inquest.provenance import _text

    calls: dict[str, tuple[str, str]] = {}
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            calls[tc["id"]] = (tc["name"], str((tc.get("args") or {}).get("task_id", "")))
    seen: set[str] = set()
    cancelled: set[str] = set()
    for m in messages:
        if isinstance(m, ToolMessage):
            name, task = calls.get(m.tool_call_id, ("", ""))
            text = _text(m)
            if name == "check_async_task" and '"status": "success"' in text:
                seen.add(task)
            if name == "cancel_async_task" and "Cancelled" in text:
                cancelled.add(task)
            continue
        event = notification_event(m)
        if event and event.get("status") == "success":
            seen.add(str(event.get("task_id", "")))
    return seen, cancelled


def notification_event(message: Any) -> dict[str, Any] | None:
    """The task event a harness notification carries; None for any other message."""
    from deepagents.middleware.async_subagents import _notification_event

    if getattr(message, "type", "") != "human":
        return None
    event = _notification_event(message)
    return dict(event) if event else None


def peak(tasks: Sequence[Mapping[str, Any]]) -> int:
    """The most task runs pending or running at one time, from their start and end
    times on the server."""
    edges = []
    for t in tasks:
        for r in t.get("runs") or []:
            if r["created_at"] and r["ended_at"]:
                edges += [(r["created_at"], 1), (r["ended_at"], -1)]
    now = top = 0
    for _, step in sorted(edges, key=lambda e: (e[0], e[1])):
        now += step
        top = max(top, now)
    return top


def dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)
