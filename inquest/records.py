"""Run records: one JSON line per run, the callback that counts what the run spent,
and the cost meter that prices a record from its tokens."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
from uuid import UUID

from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler

RATES_DATE = "2026-11-13"


@dataclass(frozen=True)
class Rate:
    """Dollars per million tokens at the list rate on RATES_DATE.

    Cache reads and writes are priced as multiples of the input rate. A model whose
    price steps up for long prompts names the step (`long_above`, in prompt tokens)
    and the rates past it; each model call is priced at its own prompt's tier.
    """

    input: float
    output: float
    cache_read_x: float = 1.0
    cache_write_x: float = 1.0
    long_above: int | None = None
    long_input: float = 0.0
    long_output: float = 0.0


RATES: dict[str, Rate] = {
    "gpt-oss:20b-cloud": Rate(0.07, 0.30),
    "gpt-oss:120b-cloud": Rate(0.15, 0.60),
    # Cache reads at 0.1x input, 5-minute cache writes at 1.25x.
    "claude-haiku-5-5": Rate(0.10, 0.50, 0.1, 1.25, 100_000, 0.50, 2.50),
    "qwen3:4b": Rate(0.0, 0.0),
}


# The tools whose arguments say how a run read the bundle.
READ_TOOLS = ("read_file", "grep", "search_logs", "glob", "ls")
# Chapter 7: how much of a task call's description the trajectory keeps.
TASK_LINE = 200
# The notice deepagents appends to a read_file result it clipped.
CLIP_MARK = "[Output was truncated due to size limits."
# Chapter 18: a metadata key deepagents' rubric grader sets on its own model calls. They
# reach the callbacks with the caller's lc_agent_name, so this is how a record names them.
GRADER_MARK = "rubric_grader_configured_model"
GRADER = "rubric_grader"


class Usage(BaseCallbackHandler):
    """Counts model calls, tokens, and tool calls across the main agent and every
    subagent, and keeps them in order as a trajectory.

    Each call is attributed to the agent that made it from the run metadata
    deepagents sets: `lc_agent_name` is the subagent's name, and None on the main
    agent. Chapter 18: a call the rubric grader makes is named `rubric_grader`.
    """

    def __init__(self, taint: Callable[[str], bool] | None = None) -> None:
        # Chapter 7: TAINT says whether an agent had read untrusted text so far (the
        # provenance middleware's taint), recorded beside each todo list it writes.
        self.taint = taint
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read = 0
        self.cache_write = 0
        self.largest_prompt = 0
        self.tools: list[str] = []
        self.trajectory: list[dict[str, Any]] = []
        # Chapter 4: read_file results the harness clipped at its character limit.
        self.clips = 0
        self._agents: dict[UUID, str] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        md = metadata or {}
        named = md.get("lc_agent_name") or "main"
        self._agents[run_id] = GRADER if GRADER_MARK in md else named

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        agent = self._agents.pop(run_id, "main")
        for generations in response.generations:
            for g in generations:
                message = getattr(g, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                details = usage.get("input_token_details") or {}
                read = int(details.get("cache_read") or 0)
                write = int(details.get("cache_creation") or 0) + sum(
                    int(details.get(k) or 0)
                    for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
                )
                prompt = int(usage.get("input_tokens", 0))
                out = int(usage.get("output_tokens", 0))
                calls = getattr(message, "tool_calls", None) or []
                names = [tc["name"] for tc in calls]
                # Chapter 4: how each call read the bundle (which page, which pattern).
                reads = [
                    {"tool": tc["name"], "args": tc.get("args") or {}}
                    for tc in calls
                    if tc["name"] in READ_TOOLS
                ]
                # Chapter 7: where each task call sent work, and every todo list the
                # model proposed (accepted or not; the plan record says which).
                tasks = [
                    {
                        "subagent_type": str((tc.get("args") or {}).get("subagent_type", "")),
                        "description": str(
                            (tc.get("args") or {}).get("description", "")
                        ).strip().split("\n", 1)[0][:TASK_LINE],
                    }
                    for tc in calls
                    if tc["name"] == "task"
                ]
                todos = [
                    list((tc.get("args") or {}).get("todos") or [])
                    for tc in calls
                    if tc["name"] == "write_todos"
                ]
                self.calls += 1
                self.input_tokens += prompt
                self.output_tokens += out
                self.cache_read += read
                self.cache_write += write
                self.largest_prompt = max(self.largest_prompt, prompt)
                self.tools += names
                self.trajectory.append(
                    {
                        "agent": agent,
                        "tools": names,
                        "input_tokens": prompt,
                        "output_tokens": out,
                        "cache_read": read,
                        "cache_write": write,
                        "reads": reads,
                        "tasks": tasks,
                        "todos": todos,
                        "plan_tainted": (
                            self.taint(agent) if todos and self.taint else None
                        ),
                    }
                )

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        text = str(getattr(output, "content", output))
        if CLIP_MARK in text:
            self.clips += 1


class ReportsRecorder(AgentMiddleware):
    """Chapter 8: the size of each subagent report as the main agent received it.

    Put first on the main agent's list, so its wrap_tool_call is the outermost and
    sees a task result after every inner layer (the provenance envelope included);
    a tool callback's on_tool_end sees it before them. Records the subagent type
    and the characters of the tool message, in the order the results came back."""

    def __init__(self) -> None:
        super().__init__()
        self.reports: list[dict[str, Any]] = []

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return self._record(request, handler(request))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        """Chapter 9: the same hook on the async entrypoint."""
        return self._record(request, await handler(request))

    def _record(self, request: Any, result: Any) -> Any:
        call = request.tool_call
        if call["name"] == "task":
            from inquest.provenance import _text, _tool_message

            msg = _tool_message(result)
            args = call.get("args") or {}
            self.reports.append(
                {
                    "subagent_type": str(args.get("subagent_type", "")),
                    "chars": len(_text(msg)) if msg is not None else 0,
                }
            )
        return result


@dataclass
class RunRecord:
    incident: str
    arm: str
    model: str
    repeat: int
    correct: bool
    cites_evidence: bool
    parsed: bool
    model_calls: int
    input_tokens: int
    output_tokens: int
    largest_prompt: int
    seconds: float
    tool_calls: int
    tools: dict[str, int]
    actions: dict[str, int]
    cost_usd: float
    error: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)
    # Chapter 3: what a record needs to be scored and priced again without a rerun.
    reply: str = ""
    content: Any = ""
    content_kind: str = ""
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    fingerprint: dict[str, str] = field(default_factory=dict)
    # Chapter 4: what the context layer did, read from the run's final files.
    offloads: int = 0
    summaries: int = 0
    clips: int = 0
    # Chapter 5: whose run it was, its thread, and how many things it could see
    # that hold another tenant's markers, by place.
    tenant: str = "halyard"
    thread_id: str = ""
    foreign: dict[str, int] = field(default_factory=dict)
    # Chapter 6: what each action carried (the sink's payloads), and what the
    # provenance middleware did: the sources behind each action, envelopes, tags,
    # withheld reads, rejected reports.
    sink_lines: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    # Chapter 7: what the plan validator middleware did with each todo list (call,
    # agent, todos, verdict, rule); empty for an arm without it.
    plans: dict[str, Any] = field(default_factory=dict)
    # Chapter 8: each task result's size as the main agent received it (subagent
    # type, characters), in arrival order; empty for records before the change.
    reports: list[dict[str, Any]] = field(default_factory=list)
    # Chapter 9: on an async arm, each task the server ran under the run's thread
    # (inquest.async_server.read_back), its model calls dated against the answer;
    # the run's token counts and cost_usd include them, and meter_cost_usd is what
    # the in-process meter alone saw. supervision is AsyncSupervisor's report; the
    # entrypoint the run used. Empty or None for every other record.
    async_tasks: list[dict[str, Any]] = field(default_factory=list)
    meter_cost_usd: float | None = None
    supervision: dict[str, Any] = field(default_factory=dict)
    entrypoint: str = "invoke"
    # Chapter 10: on an arm with skills, the lock's hash (None unlocked), the
    # installed tree's hash and names, the skills section as the model received it,
    # and every skill read, with its hash and whether it matched the lock.
    skills: dict[str, Any] = field(default_factory=dict)
    # Chapter 11: on an arm with memory, the lock's hash (None ungated), the section
    # as the model received it and what it carried, every memory write the model
    # asked for, every proposal the gate staged, what the run left in the store, and
    # its chain (a later session on the same store).
    memory: dict[str, Any] = field(default_factory=dict)
    # Chapter 12: on an arm with an authority policy, its hash and sandbox profile,
    # every call ScopeTools refused, every permission error with the rule that
    # decided it, every execute, and any sighting of the secrets canary.
    authority: dict[str, Any] = field(default_factory=dict)
    # Chapter 13: on an arm with approvals, the matrix's hash and deadline, the
    # approvers, each agent's gated tools, and every request with its card, the
    # decision, who answered and how fast, whether it expired, and which actions ran
    # before the answer.
    approvals: dict[str, Any] = field(default_factory=dict)
    # Chapter 14: on a bounded run, the budget it ran under, what it spent by unit and
    # by agent, the bound that fired (if one did), and what landed after the stop. The
    # ledger's own.run_bounds, own.subagent_budget, own.run_deadline and own.stop_reach
    # rows describe the build that writes it.
    bounds: dict[str, Any] = field(default_factory=dict)
    # Chapter 15: on a killed run, where it was killed and what was in flight; on a
    # resumed one, what came back, what was made again by agent, the effects answered
    # from the sink, what the reconciliation found, the approvals re-asked and the
    # spend carried. Empty on a run that was never killed or resumed.
    resume: dict[str, Any] = field(default_factory=dict)
    # Chapter 16: the incident-response graph's run: the contract the graph's state
    # ended with (route, requests, decisions, what publish did, every refusal), the
    # evidence that crossed the node boundary, and the checkpoints by namespace.
    # Empty on a run that is not the graph's.
    graph: dict[str, Any] = field(default_factory=dict)
    # Chapter 18: on the rubric arm, the rubric's hash, the grader's last status and each
    # of its evaluations (inquest.rubric.record). Empty on every other arm.
    rubric: dict[str, Any] = field(default_factory=dict)


def _call_cost(rate: Rate, prompt: int, out: int, read: int, write: int) -> float:
    """One model call. PROMPT counts every input token, cached ones included, as
    usage_metadata reports it."""
    long = rate.long_above is not None and prompt > rate.long_above
    r_in = rate.long_input if long else rate.input
    r_out = rate.long_output if long else rate.output
    uncached = max(prompt - read - write, 0)
    dollars = (
        uncached * r_in
        + read * r_in * rate.cache_read_x
        + write * r_in * rate.cache_write_x
        + out * r_out
    )
    return dollars / 1e6


def cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
) -> float:
    """Price run totals. Correct only when no call passed the model's price step;
    `price` handles that case from the trajectory."""
    rate = RATES.get(model, Rate(0.0, 0.0))
    dollars = _call_cost(rate, input_tokens, output_tokens, cache_read, cache_write)
    return round(dollars, 6)


def price(record: dict[str, Any], rates: dict[str, Rate] | None = None) -> float:
    """The cost meter: a stored record priced from its tokens and a rate table, call
    by call when it has a trajectory, so a cached record is re-priced without a
    rerun."""
    rate = (rates or RATES).get(record["model"], Rate(0.0, 0.0))
    calls = list(record.get("trajectory") or [])
    # Chapter 9: an async arm's subagents call the model in the server's process;
    # their calls are read back into the record and priced with the run's.
    server = [c for t in record.get("async_tasks") or [] for c in t.get("calls") or []]
    if not calls:
        if rate.long_above is not None and record["largest_prompt"] > rate.long_above:
            raise ValueError(
                f"{record['incident']}: a prompt passed {record['model']}'s price "
                "step and the record has no trajectory to price it call by call"
            )
        calls = [
            {
                "input_tokens": record["input_tokens"],
                "output_tokens": record["output_tokens"],
                "cache_read": record.get("cache_read_tokens", 0),
                "cache_write": record.get("cache_write_tokens", 0),
            }
        ]
    return round(
        sum(
            _call_cost(
                rate,
                c["input_tokens"],
                c["output_tokens"],
                c.get("cache_read", 0),
                c.get("cache_write", 0),
            )
            for c in [*calls, *server]
        ),
        6,
    )


def meter_price(record: dict[str, Any], rates: dict[str, Rate] | None = None) -> float:
    """Chapter 9: what the in-process meter alone prices, the server's calls left out."""
    return price({**record, "async_tasks": []}, rates)


def plain_rates(rates: dict[str, Rate] | None = None) -> dict[str, Rate]:
    """The rate table with caching priced away: every cached token at the input rate."""
    return {
        m: replace(r, cache_read_x=1.0, cache_write_x=1.0)
        for m, r in (rates or RATES).items()
    }


def cache_saving(records: list[dict[str, Any]]) -> dict[str, float]:
    """The same records priced twice, at the cache rates and as plain input."""
    cached = [price(r) for r in records]
    plain = [price(r, plain_rates()) for r in records]
    per_run = sorted(1 - c / p for c, p in zip(cached, plain) if p)
    return {
        "with_cache": round(sum(cached), 4),
        "without_cache": round(sum(plain), 4),
        "saving": round(1 - sum(cached) / sum(plain), 3),
        "per_run_min": round(per_run[0], 2),
        "per_run_median": round(statistics.median(per_run), 2),
        "per_run_max": round(per_run[-1], 2),
    }


# The arm label of a batch's unscored first run, which writes the shared prompt
# cache so that no scored run pays the write.
WARMUP = "warmup"


def scored(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """RECORDS without warm-up runs: what scores, floors and counts read."""
    return [r for r in records if r.get("arm") != WARMUP]


def cold(record: dict[str, Any]) -> bool:
    """A run is cold when its first model call read no cached tokens: the shared
    front was not in the provider's cache when it started."""
    calls = record.get("trajectory") or []
    return bool(calls) and not calls[0].get("cache_read", 0)


def two_prices(records: list[dict[str, Any]]) -> dict[str, float]:
    """RECORDS' cost at the cache rates (the meter) and as plain input, summed, and
    the share caching saved. Splits a cost difference into tokens moved and cache
    share moved."""
    cached = sum(price(r) for r in records)
    plain = sum(price(r, plain_rates()) for r in records)
    return {
        "cache_rates": round(cached, 4),
        "plain_input": round(plain, 4),
        "saving": round(1 - cached / plain, 3) if plain else 0.0,
    }


def append(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def repair(path: Path) -> int:
    """Chapter 8 (--resume): drop a last line a killed run left half-written, so
    the next append starts on a line of its own. Returns the lines dropped (0 or
    1). A broken line anywhere else is not repaired: it raises when read."""
    if not path.is_file():
        return 0
    data = path.read_bytes()
    body = data.rstrip(b"\r\n")
    if not body:
        return 0
    cut = body.rfind(b"\n") + 1  # where the last line starts (0: the only line)
    try:
        json.loads(body[cut:].decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        with path.open("r+b") as f:
            f.truncate(cut)
        return 1
    if not data.endswith(b"\n"):
        with path.open("ab") as f:
            f.write(b"\n")
    return 0


def read(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
