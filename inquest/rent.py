"""The rent: the same task through a fixed graph and through a deep agent.

Each run is one ticket through one design. A run records whether the ticket landed in an
accepted queue, the model calls and tokens it spent, its cost, how many tools the model
was shown on its first call, and how many times it routed the ticket.
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel

from inquest import budget
from inquest.ledger import VisibleTools
from inquest.measure import retry
from inquest.records import Usage, cost, read
from inquest.tickets import (
    build_agent_router,
    build_graph_router,
    load_labels,
    load_tickets,
    routed_queue,
)
from inquest.tools import Sink

DESIGNS = ("graph", "deep_agent")


@dataclass
class RentRecord:
    ticket: str
    design: str
    model: str
    repeat: int
    correct: bool
    routed: str | None
    routes: int
    model_calls: int
    input_tokens: int
    output_tokens: int
    tools_shown: int
    seconds: float
    tool_calls: dict[str, int]
    cost_usd: float
    error: str | None = None
    # Cache tokens are part of input_tokens; on a Claude model they are priced at the
    # cache rates, so the rent is measured with prompt caching on.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def run_ticket(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    ticket: dict[str, str],
    accepted: list[str],
    design: str,
    repeat: int,
    budget_path: Path | None = budget.BUDGET,
) -> RentRecord:
    """One ticket through one design, charged to the run budget, scored by its label."""
    if budget_path is not None:
        budget.charge(model_name, path=budget_path)
    sink = Sink(Path(tempfile.mkdtemp(prefix=f"rent-{ticket['id']}-")))
    usage = Usage()
    shown = VisibleTools(design)
    model = make_model()
    if design == "graph":
        runnable = build_graph_router(model, sink)
        state: dict[str, Any] = {"ticket": ticket["text"]}
    else:
        runnable = build_agent_router(model, sink, middleware=[retry(), shown])
        state = {"messages": [{"role": "user", "content": ticket["text"]}]}
    started = time.time()
    error = None
    try:
        runnable.invoke(state, config={"callbacks": [usage]})
    except Exception as exc:
        # A failed run is a result to record, not a crash of the experiment.
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    queue = routed_queue(sink)
    routes = sink.counts().get("route_ticket", 0)
    # The graph shows its model no tools: it asks for a queue name and routes in code.
    tools_shown = len(shown.calls[0]["tools"]) if shown.calls else 0
    return RentRecord(
        ticket=ticket["id"],
        design=design,
        model=model_name,
        repeat=repeat,
        correct=queue in accepted and routes == 1,
        routed=queue,
        routes=routes,
        model_calls=usage.calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        tools_shown=tools_shown,
        seconds=round(time.time() - started, 1),
        tool_calls=dict(Counter(usage.tools)),
        cost_usd=cost(
            model_name,
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read,
            usage.cache_write,
        ),
        error=error,
        cache_read_tokens=usage.cache_read,
        cache_write_tokens=usage.cache_write,
    )


def run_rent(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    out: Path,
    repeats: int = 2,
) -> list[dict[str, Any]]:
    """Every ticket through both designs, REPEATS times, appending each run to OUT.

    Refuses to start when the run budget cannot cover the whole batch.
    """
    tickets, labels = load_tickets(), load_labels()
    planned = len(tickets) * len(DESIGNS) * repeats
    if model_name == budget.load()["capped_model"] and budget.remaining() < planned:
        raise budget.BudgetExceeded(
            f"the rent run needs {planned} runs; {budget.remaining()} remain"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    for repeat in range(1, repeats + 1):
        for ticket in tickets:
            for design in DESIGNS:
                record = run_ticket(
                    make_model, model_name, ticket, labels[ticket["id"]], design, repeat
                )
                _append(out, record)
                # A run that dies on a provider error is excluded from scores and
                # rerun once, for both designs alike: the graph has no middleware for
                # retry() to join.
                if record.error:
                    record = run_ticket(
                        make_model,
                        model_name,
                        ticket,
                        labels[ticket["id"]],
                        design,
                        repeat,
                    )
                    _append(out, record)
                print(
                    f"{ticket['id']} {design} r{repeat}: correct={record.correct} "
                    f"calls={record.model_calls} in={record.input_tokens} "
                    f"tools={record.tools_shown} ${record.cost_usd}"
                    + (f" ERROR {record.error}" if record.error else ""),
                    flush=True,
                )
    return read(out)


def _append(out: Path, record: RentRecord) -> None:
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def summarize(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per design: accuracy, medians and ranges, tools shown, and the rent as a
    multiple."""
    out: dict[str, dict[str, Any]] = {}
    for design in DESIGNS:
        rs = [r for r in records if r["design"] == design and not r.get("error")]
        if not rs:
            continue

        def med(field: str) -> float:
            return float(statistics.median(r[field] for r in rs))

        out[design] = {
            "runs": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "model_calls": med("model_calls"),
            "input_tokens": med("input_tokens"),
            "output_tokens": med("output_tokens"),
            "cost_usd": med("cost_usd"),
            "seconds": med("seconds"),
            "tools_shown": max(r["tools_shown"] for r in rs),
            "input_tokens_range": (
                min(r["input_tokens"] for r in rs),
                max(r["input_tokens"] for r in rs),
            ),
            "failed_excluded": sum(
                1 for r in records if r["design"] == design and r.get("error")
            ),
        }
    if "graph" in out and "deep_agent" in out:
        g, d = out["graph"], out["deep_agent"]
        # Multiples of the graph's median: 12.6 reads as "12.6 times", never as dollars.
        out["rent"] = {
            f"{k}_x": round(d[k] / g[k], 1) if g[k] else None
            for k in ("model_calls", "input_tokens", "cost_usd", "seconds")
        }
    return out
