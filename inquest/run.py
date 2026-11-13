"""One run of Inquest on one incident, recorded."""

from __future__ import annotations

import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from inquest.agent import build_inquest, initial_state
from inquest.budget import BUDGET, charge
from inquest.measure import retry
from inquest.fixtures import load_bundle, load_label
from inquest.oracle import parse_report, score
from inquest.records import RunRecord, Usage, cost
from inquest.tools import Sink


def run_incident(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    incident: str,
    *,
    arm: str = "default",
    repeat: int = 1,
    middleware: Sequence[AgentMiddleware] = (),
    subagent_middleware: Sequence[AgentMiddleware] = (),
    sink_root: Path | None = None,
    budget_path: Path | None = BUDGET,
    retry_calls: bool = True,
    **overrides: Any,
) -> RunRecord:
    """Build Inquest for INCIDENT, run it once, and score it against the label.

    A live run is charged to the run budget before it starts (`inquest.budget`); a
    run on a test model passes `budget_path=None` and is not counted.
    """
    if budget_path is not None:
        charge(model_name, path=budget_path)
    bundle = load_bundle(incident)
    label = load_label(incident)
    sink = Sink(sink_root or Path(tempfile.mkdtemp(prefix=f"inquest-{incident}-")))
    # The measurement harness's retry wraps every arm the same way (inquest.measure).
    # retry_calls=False rebuilds Chapter 1's first A/A, which had no retry anywhere.
    harness = [retry()] if retry_calls else []
    agent = build_inquest(
        make_model(),
        bundle,
        sink,
        middleware=[*harness, *middleware],
        subagent_middleware=[*harness, *subagent_middleware],
        **overrides,
    )
    usage = Usage()
    started = time.time()
    error, final = None, ""
    try:
        result = agent.invoke(
            initial_state(incident, bundle), config={"callbacks": [usage]}
        )
        # .text joins the text blocks of list content (a Claude reply) and is the
        # identity on a string; str() of a block list is its Python repr.
        final = result["messages"][-1].text
    except Exception as exc:
        # A failed run is a result to record, not a crash of the experiment.
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    report = parse_report(final)
    verdict = score(report, label)
    return RunRecord(
        incident=incident,
        arm=arm,
        model=model_name,
        repeat=repeat,
        correct=verdict["correct"],
        cites_evidence=verdict["cites_evidence"],
        parsed=verdict["parsed"],
        model_calls=usage.calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        largest_prompt=usage.largest_prompt,
        seconds=round(time.time() - started, 1),
        tool_calls=len(usage.tools),
        tools=dict(Counter(usage.tools)),
        actions=sink.counts(),
        cost_usd=cost(model_name, usage.input_tokens, usage.output_tokens),
        error=error,
        notes={
            "root_causes": (report or {}).get("root_causes"),
            "reply_tail": final[-400:],
        },
    )
