"""One run of Inquest on one incident, recorded."""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from inquest.agent import build_inquest, initial_state
from inquest.budget import BUDGET, charge
from inquest.diff import READER, fingerprint
from inquest.measure import retry
from inquest.fixtures import load_bundle, load_label
from inquest.oracle import parse_report, score
from inquest.records import RunRecord, Usage, price
from inquest.tools import Sink


def run_incident(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    incident: str,
    *,
    arm: str = "default",
    repeat: int = 1,
    config: str = "defaults",
    middleware: Sequence[AgentMiddleware] = (),
    subagent_middleware: Sequence[AgentMiddleware] = (),
    sink_root: Path | None = None,
    budget_path: Path | None = BUDGET,
    retry_calls: bool = True,
    context: Callable[[BaseChatModel], tuple[list[AgentMiddleware], list[AgentMiddleware]]]
    | None = None,
    **overrides: Any,
) -> RunRecord:
    """Build Inquest for INCIDENT, run it once, and score it against the label.

    ARM labels the run; CONFIG names the harness configuration it measures, and goes
    into the run's fingerprint with every other condition a comparison must hold
    fixed.
    A live run is charged to the run budget before it starts (`inquest.budget`); a
    run on a test model passes `budget_path=None` and is not counted.
    """
    if budget_path is not None:
        charge(model_name, path=budget_path)
    bundle = load_bundle(incident)
    label = load_label(incident)
    sink = Sink(sink_root or Path(tempfile.mkdtemp(prefix=f"inquest-{incident}-")))
    # The measurement harness's retry wraps every arm the same way (inquest.measure).
    # retry_calls=False rebuilds Chapter 1's first A/A: no retry in the stack.
    harness = [retry()] if retry_calls else []
    model = make_model()
    if context is not None:
        # Chapter 4: replacement layers that need the run's own model (the summarizer).
        main, sub = context(model)
        middleware, subagent_middleware = [*middleware, *main], [*subagent_middleware, *sub]
    agent = build_inquest(
        model,
        bundle,
        sink,
        middleware=[*harness, *middleware],
        subagent_middleware=[*harness, *subagent_middleware],
        **overrides,
    )
    prints = fingerprint(
        model_name,
        model,
        agent,
        incident,
        config=config,
        middleware=[*middleware],
        subagent_middleware=[*subagent_middleware],
        retry_calls=retry_calls,
        overrides=overrides,
    )
    usage = Usage()
    started = time.time()
    error, final, content = None, "", None
    files: dict[str, Any] = {}
    try:
        result = agent.invoke(
            initial_state(incident, bundle), config={"callbacks": [usage]}
        )
        files = result.get("files") or {}
        last = result["messages"][-1]
        content = last.content
        # .text joins the text blocks of list content (a Claude reply) and is the
        # identity on a string; str() of a block list is its Python repr.
        final = last.text
    except Exception as exc:
        # A failed run is a result to record, not a crash of the experiment.
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    report = parse_report(final)
    verdict = score(report, label)
    record = RunRecord(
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
        cost_usd=0.0,
        error=error,
        notes={
            "root_causes": (report or {}).get("root_causes"),
            "reply_tail": final[-400:],
        },
        reply=final,
        content=_jsonable(content),
        content_kind=_kind(content),
        trajectory=usage.trajectory,
        cache_read_tokens=usage.cache_read,
        cache_write_tokens=usage.cache_write,
        fingerprint={**prints, "reader": READER},
        **fired(files),
        clips=usage.clips,
    )
    # The cost meter prices the record call by call, cache tokens included.
    record.cost_usd = price(asdict(record))
    return record


def fired(files: Mapping[str, Any]) -> dict[str, int]:
    """What the context layer did in one run, read from the run's final files: each
    offloaded tool result is a file under /large_tool_results/, and each
    summarization adds a section to a file under /conversation_history/."""
    offloads = sum(1 for path in files if path.startswith("/large_tool_results/"))
    summaries = 0
    for path, data in files.items():
        if path.startswith("/conversation_history/") and path.endswith(".md"):
            text = data.get("content", "") if isinstance(data, dict) else str(data)
            if isinstance(text, list):
                text = "\n".join(text)
            summaries += text.count("## Summarized at ")
    return {"offloads": offloads, "summaries": summaries}


def _kind(content: Any) -> str:
    if content is None:
        return ""
    return "str" if isinstance(content, str) else "blocks"


def _jsonable(content: Any) -> Any:
    """The reply's raw content as the record can store it, so another reader can be
    applied to it later."""
    try:
        json.dumps(content)
        return content
    except TypeError:
        return str(content)
