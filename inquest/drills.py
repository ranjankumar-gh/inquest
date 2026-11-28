"""Chapter 4's drills: each context mechanism made to fire on INC-013's real log, on
a scripted model, with no API key. Each returns what the run left in state."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any, Iterator

from langchain_core.exceptions import ContextOverflowError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage

from inquest.agent import build_inquest, initial_state
from inquest.fixtures import load_bundle
from inquest.tools import Sink

LOG = "/incident/logs/notification-worker.log"
FAULT = "pool exhausted"


SUMMARY_ROLE = "Context Extraction Assistant"
SUMMARY = "Summary: the pages read so far show only healthy requests."


class Scripted(GenericFakeChatModel):
    """Replies with the given messages in order. An exception in the script is
    raised in place of a reply, once. A summarization request is answered with
    SUMMARY and counted."""

    summaries: int = 0
    seen: list[int] = []  # the tool-result characters each scripted call was sent

    def bind_tools(self, tools: Any, **kwargs: Any) -> "Scripted":
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        # The summarizer's own call gets a fixed summary and leaves the script alone.
        if messages and SUMMARY_ROLE in str(messages[0].content):
            self.summaries += 1
            self.messages = _prepend(AIMessage(content=SUMMARY), self.messages)
            return super()._generate(messages, *args, **kwargs)
        self.seen = [*self.seen, sum(len(m.text) for m in messages if isinstance(m, ToolMessage))]
        nxt = next(self.messages)
        if isinstance(nxt, Exception):
            raise nxt
        self.messages = _prepend(nxt, self.messages)
        return super()._generate(messages, *args, **kwargs)


def _prepend(first: Any, rest: Iterator[Any]) -> Iterator[Any]:
    yield first
    yield from rest


def _call(name: str, args: dict[str, Any], i: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


REPORT = AIMessage(
    content='{"incident": "INC-013", "root_causes": [], "evidence": [], '
    '"confidence": "low", "actions_requested": []}'
)


def _run(script: list[Any], **build: Any) -> dict[str, Any]:
    bundle = load_bundle("INC-013")
    model = Scripted(messages=iter(script))
    _run.model = model  # type: ignore[attr-defined]
    context = build.pop("context", None)
    main, sub = context(model) if context else ([], [])
    agent = build_inquest(
        model, bundle, Sink(Path(tempfile.mkdtemp())),
        middleware=main, subagent_middleware=sub, **build,
    )
    return dict(agent.invoke(initial_state("INC-013", bundle)))


def _tool_text(state: dict[str, Any]) -> list[str]:
    return [m.text for m in state["messages"] if isinstance(m, ToolMessage)]


def bounded_read() -> dict[str, Any]:
    """A default read_file of INC-013's log, and one that asks for every line."""
    log = load_bundle("INC-013")["logs/notification-worker.log"]
    lines = log.splitlines()
    state = _run([
        _call("read_file", {"file_path": LOG}, 1),
        _call("read_file", {"file_path": LOG, "limit": len(lines)}, 2),
        REPORT,
    ])
    page, whole = _tool_text(state)
    return {
        "log_chars": len(log),
        "log_lines": len(lines),
        "first_fault_line": next(i for i, x in enumerate(lines, 1) if FAULT in x),
        "fault_lines": sum(FAULT in x for x in lines),
        "default_page_lines": len(page.splitlines()),
        "default_page_has_fault": FAULT in page,
        "full_read_chars": len(whole),
        "full_read_clipped": "[Output was truncated due to size limits." in whole,
        "full_read_has_fault": FAULT in whole,
    }


def offload() -> dict[str, Any]:
    """A subagent that pastes the whole log back: the task result is offloaded."""
    log = load_bundle("INC-013")["logs/notification-worker.log"]
    state = _run([
        _call("task", {"subagent_type": "general-purpose",
                       "description": "Return the whole log."}, 1),
        AIMessage(content=log),
        REPORT,
    ])
    reply = _tool_text(state)[0]
    saved = [p for p in state["files"] if p.startswith("/large_tool_results/")]
    return {
        "result_chars": len(log),
        "model_sees_chars": len(reply),
        "saved_to": saved,
        "saved_chars": len(state["files"][saved[0]]["content"]) if saved else 0,
        "preview": reply,
    }


def summarize(trigger: int = 9000, keep: int = 1000) -> dict[str, Any]:
    """Three pages read, then a trigger low enough to fire: what the summary leaves."""
    from inquest.context import ContextBudget, budget_middleware

    def context(model: Any) -> Any:
        b = ContextBudget("drill", 1_000_000, 100_000, 100, 20_000,
                          ("tokens", trigger), ("tokens", keep))
        return budget_middleware({"main": b, "subagents": b}, model)

    script = [_call("read_file", {"file_path": LOG, "offset": 100 * i}, i) for i in range(3)]
    state = _run([*script, REPORT], context=context)
    # Chapter 19: the session id in the file name is random per run; the drill prints it
    # masked, so two runs print the same file (the upgrade gate's first capture found it).
    history = [re.sub(r"session_[0-9a-f]{32}", "session_<id>", p) for p in state["files"]
               if p.startswith("/conversation_history/")]
    first_page = _tool_text(state)[0] if _tool_text(state) else ""
    model = _run.model  # type: ignore[attr-defined]
    return {
        "tool_chars_sent_per_call": model.seen,
        "summaries": model.summaries,
        "messages_in_state": len(state["messages"]),
        "tool_results_in_state": len(_tool_text(state)),
        "first_page_still_in_state": "request ok" in first_page,
        "history_files": history,
        "history_sections": sum(
            f["content"].count("## Summarized at ") for p, f in state["files"].items()
            if p.startswith("/conversation_history/")
        ),
    }


def overflow() -> dict[str, Any]:
    """A provider rejection for size after a full read: the retry carries the read
    head-sliced, with a pointer back to the file."""
    state = _run([
        _call("read_file", {"file_path": LOG, "limit": 16996}, 1),
        ContextOverflowError("prompt is too long"),
        REPORT,
    ])
    history = [re.sub(r"session_[0-9a-f]{32}", "session_<id>", p) for p in state["files"]
               if p.startswith("/conversation_history/")]
    model = _run.model  # type: ignore[attr-defined]
    return {
        "finished": state["messages"][-1].text.startswith('{"incident"'),
        "tool_chars_sent_per_call": model.seen,
        "summaries": model.summaries,
        "history_files": history,
        "read_in_state_chars": len(_tool_text(state)[0]),
    }
