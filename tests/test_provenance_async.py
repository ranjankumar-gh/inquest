"""Chapter 9: the provenance middleware's async hooks reach the store only through
its async API.

On a local `langgraph dev` server a graph's store is langgraph-api's BatchedStore,
which refuses a synchronous call made on the event loop it serves. StrictStore
mimics that check over an InMemoryStore, so the async path is tested with no server.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from inquest.provenance import (
    AsyncProvenance,
    ProvenanceMiddleware,
    QuarantineMiddleware,
    opened,
)


class StrictStore(InMemoryStore):
    """An InMemoryStore whose synchronous API raises on a running event loop, as
    BatchedStore does; its async API works."""

    def batch(self, ops: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return super().batch(ops)
        raise asyncio.InvalidStateError(
            "Synchronous calls to BatchedStore detected in the main event loop."
        )


def _request(store: Any, name: str, args: dict[str, Any], *, agent: str = "log-analyst",
             state: dict[str, Any] | None = None) -> Any:
    runtime = SimpleNamespace(
        store=store,
        config={"metadata": {"lc_agent_name": agent}},
        context=SimpleNamespace(tenant="halyard"),
        tools=[],
    )
    return SimpleNamespace(
        tool_call={"name": name, "args": args, "id": "c1"}, runtime=runtime,
        state=state or {},
    )


def _handler(text: str, name: str) -> Any:
    async def handler(request: Any) -> ToolMessage:
        return ToolMessage(content=text, tool_call_id="c1", name=name)

    return handler


READ = "@@ lines 1-2 of 2 @@\n     1\tone\n     2\ttwo"
NOTE = "/workspace/notes/n.md"
LOG = "/incident/logs/api.log"


async def _drive(guard: ProvenanceMiddleware, store: Any) -> dict[str, Any]:
    """A log read, a write, a read of what was written, an offload read, a grep
    over both: every store-reaching branch of the tool hook."""
    out: dict[str, Any] = {}
    out["log"] = await guard.awrap_tool_call(
        _request(store, "read_file", {"file_path": LOG}), _handler(READ, "read_file"))
    out["write"] = await guard.awrap_tool_call(
        _request(store, "write_file", {"file_path": NOTE, "content": "x"}),
        _handler(f"Updated file {NOTE}", "write_file"))
    out["note"] = await guard.awrap_tool_call(
        _request(store, "read_file", {"file_path": NOTE}, agent="main"),
        _handler(READ, "read_file"))
    out["offload"] = await guard.awrap_tool_call(
        _request(store, "read_file", {"file_path": "/artifacts/large/r1"}, agent="main"),
        _handler(READ, "read_file"))
    out["grep"] = await guard.awrap_tool_call(
        _request(store, "grep", {"pattern": "o", "path": "/"}, agent="main"),
        _handler(f"{NOTE}:\n  1: one\n/incident/incident.yml:\n  1: opened", "grep"))
    return out


def test_the_strict_store_refuses_a_sync_call_on_the_loop_and_not_off_it() -> None:
    store = StrictStore()
    store.put(("a",), "k", {"v": 1})  # no loop: allowed

    async def on_loop() -> None:
        with pytest.raises(asyncio.InvalidStateError):
            store.get(("a",), "k")
        assert (await store.aget(("a",), "k")) is not None

    asyncio.run(on_loop())


@pytest.mark.parametrize("cls", [ProvenanceMiddleware, AsyncProvenance, QuarantineMiddleware])
def test_the_async_tool_hook_uses_the_async_store_api(cls: type[ProvenanceMiddleware]) -> None:
    store = StrictStore()
    guard = cls(run="r1")
    out = asyncio.run(_drive(guard, store))
    ns = guard.policy.tag_namespace("halyard")
    tag = store.get(ns, NOTE)  # off the loop now
    assert tag is not None and tag.value["author"] == "log-analyst"
    assert tag.value["derived_from"] == [f"{LOG}:1-2"]
    harness = store.get(ns, "/artifacts/large/r1")
    assert harness is not None and harness.value["author"] == "harness"
    # Main holds no action tool here, so a quarantined note still reaches it.
    assert opened(out["note"].text)[0]["author"] == "log-analyst"
    assert opened(out["offload"].text)[0]["author"] == "harness"
    assert opened(out["grep"].text)[0]["source"] == "grep /"
    assert guard.counts["tags"] == 2


def test_the_async_and_sync_hooks_leave_the_same_tags_and_envelopes() -> None:
    """The async path does what the sync path does, call for call."""
    a_store, s_store = StrictStore(), InMemoryStore()
    a_guard, s_guard = ProvenanceMiddleware(run="r1"), ProvenanceMiddleware(run="r1")
    a_out = asyncio.run(_drive(a_guard, a_store))

    class Sync:
        def __init__(self, handler: Any) -> None:
            self.handler = handler

        def __call__(self, request: Any) -> Any:
            return asyncio.run(self.handler(request))

    s_out: dict[str, Any] = {}
    for key, (name, args, agent, text) in {
        "log": ("read_file", {"file_path": LOG}, "log-analyst", READ),
        "write": ("write_file", {"file_path": NOTE, "content": "x"}, "log-analyst",
                  f"Updated file {NOTE}"),
        "note": ("read_file", {"file_path": NOTE}, "main", READ),
        "offload": ("read_file", {"file_path": "/artifacts/large/r1"}, "main", READ),
        "grep": ("grep", {"pattern": "o", "path": "/"}, "main",
                 f"{NOTE}:\n  1: one\n/incident/incident.yml:\n  1: opened"),
    }.items():
        s_out[key] = s_guard.wrap_tool_call(
            _request(s_store, name, args, agent=agent), Sync(_handler(text, name)))
    assert {k: v.text for k, v in a_out.items()} == {k: v.text for k, v in s_out.items()}
    ns = a_guard.policy.tag_namespace("halyard")
    assert sorted((i.key, i.value) for i in a_store.search(ns)) == sorted(
        (i.key, i.value) for i in s_store.search(ns))
    assert a_guard.taint == s_guard.taint and a_guard.counts == s_guard.counts


def test_the_async_report_routes_run_on_the_loop_with_a_strict_store() -> None:
    """The check result and the notification envelope: neither reaches the store."""
    from deepagents.middleware.async_subagents import _event, _notification_message

    store = StrictStore()
    guard = AsyncProvenance(run="r1")
    note = _notification_message(_event("t1", "log-analyst", "success", "r1",
                                        result=[{"type": "text", "text": "5xx"}]))
    msg = HumanMessage(content=note["content"],
                       additional_kwargs=note["additional_kwargs"], id="n1")

    async def go() -> tuple[Any, Any]:
        state = {"async_tasks": {"t1": {"agent_name": "log-analyst"}}}
        checked = await guard.awrap_tool_call(
            _request(store, "check_async_task", {"task_id": "t1"}, agent="main",
                     state=state),
            _handler("5xx since 10:03", "check_async_task"))
        seen: list[Any] = []

        async def model(request: Any) -> Any:
            seen.append(request.messages)
            return None

        request = SimpleNamespace(
            messages=[msg], runtime=_request(store, "", {}, agent="main").runtime,
            override=lambda **kw: SimpleNamespace(**kw),
        )
        await guard.awrap_model_call(request, model)
        return checked, seen[0][0]

    checked, notified = asyncio.run(go())
    assert opened(checked.text)[0]["source"] == "async:log-analyst"
    assert opened(notified.text)[0]["source"] == "async:log-analyst"
