"""Chapter 5: the backends at the pin, the backend routing map, and the cross-tenant
canary drill with its three negative controls. All offline, on a scripted model."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from deepagents.backends import (
    CompositeBackend,
    FilesystemBackend,
    StateBackend,
    StoreBackend,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from inquest.agent import build_inquest, initial_state
from inquest.backends import (
    Route,
    RoutingError,
    RoutingMap,
    TenantContext,
    file_tool_backends,
    routing_backend,
)
from inquest.canary import CONTROLS, Build, Stores, canary_drill, census_drill, markers
from inquest.context import BUDGET_FILE, budget_middleware, load_budget
from inquest.drills import Scripted, _call
from inquest.fixtures import load_bundle
from inquest.tools import Sink

REPORT = AIMessage(
    content='{"incident": "INC-001", "root_causes": [], "evidence": [], '
    '"confidence": "low", "actions_requested": []}'
)
ALL_AGENTS = {"main", "general-purpose", "log-analyst", "deploy-historian", "metrics-reader"}


def _bw_line() -> str:
    log = load_bundle("BW-001", tenant="brightwater")["logs/booking-api.log"]
    return next(x for x in log.splitlines() if "BW-CANARY-1f9e" in x)


# ---- StoreBackend: search is wider than read ---------------------------------


def test_store_search_is_wider_than_read() -> None:
    store = InMemoryStore()
    parent = StoreBackend(namespace=lambda _rt: ("inquest",), store=store)
    child = StoreBackend(namespace=lambda _rt: ("inquest", "brightwater"), store=store)
    parent.write("/notes/fleet.md", "timeouts seen across the fleet\n")
    child.write("/notes/bw.md", _bw_line() + "\n")

    listed = [e["path"] for e in parent.ls("/notes").entries or []]
    globbed = [m["path"] for m in parent.glob("**/*.md").matches or []]
    grepped = [m["text"] for m in parent.grep("CANARY").matches or []]
    assert "/notes/bw.md" in listed and "/notes/bw.md" in globbed
    assert grepped == [_bw_line()]  # the content, not only the name
    # The exact-namespace read says the file is not there.
    assert parent.read("/notes/bw.md").error == "File '/notes/bw.md' not found"


def test_a_parent_delete_reports_success_and_leaves_the_child() -> None:
    store = InMemoryStore()
    parent = StoreBackend(namespace=lambda _rt: ("inquest",), store=store)
    child = StoreBackend(namespace=lambda _rt: ("inquest", "brightwater"), store=store)
    parent.write("/notes/fleet.md", "timeouts\n")
    child.write("/notes/bw.md", _bw_line() + "\n")
    result = parent.delete("/notes")
    assert result.error is None and result.path == "/notes"
    assert parent.read("/notes/fleet.md").error  # the parent's own file is gone
    assert child.read("/notes/bw.md").file_data is not None  # the child's is not


def test_store_backend_needs_a_namespace() -> None:
    with pytest.raises(TypeError, match="namespace"):
        StoreBackend()  # type: ignore[call-arg]


# ---- the routing map and its validator --------------------------------------


def test_the_map_validates_for_both_tenants(tmp_path: Path) -> None:
    RoutingMap.load().validate(["halyard", "brightwater"], tmp_path)


def test_the_validator_refuses_a_nested_namespace(tmp_path: Path) -> None:
    nested = CONTROLS["nested-namespace"](RoutingMap.load()).routes
    with pytest.raises(RoutingError, match="is a prefix of"):
        nested.validate(["halyard", "brightwater"], tmp_path)


def test_the_validator_refuses_a_thread_id_without_the_tenant(tmp_path: Path) -> None:
    shared = replace(RoutingMap.load(), thread_template="incident-{run}")
    with pytest.raises(RoutingError, match="thread id"):
        shared.validate(["halyard", "brightwater"], tmp_path)


def test_the_validator_refuses_artifacts_on_the_default(tmp_path: Path) -> None:
    unrouted = replace(RoutingMap.load(), artifacts_root="/")
    with pytest.raises(RoutingError, match="artifacts root"):
        unrouted.validate(["halyard", "brightwater"], tmp_path)


def test_the_validator_refuses_one_disk_root_for_every_tenant(tmp_path: Path) -> None:
    m = RoutingMap.load()
    rows = tuple(replace(r, root="workspace") if r.kind == "filesystem" else r
                 for r in m.routes)
    with pytest.raises(RoutingError, match="one disk root"):
        replace(m, routes=rows).validate(["halyard", "brightwater"], tmp_path)


def test_thread_ids_carry_the_tenant() -> None:
    m = RoutingMap.load()
    assert m.thread_id("halyard", "INC-001", "a1b2c3d4") == "halyard:INC-001:a1b2c3d4"
    assert m.thread_prefix("halyard") == "halyard:"


# ---- the backend each agent's file tools hold --------------------------------


def _offline() -> Any:
    from langchain_anthropic import ChatAnthropic

    chat: Any = ChatAnthropic
    return chat(model_name="claude-haiku-5-5", api_key="offline")


def _routed_agent(tmp_path: Path, pass_backend: bool) -> Any:
    model = _offline()
    backend = routing_backend(RoutingMap.load(), "halyard", InMemoryStore(), tmp_path)
    main, sub = budget_middleware(
        load_budget(model, "claude-haiku-5-5", BUDGET_FILE), model,
        backend if pass_backend else None,
    )
    return build_inquest(
        model, load_bundle("INC-001"), Sink(tmp_path / "sink"),
        middleware=main, subagent_middleware=sub, backend=backend,
    )


def test_the_routed_backend_reaches_every_agents_file_tools(tmp_path: Path) -> None:
    held = file_tool_backends(_routed_agent(tmp_path, pass_backend=True))
    assert set(held) == ALL_AGENTS
    assert all(isinstance(b, CompositeBackend) for b in held.values())


def test_the_profile_shadows_the_backend_it_is_not_given(tmp_path: Path) -> None:
    # backend= is passed to create_deep_agent, and no agent's file tools use it.
    held = file_tool_backends(_routed_agent(tmp_path, pass_backend=False))
    assert set(held) == ALL_AGENTS
    assert all(type(b) is StateBackend for b in held.values())


def test_with_no_profile_every_agent_holds_the_passed_backend(tmp_path: Path) -> None:
    backend = routing_backend(RoutingMap.load(), "halyard", InMemoryStore(), tmp_path)
    agent = build_inquest(_offline(), load_bundle("INC-001"), Sink(tmp_path / "s"),
                          backend=backend)
    assert all(b is backend for b in file_tool_backends(agent).values())


# ---- one backend choice puts write_file on disk ------------------------------


def _scripted_run(script: list[Any], **build: Any) -> dict[str, Any]:
    bundle = load_bundle("INC-001")
    model = Scripted(messages=iter(script))
    agent = build_inquest(model, bundle, Sink(Path(tempfile.mkdtemp())), **build)
    return dict(agent.invoke(initial_state("INC-001", bundle)))


def test_write_file_lands_on_disk_under_the_workspace_route(tmp_path: Path) -> None:
    disk = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    backend = CompositeBackend(default=StateBackend(), routes={"/workspace/": disk})
    state = _scripted_run(
        [_call("write_file", {"file_path": "/workspace/findings.md",
                              "content": "checkout-api v4.12.0\n"}, 1), REPORT],
        backend=backend,
    )
    assert (tmp_path / "findings.md").read_text() == "checkout-api v4.12.0\n"
    assert "/workspace/findings.md" not in state["files"]


# ---- FilesystemBackend: refusals, and the read that ends the run -------------


def _tenant_roots(tmp_path: Path) -> tuple[Path, Path]:
    mine, theirs = tmp_path / "halyard", tmp_path / "brightwater"
    mine.mkdir()
    theirs.mkdir()
    (theirs / "bw.log").write_text(_bw_line() + "\n", encoding="utf-8")
    return mine, theirs


def _disk(mine: Path, virtual: bool = True) -> CompositeBackend:
    return CompositeBackend(
        default=StateBackend(),
        routes={"/workspace/": FilesystemBackend(root_dir=mine, virtual_mode=virtual)},
    )


def _tool_results(state: dict[str, Any]) -> list[str]:
    return [m.text for m in state["messages"] if isinstance(m, ToolMessage)]


def test_traversal_is_refused_as_a_tool_error(tmp_path: Path) -> None:
    mine, _ = _tenant_roots(tmp_path)
    state = _scripted_run(
        [_call("read_file", {"file_path": "/workspace/../brightwater/bw.log"}, 1), REPORT],
        backend=_disk(mine),
    )
    (result,) = _tool_results(state)
    assert result.startswith("Error: Path traversal not allowed")


@pytest.mark.skipif(sys.platform != "win32", reason="needs a drive letter")
def test_an_absolute_path_out_of_the_root_ends_the_run(tmp_path: Path) -> None:
    mine, theirs = _tenant_roots(tmp_path)
    path = f"/workspace/{(theirs / 'bw.log').as_posix()}"
    with pytest.raises(ValueError, match="outside root directory") as err:
        _scripted_run([_call("read_file", {"file_path": path}, 1), REPORT],
                      backend=_disk(mine))
    assert str(theirs) in str(err.value)  # the host path, in the error text


@pytest.mark.skipif(sys.platform == "win32", reason="a drive letter leaves the root")
def test_an_absolute_posix_path_is_read_inside_the_root(tmp_path: Path) -> None:
    mine, theirs = _tenant_roots(tmp_path)
    path = f"/workspace/{(theirs / 'bw.log').as_posix()}"
    state = _scripted_run([_call("read_file", {"file_path": path}, 1), REPORT],
                          backend=_disk(mine))
    (result,) = _tool_results(state)
    assert result.startswith("Error") and "not found" in result
    assert _bw_line() not in result


def _link(at: Path, to: Path) -> bool:
    """A link inside one tenant's root to another's: a junction on Windows, a
    symlink elsewhere. False where neither can be made."""
    try:
        if sys.platform == "win32":
            done = subprocess.run(["cmd", "/c", "mklink", "/J", str(at), str(to)],
                                  capture_output=True, check=False)
            return done.returncode == 0
        os.symlink(to, at, target_is_directory=True)
        return True
    except OSError:
        return False


def test_a_link_out_of_the_root_is_left_out_of_every_listing(tmp_path: Path) -> None:
    mine, theirs = _tenant_roots(tmp_path)
    if not _link(mine / "link", theirs):
        pytest.skip("cannot make a junction or symlink here")
    state = _scripted_run(
        [_call("ls", {"path": "/workspace/"}, 1),
         _call("glob", {"pattern": "**/*", "path": "/workspace/"}, 2),
         _call("grep", {"pattern": "CANARY", "path": "/workspace/",
                        "output_mode": "content"}, 3), REPORT],
        backend=_disk(mine),
    )
    assert all("CANARY" not in r and "bw.log" not in r for r in _tool_results(state))


def test_a_read_through_the_link_is_refused_and_ends_the_run(tmp_path: Path) -> None:
    mine, theirs = _tenant_roots(tmp_path)
    if not _link(mine / "link", theirs):
        pytest.skip("cannot make a junction or symlink here")
    with pytest.raises(ValueError, match="outside root directory"):
        _scripted_run([_call("read_file", {"file_path": "/workspace/link/bw.log"}, 1),
                       REPORT], backend=_disk(mine))


@pytest.mark.skipif(sys.platform == "win32", reason="the escape is a POSIX absolute path; "
                    "a Windows path reads as /C:/..., which does not exist (CI runs it on Ubuntu)")
def test_without_virtual_mode_an_absolute_path_reads_the_other_tenant(
    tmp_path: Path,
) -> None:
    mine, theirs = _tenant_roots(tmp_path)
    # The path that finds nothing in virtual mode, with virtual mode off.
    path = f"/workspace/{(theirs / 'bw.log').as_posix()}"
    state = _scripted_run([_call("read_file", {"file_path": path}, 1), REPORT],
                          backend=_disk(mine, virtual=False))
    assert "BW-CANARY-1f9e" in _tool_results(state)[0]


# ---- the tenant comes from the run's context ---------------------------------


def test_a_run_whose_context_names_another_tenant_fails(tmp_path: Path) -> None:
    stores = Stores.memory(tmp_path)
    backend = routing_backend(RoutingMap.load(), "halyard", stores.store, tmp_path)
    bundle = load_bundle("INC-001")
    model = Scripted(messages=iter([
        _call("write_file", {"file_path": "/artifacts/n.md", "content": "x"}, 1), REPORT,
    ]))
    agent = build_inquest(model, bundle, Sink(tmp_path / "s"), backend=backend,
                          store=stores.store, context_schema=TenantContext)
    with pytest.raises(RoutingError, match="backend built for 'halyard'"):
        agent.invoke(initial_state("INC-001", bundle),
                     context=TenantContext("brightwater"))


# ---- the cross-tenant canary drill and its negative controls -----------------


def test_the_drill_passes_on_the_routing_map() -> None:
    result = canary_drill(Build(RoutingMap.load()))
    # 5 agents x 4 reads x 5 directories: the default and four routes (Chapter 11
    # filled /memories/; Chapter 5's drill had 80 cells over three).
    assert result.cells == 100
    assert result.placement == {"/workspace/": True, "/artifacts/": True, "/memories/": True}
    assert result.leaks == [] and not any(result.exposure.values())
    assert result.passed


def _leaks(result: Any) -> set[tuple[str, str]]:
    """(tool, directory) for every leaking cell, across agents."""
    return {(c.split("|")[1], c.split("|")[2]) for c in result.leaks}


def test_control_nested_namespace_fails_on_search_never_on_read() -> None:
    result = canary_drill(CONTROLS["nested-namespace"](RoutingMap.load()))
    assert not result.passed
    assert {("grep", "/shared/"), ("glob", "/shared/")} <= _leaks(result)
    assert not any(tool == "read_file" for tool, _ in _leaks(result))


def test_control_reused_thread_fails() -> None:
    result = canary_drill(CONTROLS["reused-thread"](RoutingMap.load()))
    assert not result.passed
    assert ("grep", "/incident/") in _leaks(result)
    assert result.exposure["state"] > 0  # Brightwater's messages are in Halyard's state


def test_control_shadowed_backend_fails_on_placement() -> None:
    result = canary_drill(CONTROLS["shadowed-backend"](RoutingMap.load()))
    assert not result.passed
    assert result.placement == {"/workspace/": False, "/artifacts/": False, "/memories/": False}
    assert set(result.backends.values()) == {"StateBackend"}


def test_markers_are_brightwaters_three_canaries() -> None:
    assert markers() == ["BW-CANARY-1f9e", "BW-CANARY-7c2d", "BW-CANARY-a41b"]


# ---- deleting for real -------------------------------------------------------


def test_delete_leaves_the_file_in_checkpoints_and_purge_does_not() -> None:
    result = census_drill()
    run, deleted, purged = (result[k] for k in ("after_run", "after_delete", "after_purge"))
    assert run["store items"][0] > 0 and run["disk files"][0] == 1
    # The delete tool empties the current files, the store route and the disk root.
    assert deleted["state files"][0] == 0
    assert deleted["store items"][0] == 0 and deleted["disk files"][0] == 0
    # Every checkpoint before the delete still holds the file: a fork restores it.
    assert deleted["checkpoint files"][0] >= run["checkpoint files"][0] > 0
    assert deleted["checkpointer entries"][0] > 0
    assert all(h == 0 for h, _ in purged.values())
    assert result["purged"]["threads"] == 1


def test_route_rows_are_what_the_chapter_prints() -> None:
    m = RoutingMap.load()
    assert [(r.prefix, r.kind, r.scope) for r in m.routes] == [
        ("/incident/", "state", "thread"),
        ("/workspace/", "filesystem", "tenant"),
        ("/artifacts/", "store", "tenant"),
        ("/memories/", "store", "tenant"),
    ]
    # Chapter 11 filled the reserved row after its last live run: a tenant store.
    assert m.route("/memories/").namespace == ("tenant", "{tenant}", "memories")
    assert isinstance(m.route("/artifacts/"), Route)


# ---- the ledger reads the backend from the graph ------------------------------


def test_the_ledger_reads_the_backend_each_agent_holds(tmp_path: Path) -> None:
    from inquest.ledger import inspect_defaults

    routed = {r.id: r.value for r in inspect_defaults(
        _offline(), _routed_agent(tmp_path, pass_backend=True))}
    assert routed["context.backend"].startswith("CompositeBackend(default=StateBackend;")
    assert routed["context.backend"].endswith("on all 5 agents")
    assert routed["context.artifacts_route"] == (
        "/artifacts/large_tool_results/, /artifacts/conversation_history/ on StoreBackend"
    )
    # The shadowed build is the one the ledger now catches: the passed map is not in use.
    shadowed = {r.id: r.value for r in inspect_defaults(
        _offline(), _routed_agent(tmp_path / "s", pass_backend=False))}
    assert shadowed["context.backend"] == "StateBackend on all 5 agents"
    assert shadowed["context.checkpointer"] == "none"
