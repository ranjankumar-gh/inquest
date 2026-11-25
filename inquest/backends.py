"""The backend routing map (Chapter 5): where each path the agent can touch lives,
who can find it, and what deletes it.

One row per path prefix, in `backend_routes.yml`. A row names the backend kind
(state, store, filesystem, or a slot reserved for a later chapter), the key that
scopes it (run, thread, tenant), the namespace or root that key resolves to, how
long it is kept, and the call that deletes it. `RoutingMap.validate` refuses a map
under which one tenant could find another's files: a store namespace that is a
prefix of another tenant's, a disk root inside another tenant's, a thread id
without the tenant in it. `routing_backend` compiles the map to one
`CompositeBackend` per tenant. `census` counts a tenant's markers in every place a
file lives, and `purge` deletes them from each of those places.

The tenant comes from the run's context (`TenantContext`), set by the caller and
never by the model.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml
from deepagents.backends import (
    CompositeBackend,
    FilesystemBackend,
    StateBackend,
    StoreBackend,
)
from deepagents.backends.protocol import BackendProtocol
from langgraph.store.base import BaseStore

ROUTES_FILE = Path(__file__).resolve().parents[1] / "backend_routes.yml"
KINDS = ("state", "store", "filesystem", "reserved")
SCOPES = ("run", "thread", "tenant")
# The characters StoreBackend accepts in a namespace component; a tenant id is one.
COMPONENT = re.compile(r"^[A-Za-z0-9\-_.@+~]+$")


class RoutingError(ValueError):
    """A routing map under which one tenant could find another tenant's files."""


@dataclass(frozen=True)
class TenantContext:
    """The run's context: who the run is for. Set by the caller at invoke."""

    tenant: str


@dataclass(frozen=True)
class Route:
    prefix: str
    kind: str  # state | store | filesystem | reserved
    scope: str = "thread"  # run | thread | tenant
    retention: str = "thread"  # how long it is kept
    deletes: str = ""  # the call that deletes it
    namespace: tuple[str, ...] = ()  # store: a template with "{tenant}"
    root: str = ""  # filesystem: a template with "{tenant}", under the map's base
    owner: str = ""  # reserved: the chapter that fills the slot


@dataclass(frozen=True)
class RoutingMap:
    routes: tuple[Route, ...]
    artifacts_root: str = "/"
    thread_template: str = "{tenant}:{incident}:{run}"
    default: Route = field(
        default_factory=lambda: Route("/", "state", "thread", "thread",
                                      "checkpointer.delete_thread(thread_id)")
    )

    @classmethod
    def load(cls, path: Path = ROUTES_FILE) -> "RoutingMap":
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        routes = tuple(
            Route(**{**r, "namespace": tuple(r.get("namespace") or ())})
            for r in spec["routes"]
        )
        return cls(
            routes=routes,
            artifacts_root=spec.get("artifacts_root", "/"),
            thread_template=spec["thread_id"],
        )

    def route(self, prefix: str) -> Route:
        return next(r for r in self.routes if r.prefix == prefix)

    def namespace(self, route: Route, tenant: str) -> tuple[str, ...]:
        return tuple(tenant if c == "{tenant}" else c for c in route.namespace)

    def root(self, route: Route, tenant: str, base: Path) -> Path:
        return base / route.root.format(tenant=tenant)

    def thread_id(self, tenant: str, incident: str, run: str | None = None) -> str:
        return self.thread_template.format(
            tenant=tenant, incident=incident, run=run or uuid.uuid4().hex[:8]
        )

    def thread_prefix(self, tenant: str) -> str:
        """Every thread id of TENANT starts with this."""
        head = self.thread_template.split("{tenant}")[0]
        rest = self.thread_template.split("{tenant}")[1]
        sep = rest[0] if rest else ""
        return f"{head}{tenant}{sep}"

    def validate(self, tenants: Sequence[str], base: Path = Path(".")) -> None:
        """Refuse a map under which one tenant could find another's files."""
        problems: list[str] = []
        for t in tenants:
            if not COMPONENT.match(t):
                problems.append(f"tenant {t!r} is not a valid namespace component")
        if not self.thread_template.startswith("{tenant}:"):
            problems.append("the thread id does not start with the tenant")
        stores = [r for r in self.routes if r.kind == "store"]
        depths = {len(r.namespace) for r in stores}
        positions = {r.namespace.index("{tenant}") if "{tenant}" in r.namespace else -1
                     for r in stores}
        if len(depths) > 1:
            problems.append(f"store namespaces have different depths: {sorted(depths)}")
        if -1 in positions:
            problems.append("a store namespace has no tenant in it")
        elif len(positions) > 1:
            problems.append("the tenant is not at one fixed position in every namespace")
        # Search is a prefix match: no namespace may start another tenant's.
        spaces = [(t, r.prefix, self.namespace(r, t)) for r in stores for t in tenants]
        for (t1, p1, n1), (t2, p2, n2) in _pairs(spaces):
            if (t1, p1) != (t2, p2) and n2[: len(n1)] == n1:
                problems.append(f"{n1} ({t1}, {p1}) is a prefix of {n2} ({t2}, {p2})")
        roots = [(t, self.root(r, t, base).resolve())
                 for r in self.routes if r.kind == "filesystem" for t in tenants]
        for r in self.routes:
            if r.kind == "filesystem" and "{tenant}" not in r.root:
                problems.append(f"{r.prefix} has one disk root for every tenant")
        for (t1, a), (t2, b) in _pairs(roots):
            if t1 != t2 and (a == b or a in b.parents):
                problems.append(f"{t1}'s root {a} holds {t2}'s root {b}")
        art = self.artifacts_root.rstrip("/") + "/"
        if not any(art.startswith(r.prefix) and r.kind in ("store", "filesystem")
                   for r in self.routes):
            problems.append(
                f"no route for the artifacts root {art}: offloads and history "
                "land on the default backend"
            )
        for r in self.routes:
            if r.kind not in KINDS or r.scope not in SCOPES:
                problems.append(f"{r.prefix}: unknown kind or scope")
        if problems:
            raise RoutingError("; ".join(problems))


def _pairs(items: Sequence[Any]) -> Iterable[tuple[Any, Any]]:
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if i != j:
                yield a, b


def _tenant_namespace(template: tuple[str, ...], tenant: str) -> Any:
    """A namespace factory that takes the tenant from the run's context and refuses
    a run whose context names another tenant than the backend was built for."""

    def factory(runtime: Any) -> tuple[str, ...]:
        ctx = getattr(runtime, "context", None)
        who = getattr(ctx, "tenant", None)
        if who != tenant:
            raise RoutingError(f"run context tenant {who!r}, backend built for {tenant!r}")
        return tuple(who if c == "{tenant}" else c for c in template)

    return factory


def routing_backend(
    routes: RoutingMap, tenant: str, store: BaseStore, base: Path
) -> CompositeBackend:
    """The map compiled for one tenant: state by default, a disk root and store
    namespaces per tenant, and the artifacts root routed like any other path.
    State rows are served by the default; reserved rows compile to nothing."""
    table: dict[str, BackendProtocol] = {}
    for r in routes.routes:
        if r.kind == "filesystem":
            root = routes.root(r, tenant, base)
            root.mkdir(parents=True, exist_ok=True)
            table[r.prefix] = FilesystemBackend(root_dir=root, virtual_mode=True)
        elif r.kind == "store":
            table[r.prefix] = StoreBackend(
                namespace=_tenant_namespace(r.namespace, tenant), store=store
            )
    return CompositeBackend(
        default=StateBackend(), routes=table, artifacts_root=routes.artifacts_root
    )


def file_tool_backends(agent: Any) -> dict[str, BackendProtocol]:
    """The backend each agent's file tools actually hold, read from the built
    graph: the FilesystemMiddleware behind the main agent's read_file, and behind
    each subagent's, reached through the task tool."""
    out = {"main": _tool_backend(agent)}
    task = _tools(agent).get("task")
    for cell in getattr(getattr(task, "func", None), "__closure__", None) or ():
        graphs = cell.cell_contents
        if isinstance(graphs, dict):
            for name, graph in graphs.items():
                if hasattr(graph, "builder"):
                    out[str(name)] = _tool_backend(graph)
    return out


def _tools(graph: Any) -> dict[str, Any]:
    return dict(getattr(graph.builder.nodes["tools"].runnable, "tools_by_name", {}))


def _tool_backend(graph: Any) -> BackendProtocol:
    from deepagents.middleware.filesystem import FilesystemMiddleware

    read = _tools(graph)["read_file"]
    for cell in read.func.__closure__ or ():
        if isinstance(cell.cell_contents, FilesystemMiddleware):
            backend: BackendProtocol = cell.cell_contents.backend
            return backend
    raise LookupError("read_file is not bound to a FilesystemMiddleware")


def describe(backend: BackendProtocol) -> str:
    """A backend as the ledger writes it."""
    if isinstance(backend, CompositeBackend):
        routes = ", ".join(
            f"{p} -> {type(b).__name__}" for p, b in sorted(backend.routes.items())
        )
        return (
            f"CompositeBackend(default={type(backend.default).__name__}; {routes}; "
            f"artifacts_root={backend.artifacts_root})"
        )
    return type(backend).__name__


# ---- every place a file lives: count it, then delete it ----------------------


@dataclass
class Census:
    """How many items in each place hold any of a tenant's markers, of how many."""

    places: dict[str, tuple[int, int]]

    def holding(self) -> int:
        return sum(h for h, _ in self.places.values())

    def lines(self) -> list[str]:
        return [f"{name}: {h} of {n}" for name, (h, n) in self.places.items()]


def _holds(value: Any, markers: Sequence[str]) -> bool:
    text = repr(value)
    return any(m in text for m in markers)


def census(
    markers: Sequence[str],
    *,
    state: Mapping[str, Any] | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    saver: Any = None,
    store: BaseStore | None = None,
    roots: Sequence[Path] = (),
) -> Census:
    """Count MARKERS in every place a run's files and messages live: the final
    state (files and messages), the state at every checkpoint of the thread
    (HISTORY, what a fork can restore), every entry the checkpointer stores
    (snapshots and the write log), every store item in every namespace, and every
    file under the disk ROOTS."""
    places: dict[str, tuple[int, int]] = {}
    if state is not None:
        files = state.get("files") or {}
        places["state files"] = (
            sum(_holds(v, markers) for v in files.values()), len(files)
        )
        msgs = state.get("messages") or []
        places["state messages"] = (sum(_holds(m, markers) for m in msgs), len(msgs))
    if history is not None:
        places["checkpoint files"] = (
            sum(_holds(h.get("files"), markers) for h in history), len(history)
        )
        places["checkpoint messages"] = (
            sum(_holds(h.get("messages"), markers) for h in history), len(history)
        )
    if saver is not None:
        entries = _saver_entries(saver)
        places["checkpointer entries"] = (
            sum(_holds(e, markers) for e in entries), len(entries)
        )
    if store is not None:
        items = _all_items(store)
        places["store items"] = (sum(_holds(i.value, markers) for i in items), len(items))
    if roots:
        paths = [p for r in roots if r.exists() for p in r.rglob("*") if p.is_file()]
        places["disk files"] = (
            sum(any(m in p.read_text(encoding="utf-8", errors="replace") for m in markers)
                for p in paths),
            len(paths),
        )
    return Census(places)


def _saver_entries(saver: Any) -> list[Any]:
    """Every entry a checkpointer stores. In memory, its snapshot blobs and its write
    log. On SQLite (Chapter 15), every row of its `checkpoints` and `writes` tables:
    the in-memory saver's attributes are not there, and reading them would count
    nothing."""
    conn = getattr(saver, "conn", None)
    if isinstance(conn, sqlite3.Connection):
        with saver.lock:
            rows = [*conn.execute("SELECT checkpoint, metadata FROM checkpoints"),
                    *conn.execute("SELECT value FROM writes")]
        return rows
    return [*getattr(saver, "blobs", {}).values(), *getattr(saver, "writes", {}).values()]


def _all_items(store: BaseStore, namespace: tuple[str, ...] = ()) -> list[Any]:
    out: list[Any] = []
    offset = 0
    while True:
        page = store.search(namespace, limit=100, offset=offset)
        out.extend(page)
        if len(page) < 100:
            return out
        offset += 100


def tenant_threads(routes: RoutingMap, tenant: str, saver: Any) -> list[str]:
    head = routes.thread_prefix(tenant)
    return sorted({
        t.config["configurable"]["thread_id"] for t in saver.list(None)
        if str(t.config["configurable"]["thread_id"]).startswith(head)
    })


def _erase(saver: Any, store: Any) -> None:
    """Chapter 15: on SQLite a DELETE frees pages and leaves the deleted rows' bytes
    in them, and in the checkpointer's write-ahead log, until something overwrites
    them. So after a purge, VACUUM rewrites each file with no free page, and a
    TRUNCATE checkpoint copies the log into the checkpointer's file and empties it,
    its older frames included. Both are needed: VACUUM alone leaves the old frames
    in the log, and a checkpoint alone copies the free pages, bytes and all, back
    into the file. PRAGMA secure_delete is not needed on top. In memory, nothing
    to do."""
    for held in (saver, store):
        conn = getattr(held, "conn", None)
        if not isinstance(conn, sqlite3.Connection):
            continue
        with held.lock:
            conn.commit()
            conn.execute("VACUUM")
            busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        if busy:
            raise RuntimeError("purge: another connection holds the write-ahead log; "
                               "the purged rows' bytes may still be in it")


def purge(
    routes: RoutingMap, tenant: str, *, saver: Any, store: BaseStore, base: Path
) -> dict[str, int]:
    """Delete TENANT from every place the map puts its files: each of its threads
    from the checkpointer, its items from each store namespace (exact match only,
    because a store search is a prefix search), and its disk roots. On SQLite it
    then erases what the deletes left in the files (`_erase`)."""
    threads = tenant_threads(routes, tenant, saver)
    for thread in threads:
        saver.delete_thread(thread)
    items = 0
    for r in routes.routes:
        if r.kind != "store":
            continue
        ns = routes.namespace(r, tenant)
        for item in _all_items(store, ns):
            if tuple(item.namespace) == ns:
                store.delete(ns, item.key)
                items += 1
    files = 0
    for r in routes.routes:
        if r.kind == "filesystem":
            root = routes.root(r, tenant, base)
            if root.exists():
                files += sum(1 for p in root.rglob("*") if p.is_file())
                shutil.rmtree(root)
    out = {"threads": len(threads), "store_items": items, "disk_files": files}
    _erase(saver, store)
    # Chapter 6: a file's provenance tag goes with the file.
    tags = _purge_tags(store, tenant)
    return {**out, "tags": tags} if tags else out


def _purge_tags(store: BaseStore, tenant: str) -> int:
    from inquest.provenance import Policy

    try:
        ns = Policy.load().tag_namespace(tenant)
    except (KeyError, OSError):
        return 0
    n = 0
    for item in _all_items(store, ns):
        if tuple(item.namespace) == ns:
            store.delete(ns, item.key)
            n += 1
    return n
