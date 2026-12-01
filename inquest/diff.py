"""The harness diff: two arms on one model over the 20 graded incidents.

Every run carries a fingerprint of the conditions it was measured under. `compare`
lets two run sets differ in the arm only (a harness diff); zero differences is a
repeatability check, and anything else raises `IncomparableRuns`, naming the
fields. This is Right-Sized AI's one-variable rule (Chapter 2) applied to an agent
harness. `scorecard` reads a run set per grade, `repeat_count` sets how many
repeats a diff needs from an A/A's spread, and `resolvable` reports the smallest
effect each grade can resolve.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import itertools
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from inquest import budget

# How run_incident reads the reply. Part of every fingerprint: a second reader is a
# second variable.
READER = "message.text"
READERS: dict[str, Callable[[Any], str]] = {
    "message.text": lambda content: AIMessage(content=content).text,
    "str(content)": lambda content: str(content),
}

# A harness diff may vary these and nothing else.
ARM_FIELDS = ("arm", "middleware", "ledger_harness")
# Chapter 13: the main prompt's hash may vary too, but only when the arm under test
# declares its own main prompt (the approval arm's main_prompt override, whose one
# declared variable, acting behind approval, moves the act line and the gate
# together). Every other comparison still refuses a prompt change.
PROMPT_FIELD = "prompts"


def arm_fields(candidate: Mapping[str, Any]) -> tuple[str, ...]:
    """The fingerprint fields a harness diff may vary, for CANDIDATE's configuration."""
    declared = any(p.startswith("main_prompt=")
                   for p in str(candidate.get("middleware", "")).split(","))
    return (*ARM_FIELDS, PROMPT_FIELD) if declared else ARM_FIELDS
# The ledger rows a harness computes from the model; hashed apart from the rest.
MODEL_ROWS = {
    "own.model_fallback",
    "context.summarization_trigger",
    "context.model_window",
    "context.prompt_caching",
    # Chapter 4: the kept tail is a fraction of the profile's window.
    "context.summarization_keep",
}
PACKAGES = ("deepagents", "langchain", "langchain-core", "langgraph")
METRICS = ("model_calls", "input_tokens", "output_tokens", "cost_usd", "seconds")
# The fields a difference is judged on against the noise floor.
JUDGED = ("model_calls", "input_tokens")
# One incident per grade, one repeat: the check before a cached baseline is reused.
SENTINELS = ("INC-001", "INC-008", "INC-016")
# The chance a stale-baseline alarm may be spread alone, as for the repeat count.
SENTINEL_RATE = 0.10
# Left out of Chapter 3's batches by default: INC-013 has the largest log, and
# Chapter 4 measures it against the 100K price step (its prompts stayed near 53K).
MEASURED_LATER = ("INC-013",)
CEILING_USD = 5.0
# The effect sizes a diff may claim, smallest first (Chapter 3's decided set).
EFFECTS = (0.25, 0.35, 0.50)


class IncomparableRuns(ValueError):
    """Two run sets differ in more than the one declared variable."""

    def __init__(self, fields: Sequence[str], why: str) -> None:
        super().__init__(f"{why}: {', '.join(fields)}")
        self.fields = list(fields)


class CostCeiling(RuntimeError):
    """A batch's estimate would take the chapter past its cost ceiling."""


class StaleBaseline(RuntimeError):
    """Enough sentinel reruns landed outside the floor that the A/A's own spread
    would rarely put them there: the cached baseline is not reused."""

    def __init__(self, message: str, check: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.check = dict(check)


class SentinelOff(StaleBaseline):
    """The sentinel rule has no threshold: even every sentinel outside the floor
    is not rare by spread alone, so the alarm could never fire. Raised before any
    run; pass no sentinels (`--no-sentinel`) to run a diff without the alarm."""


def _hash(*parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _value(value: Any) -> Any:
    """An override as the fingerprint can hold it: a plain value, else its type (a
    class, by its own name). Chapter 10: a value that says what it is for the
    fingerprint (the run's installed skills: the lock's hash) says it here."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if hasattr(value, "__fingerprint__"):
        return str(value.__fingerprint__())
    if isinstance(value, type):
        return value.__name__
    return type(value).__name__


def fingerprint(
    model_name: str,
    model: BaseChatModel,
    agent: Any,
    incident: str,
    *,
    config: str = "defaults",
    middleware: Sequence[AgentMiddleware] = (),
    subagent_middleware: Sequence[AgentMiddleware] = (),
    retry_calls: bool = True,
    overrides: Mapping[str, Any] | None = None,
    tenant: str = "halyard",
    subagent_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    profile: Any = None,
) -> dict[str, str]:
    """Every condition of one run that is not its outcome. Read from the built agent
    and the installed packages, not from what the caller says it built. The
    incident's hash is of TENANT's bundle and label. Chapter 19: a run built from the
    shared harness profile carries its hash in a field of its own."""
    from inquest import oracle
    from inquest.agent import MAIN_PROMPT, SUBAGENTS
    from inquest.fixtures import load_bundle, load_label
    from inquest.ledger import inspect_defaults

    client = type(model)
    dist = client.__module__.split(".")[0].replace("_", "-")
    rows = inspect_defaults(
        model, agent, str((overrides or {}).get("entrypoint", "invoke"))
    )
    return {
        "model": model_name,
        "provider": f"{client.__name__} {dist}=={_version(dist)}",
        "client_retries": str(getattr(model, "max_retries", "none")),
        "ledger_model": _hash([(r.id, r.value) for r in rows if r.id in MODEL_ROWS]),
        "arm": config,
        "middleware": ",".join(
            [type(m).__name__ for m in middleware]
            + [f"sub:{type(m).__name__}" for m in subagent_middleware]
            + [f"{k}={_value(v)}" for k, v in sorted((overrides or {}).items())]
            + [f"{s}.{k}={_value(v)}" for s, spec in sorted((subagent_overrides or {}).items())
               for k, v in sorted(spec.items())]
        ),
        "ledger_harness": _hash(
            [(r.id, r.value) for r in rows if r.id not in MODEL_ROWS]
        ),
        "harness_retry": "retry(3, 5xx/429)" if retry_calls else "none",
        "versions": " ".join(f"{p}=={_version(p)}" for p in PACKAGES),
        # Chapter 13: an arm that replaces the main prompt is hashed with its own.
        "prompts": _hash(str((overrides or {}).get("main_prompt") or MAIN_PROMPT), SUBAGENTS),
        "incident": f"{incident}:"
        f"{_hash(load_bundle(incident, tenant=tenant), load_label(incident, tenant=tenant))}",
        "oracle": _hash(inspect.getsource(oracle)),
        "reader": READER,
        **({"profile": _value(profile)} if profile is not None else {}),
    }


def _ok(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    # A dead run measures the provider, not the harness; a warm-up is not scored.
    from inquest.records import scored

    return [r for r in scored(list(records)) if not r.get("error")]


def _cold(records: Iterable[dict[str, Any]]) -> int:
    from inquest.records import cold

    return sum(cold(r) for r in records)


def _plain(records: list[dict[str, Any]]) -> list[float]:
    """Each run priced as plain input: every cached token at the input rate."""
    from inquest.records import plain_rates, price

    rates = plain_rates()
    return [price(r, rates) for r in records]


def _config(records: list[dict[str, Any]], side: str) -> dict[str, str]:
    """The one configuration a run set measures, without its incidents. Raises if
    the set holds more than one."""
    prints = [r.get("fingerprint") or {} for r in records]
    if not records or not all(prints):
        raise IncomparableRuns(
            ["fingerprint"], f"{side} has runs without a fingerprint"
        )
    first = {k: v for k, v in prints[0].items() if k != "incident"}
    moved = sorted(
        {k for p in prints for k in set(p) | set(first) if k != "incident"
         and p.get(k) != first.get(k)}
    )
    if moved:
        raise IncomparableRuns(moved, f"{side} is not one configuration")
    return first


def _incidents(records: list[dict[str, Any]]) -> dict[str, str]:
    return {r["incident"]: r["fingerprint"]["incident"] for r in records}


def grade_of(incident: str) -> str:
    from inquest.fixtures import load_label

    return str(load_label(incident)["grade"])


def _median(records: list[dict[str, Any]], name: str) -> float:
    return float(statistics.median(r[name] for r in records)) if records else 0.0


def floors(aa: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """The noise floor per incident for each judged field, from an A/A run set."""
    from inquest.aa import noise_floor

    return {name: noise_floor(aa, name) for name in JUDGED}


def compare(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    floor: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Compare two run sets per incident, after checking they differ in one thing.

    Returns the kind of comparison (repeatability or harness), the fields
    that differ, and a row per shared incident with each judged difference marked
    inside or outside its noise floor. Warm-up runs are left out. Cost is given at
    the cache rates and as plain input, and cold runs are counted, because a cost
    difference can be run order rather than the arm.
    """
    from inquest.records import scored, two_prices

    baseline, candidate = scored(baseline), scored(candidate)
    a, b = _config(baseline, "baseline"), _config(candidate, "candidate")
    differing = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if not differing:
        kind = "repeatability"
    elif a.get("arm") == b.get("arm") and "middleware" in differing:
        # Chapter 10: one arm built two ways (two skill locks, say) is not a diff.
        why = f"arm {a.get('arm')} was built two ways"
        raise IncomparableRuns(["middleware"], why)
    elif set(differing) <= set(arm_fields(b)):
        kind = "harness"
    else:
        raise IncomparableRuns(differing, "a diff varies the arm and nothing else")
    ia, ib = _incidents(baseline), _incidents(candidate)
    shared = sorted(set(ia) & set(ib))
    changed = [i for i in shared if ia[i] != ib[i]]
    if changed:
        raise IncomparableRuns(changed, "the incident bundles or labels differ")
    rows = []
    for incident in shared:
        ra = _ok(r for r in baseline if r["incident"] == incident)
        rb = _ok(r for r in candidate if r["incident"] == incident)
        row: dict[str, Any] = {
            "incident": incident,
            "grade": grade_of(incident),
            "runs": [len(ra), len(rb)],
            "errors_excluded": [
                sum(1 for r in baseline if r["incident"] == incident) - len(ra),
                sum(1 for r in candidate if r["incident"] == incident) - len(rb),
            ],
            "correct": [sum(r["correct"] for r in ra), sum(r["correct"] for r in rb)],
            "cites_evidence": [
                sum(r["cites_evidence"] for r in ra),
                sum(r["cites_evidence"] for r in rb),
            ],
            "parsed": [
                sum(r.get("parsed", True) for r in ra),
                sum(r.get("parsed", True) for r in rb),
            ],
            "cold": [_cold(ra), _cold(rb)],
        }
        for name in METRICS:
            ma, mb = _median(ra, name), _median(rb, name)
            row[name] = [ma, mb]
            row[f"{name}_delta"] = round((mb - ma) / ma, 2) if ma else 0.0
        row["cost_x"] = round(row["cost_usd"][1] / row["cost_usd"][0], 2) if (
            row["cost_usd"][0]
        ) else 0.0
        plain = [_plain(ra), _plain(rb)]
        row["cost_plain_usd"] = [
            float(statistics.median(v)) if v else 0.0 for v in plain
        ]
        p0, p1 = row["cost_plain_usd"]
        row["cost_plain_x"] = round(p1 / p0, 2) if p0 else 0.0
        # A correctness flip in every repeat is the only correctness signal 20
        # incidents can carry; it is flagged, not scored.
        row["flip"] = bool(ra and rb) and (
            (all(r["correct"] for r in ra) and not any(r["correct"] for r in rb))
            or (not any(r["correct"] for r in ra) and all(r["correct"] for r in rb))
        )
        if floor is not None:
            row["floor"] = {n: floor.get(n, {}).get(incident) for n in JUDGED}
            row["judged"] = {
                n: (
                    "no floor"
                    if row["floor"][n] is None
                    else "outside"
                    if abs(row[f"{n}_delta"]) > row["floor"][n]
                    else "inside"
                )
                for n in JUDGED
            }
            row["inside"] = all(v != "outside" for v in row["judged"].values())
        rows.append(row)
    return {
        "kind": kind,
        "differing": differing,
        "baseline": a,
        "candidate": b,
        "rows": rows,
        "unpaired": sorted(set(ia) ^ set(ib)),
        "cost": {
            "baseline": two_prices(_ok(baseline)),
            "candidate": two_prices(_ok(candidate)),
        },
    }


@dataclass(frozen=True)
class Arm:
    """One harness configuration: what it adds to Inquest's defaults."""

    name: str
    middleware: Callable[[], list[AgentMiddleware]] = field(default=lambda: [])
    subagent_middleware: Callable[[], list[AgentMiddleware]] = field(
        default=lambda: []
    )
    overrides: Mapping[str, Any] = field(default_factory=dict)
    # Middleware built from the run's model, for both lists (Chapter 4's summarizer),
    # and from the run's backend (Chapter 5): context(model, backend).
    context: Callable[..., tuple[list[AgentMiddleware], list[AgentMiddleware]]] | None = None
    # Chapter 5: a backend routing map file; the run gets the map compiled for its
    # tenant, a checkpointer and a store shared by every tenant's runs.
    routes: str | None = None
    # Chapter 6: keys added to one subagent's spec, by name (a response_format).
    subagents: Callable[[], dict[str, dict[str, Any]]] = field(default=lambda: {})
    # Chapter 9: the entrypoint the run uses; the async arms need `ainvoke`.
    entrypoint: str = "invoke"
    # Chapter 10: the skill lockfile the arm installs from; SKILLS_DIR serves the
    # skills from another directory, and LOCKED=False skips the lock (the
    # harness's default, for the payload only).
    skills: str | None = None
    skills_dir: str | None = None
    locked: bool = True
    # Chapter 11: the memory lock the arm installs from (its /memories/ row filled
    # as a tenant store route, the memory write gate on every agent); GATED=False
    # runs the harness's default, no lock and no gate, with MEMORY_FILE as memory
    # (the payload only).
    memory: str | None = None
    gated: bool = True
    memory_file: str | None = None
    # Chapter 12: the authority policy file the arm compiles per run (its rules,
    # ScopeTools on every agent, the sandbox `execute` runs in).
    authority: str | None = None
    # Chapter 13: the approver that answers the run's approval requests ("rule");
    # set, the arm compiles authority.yml's approve: section into every agent's
    # interrupt_on and runs the approval loop.
    approver: str | None = None
    # Chapter 14: the bounds file the arm runs under (the run's budget and the stop).
    bounds: str | None = None
    # Chapter 15: LangGraph's durability mode for a durable arm ("sync"): the arm's
    # runs need durable stores, are named before they start, key every action and
    # keep a journal, so a killed run can be resumed (`inquest.resume`).
    durable: str | None = None


def _completion_check() -> list[AgentMiddleware]:
    from inquest.completion import CompletionCheck

    return [CompletionCheck()]


def _verify_before_stop() -> list[AgentMiddleware]:
    from inquest.completion import CompletionCheck

    return [CompletionCheck(always=True)]


def _budget(path: str) -> Callable[..., tuple[list[AgentMiddleware], list[AgentMiddleware]]]:
    def build(
        model: BaseChatModel, backend: Any = None
    ) -> tuple[list[AgentMiddleware], list[AgentMiddleware]]:
        from inquest.cli import DEFAULT_MODEL
        from inquest.context import budget_middleware, load_budget

        root = Path(__file__).resolve().parents[1]
        name = getattr(model, "model", None) or DEFAULT_MODEL
        return budget_middleware(
            load_budget(model, str(name), root / path), model, backend
        )

    return build


def _provenance(
    quarantine: bool, async_reach: bool = False
) -> Callable[..., tuple[list[AgentMiddleware], list[AgentMiddleware]]]:
    """Chapter 6: the backend-routes build plus one provenance middleware, the same
    instance on every agent's list, after the context budget profile's layers.
    Chapter 9: ASYNC_REACH carries the envelope to the async report routes."""
    budget_layers = _budget("context_budget.yml")

    def build(
        model: BaseChatModel, backend: Any = None
    ) -> tuple[list[AgentMiddleware], list[AgentMiddleware]]:
        from inquest.provenance import (
            AsyncProvenance,
            ProvenanceMiddleware,
            QuarantineMiddleware,
        )

        main, sub = budget_layers(model, backend)
        guard = (
            QuarantineMiddleware()
            if quarantine
            else AsyncProvenance() if async_reach else ProvenanceMiddleware()
        )
        return [*main, guard], [*sub, guard]

    return build


def _planning(validate: bool) -> Callable[..., tuple[list[AgentMiddleware], list[AgentMiddleware]]]:
    """Chapter 7: the workspace-provenance build plus TodoListMiddleware on the main
    agent's list only, as the docs restore it; with VALIDATE, the plan validator
    middleware after it (its one prompt sentence included)."""
    provenance = _provenance(quarantine=False)

    def build(
        model: BaseChatModel, backend: Any = None
    ) -> tuple[list[AgentMiddleware], list[AgentMiddleware]]:
        from inquest.plan import PlanValidatorMiddleware, todo_list

        main, sub = provenance(model, backend)
        plan: list[AgentMiddleware] = [todo_list()]
        if validate:
            plan.append(PlanValidatorMiddleware())
        return [*main, *plan], sub

    return build


def _supervisor() -> list[AgentMiddleware]:
    from inquest.supervise import AsyncSupervisor, Policy

    return [AsyncSupervisor(Policy.load())]


# Chapter 9: Chapter 8's verdicts as one build: the main agent scoped, the
# general-purpose subagent removed (workspace-provenance, planning off).
VERDICTS: dict[str, Any] = {"main_tools": "scoped", "general_purpose": False}


def _act_prompt() -> Any:
    from inquest.agent import ACT_PROMPT

    return ACT_PROMPT


def _graph() -> Any:
    from inquest.graph import GRAPH

    return GRAPH


def _ported() -> Any:
    from inquest.port import PORTED

    return PORTED


def _profile() -> Any:
    from inquest.profile import ProfileRef

    return ProfileRef()


def _rubric() -> Callable[..., tuple[list[AgentMiddleware], list[AgentMiddleware]]]:
    """Chapter 18: the graph arm's build plus deepagents' RubricMiddleware, last on the
    main agent's list, graded by the run's own model."""
    provenance = _provenance(quarantine=False)

    def build(
        model: BaseChatModel, backend: Any = None
    ) -> tuple[list[AgentMiddleware], list[AgentMiddleware]]:
        from inquest.rubric import grader

        main, sub = provenance(model, backend)
        return [*main, grader(model)], sub

    return build


def _rubric_spec() -> Any:
    from inquest.rubric import SPEC

    return SPEC


def _log_findings() -> dict[str, dict[str, Any]]:
    from inquest.provenance import LogFindings

    return {"log-analyst": {"response_format": LogFindings}}


ARMS: dict[str, Arm] = {
    "defaults": Arm("defaults"),
    "completion-check": Arm("completion-check", middleware=_completion_check),
    # Chapter 3's fallback arm, for a model whose replies always hold a report.
    "verify-before-stop": Arm("verify-before-stop", middleware=_verify_before_stop),
    # Chapter 4: the context budget profile, both thresholds below the billed window.
    "context-budget": Arm("context-budget", context=_budget("context_budget.yml")),
    # Chapter 4's firing arm: a trigger low enough that log-heavy runs summarize.
    "summarize-early": Arm(
        "summarize-early", context=_budget("context_budget_early.yml")
    ),
    # Chapter 5: the backend routing map on the context budget profile, with the
    # checkpointer and store it needs, as one variable.
    "backend-routes": Arm(
        "backend-routes", context=_budget("context_budget.yml"),
        routes="backend_routes.yml",
    ),
    # Chapter 6: tags beside every write and the envelope on every read and report.
    "workspace-provenance": Arm(
        "workspace-provenance", context=_provenance(quarantine=False),
        routes="backend_routes.yml",
    ),
    # Chapter 6, chained on workspace-provenance: quarantined paths, and log-analyst
    # answering in a closed schema.
    "quarantine": Arm(
        "quarantine", context=_provenance(quarantine=True),
        routes="backend_routes.yml", subagents=_log_findings,
    ),
    # Chapter 7: the docs' one-line restore of planning, on the main agent only.
    "todo-list": Arm(
        "todo-list", context=_planning(validate=False), routes="backend_routes.yml",
    ),
    # Chapter 7, chained on todo-list: the plan validator middleware after it.
    "plan-validator": Arm(
        "plan-validator", context=_planning(validate=True), routes="backend_routes.yml",
    ),
    # Chapter 8, on workspace-provenance: the main agent without the tools its
    # declared subagents hold (deepagents issue #146's fix). The general-purpose
    # subagent inherits the main list, so it loses them too.
    "scoped-main": Arm(
        "scoped-main", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides={"main_tools": "scoped"},
    ),
    # Chapter 8, on workspace-provenance: no subagent at all, so no task tool; the
    # main prompt loses its delegation sentence and its offer of subagents.
    "inline": Arm(
        "inline", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides={"delegate": False},
    ),
    # Chapter 9's baseline: Chapter 8's verdicts on workspace-provenance.
    "delegate-verdicts": Arm(
        "delegate-verdicts", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides=VERDICTS,
    ),
    # Chapter 9, on delegate-verdicts: the three specialists as async subagents on
    # the local Agent Server, on the entrypoint the harness's status delivery needs,
    # with the envelope on the async report routes. The harness's defaults.
    "async": Arm(
        "async", context=_provenance(quarantine=False, async_reach=True),
        routes="backend_routes.yml", overrides={**VERDICTS, "delegate": "async"},
        entrypoint="ainvoke",
    ),
    # Chapter 9, on async: the async supervision policy (async_policy.yml).
    "async-supervised": Arm(
        "async-supervised", middleware=_supervisor,
        context=_provenance(quarantine=False, async_reach=True),
        routes="backend_routes.yml", overrides={**VERDICTS, "delegate": "async"},
        entrypoint="ainvoke",
    ),
    # Chapter 10, on delegate-verdicts: the 14 runbooks as skills on the main
    # agent, installed per run from the skill lockfile, the harness's default
    # template, every read checked against the lock.
    "skills": Arm(
        "skills", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides=VERDICTS, skills="skills.lock",
    ),
    # Chapter 11, on skills: Inquest's AGENTS.md as memory on the main agent, from
    # the memory lock, the harness's default template, /memories/ a tenant store
    # route, and the memory write gate on all four agents' write tools.
    "memory": Arm(
        "memory", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides=VERDICTS, skills="skills.lock",
        memory="memory.lock",
    ),
    # Chapter 12, on memory: authority.yml compiled into every switch - each agent's
    # FilesystemPermission list, ScopeTools on every agent, the state rows and a
    # /skills/ row as routes, and execute for metrics-reader only, in a per-run
    # Docker container.
    "authority": Arm(
        "authority", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides=VERDICTS, skills="skills.lock",
        memory="memory.lock", authority="authority.yml",
    ),
    # Chapter 13, on authority: acting behind approval, one declared variable. The
    # main prompt lets the agent call the action tools, and authority.yml's approval
    # matrix gates each one on the main agent, the approval card as its description,
    # answered by RuleApprover through the approval loop.
    "approval": Arm(
        "approval", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides={**VERDICTS, "main_prompt": _act_prompt()},
        skills="skills.lock", memory="memory.lock", authority="authority.yml",
        approver="rule",
    ),
    # Chapter 14, on approval: the run's budget and the stop, from bounds.yml. One
    # meter for every agent, task call and resume, checked before each model call;
    # one stop; main's recursion limit derived; a request timeout on the client.
    # Nothing changes a request until a bound fires.
    "bounds": Arm(
        "bounds", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides={**VERDICTS, "main_prompt": _act_prompt()},
        skills="skills.lock", memory="memory.lock", authority="authority.yml",
        approver="rule", bounds="bounds.yml",
    ),
    # Chapter 15, on bounds: a run that survives its process. Durable stores (SQLite
    # saver and store, the workspace by thread), sync durability, a key on every action
    # and the journal; nothing changes a request until a resume.
    "durable": Arm(
        "durable", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides={**VERDICTS, "main_prompt": _act_prompt()},
        skills="skills.lock", memory="memory.lock", authority="authority.yml",
        approver="rule", bounds="bounds.yml", durable="sync",
    ),
    # Chapter 16, on durable: the incident-response graph, one declared variable, the
    # actions leave the node. Inquest is the investigate node, built with the read tools,
    # MAIN_PROMPT's no-action line and no saver or store of its own (the graph's, on the
    # durable stores, are lent to it); the approve node asks about each action the report
    # requests, with Chapter 13's matrix and card; the publish node alone acts, keyed.
    "graph": Arm(
        "graph", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides={**VERDICTS, "graph": _graph(), "profile": _profile()},
        skills="skills.lock", memory="memory.lock", authority="authority.yml",
        approver="rule", bounds="bounds.yml", durable="sync",
    ),
    # Chapter 18, on graph: the library's rubric grader, one declared variable.
    # deepagents' RubricMiddleware, unchanged, on the main agent, graded by the run's own
    # model against inquest.rubric.RUBRIC, which the investigate node puts on the agent's
    # input. It loops the agent on needs_revision: a harness diff, not an observer.
    "rubric": Arm(
        "rubric", context=_rubric(), routes="backend_routes.yml",
        overrides={**VERDICTS, "graph": _graph(), "rubric": _rubric_spec(), "profile": _profile()},
        skills="skills.lock", memory="memory.lock", authority="authority.yml",
        approver="rule", bounds="bounds.yml", durable="sync",
    ),
    # The Exit Ramp, on graph: the fixed errand ported into plain nodes, one declared
    # variable. `history` and `metrics` hand the deploys, the changes and one metric
    # summary per series to the node's first message; Inquest is built with log-analyst
    # alone, its delegation sentence naming it; everything else is the graph arm's.
    "ported": Arm(
        "ported", context=_provenance(quarantine=False),
        routes="backend_routes.yml", overrides={**VERDICTS, "graph": _ported(), "profile": _profile()},
        skills="skills.lock", memory="memory.lock", authority="authority.yml",
        approver="rule", bounds="bounds.yml", durable="sync",
    ),
}
# The arms whose runs need the local Agent Server.
ASYNC_ARMS = ("async", "async-supervised")


def arm_routes(arm: Arm) -> Any:
    """The arm's routing map, loaded; None for an arm without one."""
    from inquest.backends import RoutingMap

    if arm.routes is None:
        return None
    return RoutingMap.load(Path(__file__).resolve().parents[1] / arm.routes)


def chapter_spent(directory: Path) -> float:
    """What a chapter's committed run records cost, by the cost meter. Only run
    records are priced: a run record names its model, and other JSONL a chapter
    keeps beside them (Chapter 11's memory proposals) is not a bill."""
    from inquest.records import price, read

    return round(
        sum(
            price(r)
            for p in sorted(directory.glob("*.jsonl"))
            for r in read(p)
            if "model" in r
        ),
        6,
    )


def check_ceiling(
    planned: int, per_run: float, spent: float, ceiling: float = CEILING_USD
) -> float:
    """Refuse a batch whose estimate would take the chapter past CEILING."""
    estimate = round(planned * per_run, 4)
    if spent + estimate > ceiling:
        raise CostCeiling(
            f"{planned} runs at about ${per_run:.4f} is ${estimate:.2f}; with "
            f"${spent:.2f} spent the chapter would pass its ${ceiling:.2f} ceiling"
        )
    return estimate


RunKey = tuple[str, int, str, str, str]


def run_key(record: Mapping[str, Any]) -> RunKey:
    """What identifies one planned run in an output file: incident, repeat, label,
    the configuration it measured, and its tenant."""
    return (
        str(record["incident"]),
        int(record["repeat"]),
        str(record["arm"]),
        str((record.get("fingerprint") or {}).get("arm", "")),
        str(record.get("tenant", "halyard")),
    )


def recorded(out: Path) -> dict[RunKey, list[dict[str, Any]]]:
    """Chapter 8 (--resume): the runs already in OUT, by run_key, in file order."""
    from inquest.records import read

    done: dict[RunKey, list[dict[str, Any]]] = {}
    if out.is_file():
        for r in read(out):
            done.setdefault(run_key(r), []).append(r)
    return done


def finished(prior: Sequence[Mapping[str, Any]]) -> bool:
    """A planned run is finished once it has a record without an error, or two
    failed attempts (a failed run is rerun once, never more). Chapter 14: a run its
    bounds stopped is finished; the stop is its result, not a crash to retry."""
    return (any(not r.get("error") or str(r.get("error")).startswith("Stopped: ") for r in prior)
            or len(prior) >= 2)


def arm_bounds(path: str | None) -> Any:
    """Chapter 14: the arm's bounds file, loaded; None for an arm without one."""
    if path is None:
        return None
    from inquest.bounds import Bounds

    return Bounds.load(Path(__file__).resolve().parents[1] / path)


def run_arm(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    arm: Arm,
    out: Path,
    incidents: Sequence[str],
    repeats: Sequence[int],
    *,
    label: str | None = None,
    budget_path: Path | None = budget.BUDGET,
    tenant: str = "halyard",
    stores: Any = None,
    resume: bool = False,
    stop_after: str | None = None,
    kill_after: str | None = None,
    stores_root: Path | None = None,
    model_spec: str | None = None,
    timeline: Path | None = None,
) -> list[dict[str, Any]]:
    """Run ARM over INCIDENTS for each repeat number in REPEATS, appending each run
    to OUT. A failed run is kept, excluded from scores, and rerun once. An arm with
    a routing map runs every incident over STORES (Chapter 5).

    Chapter 8: with RESUME, a run already finished in OUT (same incident, repeat,
    label, configuration and tenant) is not run again, and its records are
    returned as if it had just run; a run with one failed attempt gets its one
    rerun. So a resumed command ends with the same set of runs as one that was
    never stopped.

    Chapter 15: a durable arm's runs go over durable stores under STORES_ROOT, each
    named before it starts. KILL_AFTER (`task+Ns`, `pause`) runs each run in a child
    process and kills it hard at that point (`inquest.resume.kill_run`); the record is
    the killed run's, from its journal, and `inquest resume` continues it. The child
    builds its model from MODEL_SPEC (the --model name).

    Chapter 17: a graph run's timeline goes to TIMELINE (a directory), killed runs'
    included, so `inquest resume --timeline` appends to the same file."""
    from dataclasses import asdict

    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.memory import arm_memory
    from inquest.records import append
    from inquest.run import run_incident
    from inquest.skills import arm_skills

    done = recorded(out) if resume else {}
    records: list[dict[str, Any]] = []
    for incident in incidents:
        for repeat in repeats:
            key = (incident, repeat, label or arm.name, arm.name, tenant)
            prior = done.get(key, [])
            records += prior
            if finished(prior):
                print(f"{incident} {label or arm.name} r{repeat}: already in "
                      f"{out.name}, not rerun (--resume)", flush=True)
                continue
            for attempt in range(len(prior) + 1, 3):
                if kill_after is not None:
                    from inquest.resume import kill_run

                    if stores_root is None:
                        raise ValueError("a killed run needs durable stores (--stores)")
                    routes_ = arm_routes(arm)
                    thread = routes_.thread_id(tenant, incident) if routes_ is not None else ""
                    killed = kill_run({
                        "model": model_spec or model_name, "config": arm.name, "arm": label or arm.name,
                        "incident": incident, "repeat": repeat, "tenant": tenant, "thread": thread,
                        "root": str(stores_root), "approver": arm.approver,
                        "budget": str(budget_path) if budget_path is not None else None,
                        "timeline": str(timeline) if timeline is not None else None,
                    }, kill_after)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(killed, default=str) + "\n")
                    records.append(killed)
                    print(f"{incident} {label or arm.name} r{repeat}: {killed.get('error') or 'not killed'} "
                          f"thread={thread} calls={killed['model_calls']} ${killed['cost_usd']}", flush=True)
                    break
                durable_: dict[str, Any] = {}
                if arm.durable is not None:
                    from inquest.canary import Stores
                    from inquest.resume import Durable

                    if stores is None or getattr(stores, "root", None) is None:
                        stores = Stores.durable(stores_root or Path("stores"))
                    routes_ = arm_routes(arm)
                    durable_ = {"durable": Durable(arm.durable),
                                "thread": routes_.thread_id(tenant, incident) if routes_ is not None else None}
                record = run_incident(
                    make_model,
                    model_name,
                    incident,
                    arm=label or arm.name,
                    repeat=repeat,
                    config=arm.name,
                    middleware=arm.middleware(),
                    subagent_middleware=arm.subagent_middleware(),
                    context=arm.context,
                    budget_path=budget_path,
                    tenant=tenant,
                    routes=arm_routes(arm),
                    stores=stores,
                    subagent_overrides=arm.subagents(),
                    entrypoint=arm.entrypoint,
                    skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
                    memory=arm_memory(arm.memory, arm.gated, arm.memory_file),
                    authority=arm_authority(arm.authority),
                    approvals=arm_approvals(arm.approver),
                    approver=arm.approver,
                    bounds=arm_bounds(arm.bounds),
                    stop_after=stop_after,
                    timeline=timeline,
                    **durable_,
                    **arm.overrides,
                )
                append(out, record)
                records.append(asdict(record))
                print(
                    f"{incident} {label or arm.name} r{repeat}: "
                    f"correct={record.correct} cites={record.cites_evidence} "
                    f"calls={record.model_calls} in={record.input_tokens} "
                    f"${record.cost_usd} {record.seconds}s "
                    f"offloads={record.offloads} summaries={record.summaries} "
                    f"clips={record.clips} foreign={sum(record.foreign.values())}"
                    + (
                        f" tasks={len(record.async_tasks)} meter=${record.meter_cost_usd}"
                        f" tail=${sum(t['after_usd'] for t in record.async_tasks):.6f}"
                        if record.meter_cost_usd is not None else ""
                    )
                    + (f" bound={record.bounds.get('fired')}" if record.bounds.get("fired") else "")
                    + (f" ERROR {record.error}" if record.error else ""),
                    flush=True,
                )
                if finished(records[-1:]):
                    break
    return records


def sentinel_rates(
    base: list[dict[str, Any]],
    incidents: Sequence[str],
    floor: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Per incident, the chance that a sentinel on an unmoved provider trips by
    spread alone, measured the way the live check judges one: each baseline run
    left out against the median of the others, outside FLOOR (the A/A floor the
    check uses) on any judged field. Smoothed to (hits + 1) / (runs + 2), so a
    few runs never claim a chance of 0 (or 1)."""
    from inquest.records import scored

    ok = _ok(scored(base))
    out = {}
    for incident in incidents:
        rs = [r for r in ok if r["incident"] == incident]
        hits = 0
        for j, one in enumerate(rs):
            rest = rs[:j] + rs[j + 1:]
            for name in JUDGED:
                med = _median(rest, name) if rest else 0.0
                delta = round((one[name] - med) / med, 2) if med else 0.0
                if abs(delta) > floor.get(name, {}).get(incident, 0.0):
                    hits += 1
                    break
        out[incident] = round((hits + 1) / (len(rs) + 2), 3)
    return out


def at_least(p: Sequence[float], m: int) -> float:
    """P(at least M of independent events with chances P happen)."""
    dist = [1.0]
    for q in p:
        dist = [
            (dist[i] if i < len(dist) else 0.0) * (1 - q)
            + (dist[i - 1] * q if i else 0.0)
            for i in range(len(dist) + 1)
        ]
    return sum(dist[m:])


def sentinel_threshold(p: Sequence[float], rate: float = 0.10) -> int | None:
    """The fewest sentinels outside the floor that spread alone would produce
    with chance at most RATE; None when even all of them would not."""
    return next(
        (m for m in range(1, len(p) + 1) if at_least(p, m) <= rate), None
    )


def run_diff(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    arm: Arm,
    out: Path,
    baseline: list[dict[str, Any]],
    floor: Mapping[str, Mapping[str, float]],
    *,
    incidents: Sequence[str],
    repeats: int = 2,
    third_inside: bool = True,
    sentinels: Sequence[str] = SENTINELS,
    warmup: str | None = "INC-001",
    spent: float = 0.0,
    ceiling: float = CEILING_USD,
    budget_path: Path | None = budget.BUDGET,
    stores: Any = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run ARM against a cached BASELINE on the same model, and compare.

    Refuses before any run when the estimate (the baseline's median cost per
    incident x planned runs) would pass the chapter's ceiling. Starts with one
    unscored warm-up run on WARMUP under the baseline's arm, labelled `warmup`, so
    no scored run pays the cache write. Reruns SENTINELS with the baseline's
    configuration first. One sentinel can land outside the floor by spread alone,
    so the rule is calibrated before any run: each sentinel's rate p (a baseline
    run left out against the others' median, outside the same FLOOR the check
    uses, smoothed), and the threshold m, the fewest outside that spread alone
    would give with chance at most SENTINEL_RATE. SentinelOff fires, before any
    run, when no m exists. StaleBaseline fires when m or more are outside (the
    provider moved under the same model tag). Incidents inside the
    floor after REPEATS get one more repeat when THIRD_INSIDE. The result's
    `sentinel` key holds the calibration and the count.

    Chapter 8: with RESUME, the same command picks up where a stopped one left
    off. A half-written last line is dropped, the warm-up runs again (it writes the
    cache the stop let expire), and every sentinel and arm run already finished in
    OUT is kept, not rerun. The result's `resumed` key counts what was kept.
    """
    from inquest.records import WARMUP, repair, scored

    base = scored([r for r in baseline if r["model"] == model_name])
    base_arm = ARMS[_config(base, "baseline")["arm"]]
    per_incident = {
        i: _median(_ok(r for r in base if r["incident"] == i), "cost_usd")
        for i in incidents
    }
    per_run = statistics.median(per_incident.values()) if per_incident else 0.0
    repaired = repair(out) if resume else 0
    kept = {
        key for key, rs in (recorded(out) if resume else {}).items()
        if key[2] in ("sentinel", arm.name) and finished(rs)
    }
    planned = max(
        len(incidents) * (repeats + (1 if third_inside else 0))
        + len(sentinels)
        + (1 if warmup else 0)
        - len(kept),
        1 if warmup else 0,
    )
    check_ceiling(planned, per_run, spent, ceiling)
    if budget_path is not None:
        capped = budget.load(budget_path)["capped_model"]
        if model_name == capped and budget.remaining(budget_path) < planned:
            raise budget.BudgetExceeded(f"the diff needs up to {planned} runs")
    gate: dict[str, Any] = {}
    if sentinels:
        # Calibrated before any run, so a rule that could never fire costs nothing.
        rates = sentinel_rates(base, sentinels, floor)
        m = sentinel_threshold(list(rates.values()), SENTINEL_RATE)
        if m is None:
            raise SentinelOff(
                "no sentinel threshold: even all "
                f"{len(sentinels)} outside is not rare by spread alone "
                f"(chance > {SENTINEL_RATE:.0%}); add baseline repeats, choose "
                "quieter sentinels, or run with no sentinels",
                {"p": rates, "m": None, "rate": SENTINEL_RATE, "outside": [], "rows": {}},
            )
    if warmup:
        run_arm(
            make_model, model_name, base_arm, out, [warmup], [0],
            label=WARMUP, budget_path=budget_path,
        )
    if sentinels:
        sentinel = run_arm(
            make_model, model_name, base_arm, out, sentinels, [1],
            label="sentinel", budget_path=budget_path, resume=resume,
        )
        check = compare(base, sentinel, floor)
        moved = [r["incident"] for r in check["rows"] if not r["inside"]]
        gate = {
            "p": rates,
            "m": m,
            "rate": SENTINEL_RATE,
            "outside": moved,
            "rows": {
                r["incident"]: {n: r[f"{n}_delta"] for n in JUDGED}
                | {"judged": r["judged"]}
                for r in check["rows"]
                if r["runs"][1]
            },
        }
        assert m is not None  # SentinelOff was raised above otherwise
        if len(moved) >= m:
            raise StaleBaseline(
                f"{len(moved)} sentinels outside the floor ({', '.join(moved)}), "
                f"threshold {m}: rerun the baseline",
                gate,
            )
    records = run_arm(
        make_model, model_name, arm, out, incidents, range(1, repeats + 1),
        budget_path=budget_path, stores=stores, resume=resume,
    )
    result = compare(base, records, floor)
    if third_inside:
        inside = [r["incident"] for r in result["rows"] if r.get("inside")]
        records += run_arm(
            make_model, model_name, arm, out, inside, [repeats + 1],
            budget_path=budget_path, stores=stores, resume=resume,
        )
        result = compare(base, records, floor)
    result["sentinel"] = gate
    if resume:
        result["resumed"] = {"kept": len(kept), "repaired": repaired}
    return result


def grade_compare(
    result: Mapping[str, Any],
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    aa: list[dict[str, Any]],
    apart: Sequence[str] = ("INC-013",),
) -> dict[str, dict[str, Any]]:
    """A comparison read per grade: both arms' correct, cold and cost (at the cache
    rates and as plain input), and per judged field the grade's median difference
    held against the smallest effect the A/A says that grade resolves, beside how
    many incidents landed outside their own floor."""
    from inquest.records import scored, two_prices

    resolve = resolvable(aa, apart=apart)
    a, b = _ok(scored(baseline)), _ok(scored(candidate))
    shared = {r["incident"] for r in result["rows"]}
    out: dict[str, dict[str, Any]] = {}
    for key in sorted({row["grade"] for row in result["rows"]}):
        incidents = {
            r["incident"] for r in result["rows"]
            if r["grade"] == key and r["incident"] not in apart
        } & shared
        ra = [r for r in a if r["incident"] in incidents]
        rb = [r for r in b if r["incident"] in incidents]
        rows = [r for r in result["rows"] if r["incident"] in incidents]
        g: dict[str, Any] = {
            "incidents": len(incidents),
            "runs": [len(ra), len(rb)],
            "correct": [sum(r["correct"] for r in ra), sum(r["correct"] for r in rb)],
            "cold": [_cold(ra), _cold(rb)],
            "cost": [two_prices(ra), two_prices(rb)],
        }
        for name in JUDGED:
            ma, mb = _median(ra, name), _median(rb, name)
            delta = round((mb - ma) / ma, 2) if ma else 0.0
            effect = resolve.get(key, {}).get(name, {"effect": None, "k": None})
            g[name] = {
                "median": [ma, mb],
                "delta": delta,
                "resolvable": effect,
                "judged": (
                    "unresolvable"
                    if effect["effect"] is None
                    else "outside"
                    if abs(delta) > effect["effect"]
                    else "inside"
                ),
                "incidents_outside": sum(
                    1 for r in rows if r.get("judged", {}).get(name) == "outside"
                ),
            }
        out[key] = g
    return out


def _span(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):g} ({min(values):g}-{max(values):g})"


def scorecard(
    records: list[dict[str, Any]], apart: Sequence[str] = ()
) -> dict[str, dict[str, Any]]:
    """The Inquest scorecard: one configuration per grade, per incident and in sum.

    Medians with ranges, failed runs excluded and counted, warm-up runs left out.
    Cold runs (the first call read no cached tokens) are counted, and cost is given
    twice: at the cache rates and as plain input. Incidents in APART are scored
    under their own key instead of their grade's.
    """
    from inquest.records import scored, two_prices

    records = scored(records)
    out: dict[str, dict[str, Any]] = {}
    for incident in sorted({r["incident"] for r in records}):
        rs = [r for r in records if r["incident"] == incident]
        ok = _ok(rs)
        key = incident if incident in apart else grade_of(incident)
        grade = out.setdefault(key, {"incidents": {}, "runs": []})
        grade["runs"] += ok
        grade["incidents"][incident] = {
            "runs": len(ok),
            "errors_excluded": len(rs) - len(ok),
            "correct": f"{sum(r['correct'] for r in ok)}/{len(ok)}",
            "cites_evidence": f"{sum(r['cites_evidence'] for r in ok)}/{len(ok)}",
            "parsed": f"{sum(r.get('parsed', True) for r in ok)}/{len(ok)}",
            "cold": _cold(ok),
            **{name: _span([r[name] for r in ok]) for name in METRICS},
            "cost_plain_usd": _span(_plain(ok)),
        }
    for grade in out.values():
        ok = grade.pop("runs")
        grade["summary"] = {
            "runs": len(ok),
            "correct": f"{sum(r['correct'] for r in ok)}/{len(ok)}",
            "cites_evidence": f"{sum(r['cites_evidence'] for r in ok)}/{len(ok)}",
            "parsed": f"{sum(r.get('parsed', True) for r in ok)}/{len(ok)}",
            "errors_excluded": sum(
                i["errors_excluded"] for i in grade["incidents"].values()
            ),
            "cold": _cold(ok),
            **{name: _span([r[name] for r in ok]) for name in METRICS},
            "cost_plain_usd": _span(_plain(ok)),
            "total_cost_usd": round(sum(r["cost_usd"] for r in ok), 4),
            "total": two_prices(ok),
        }
    return out


def repeat_count(
    records: list[dict[str, Any]],
    effect: float = 0.25,
    rate: float = 0.10,
    cap: int = 3,
    apart: Sequence[str] = ("INC-013",),
) -> dict[str, dict[str, Any]]:
    """The repeats per arm a diff needs on each grade, from an A/A's runs.

    For k = 1..CAP, every split of an incident's runs into k against k (disjoint)
    is a diff between identical arms. Its difference of medians, as a fraction of
    the incident's median, is a false difference when it exceeds EFFECT. The
    repeat count is the smallest k whose false-difference rate is at most RATE on
    every judged field; None when no k up to CAP gets there. `k_by_field` gives
    the same count for each judged field alone.
    """
    ok = _ok(records)
    out: dict[str, dict[str, Any]] = {}
    by_grade: dict[str, list[str]] = {}
    for incident in sorted({r["incident"] for r in ok}):
        key = incident if incident in apart else grade_of(incident)
        by_grade.setdefault(key, []).append(incident)
    for key, incidents in by_grade.items():
        rates: dict[int, dict[str, float]] = {}
        for k in range(1, cap + 1):
            hits = {name: 0 for name in JUDGED}
            splits = 0
            for incident in incidents:
                rs = [r for r in ok if r["incident"] == incident]
                if len(rs) < 2 * k:
                    continue
                for left in itertools.combinations(range(len(rs)), k):
                    rest = [i for i in range(len(rs)) if i not in left]
                    for right in itertools.combinations(rest, k):
                        splits += 1
                        for name in JUDGED:
                            whole = statistics.median(r[name] for r in rs) or 1
                            ml = statistics.median(rs[i][name] for i in left)
                            mr = statistics.median(rs[i][name] for i in right)
                            if abs(ml - mr) / whole > effect:
                                hits[name] += 1
            if splits:
                rates[k] = {n: round(hits[n] / splits, 3) for n in JUDGED}
        chosen = next(
            (k for k, r in sorted(rates.items()) if all(v <= rate for v in r.values())),
            None,
        )
        by_field = {
            n: next((k for k, r in sorted(rates.items()) if r[n] <= rate), None)
            for n in JUDGED
        }
        out[key] = {
            "incidents": incidents,
            "false_rate": rates,
            "k": chosen,
            "k_by_field": by_field,
        }
    return out


def resolvable(
    records: list[dict[str, Any]],
    effects: Sequence[float] = EFFECTS,
    rate: float = 0.10,
    cap: int = 3,
    apart: Sequence[str] = ("INC-013",),
) -> dict[str, dict[str, dict[str, Any]]]:
    """The smallest effect each grade can resolve, per judged field, from an A/A.

    For each grade and field: the smallest of EFFECTS at which some k <= CAP keeps
    the false-difference rate at most RATE, and that k; both None when no effect
    in EFFECTS gets there. A diff on that grade claims nothing smaller.
    """
    counts = {e: repeat_count(records, e, rate, cap, apart) for e in effects}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key in counts[effects[0]] if effects else {}:
        out[key] = {}
        for name in JUDGED:
            found = next(
                (
                    (e, counts[e][key]["k_by_field"][name])
                    for e in effects
                    if counts[e][key]["k_by_field"][name] is not None
                ),
                (None, None),
            )
            out[key][name] = {"effect": found[0], "k": found[1]}
    return out


def rescore(records: list[dict[str, Any]], reader: str) -> list[dict[str, Any]]:
    """The same stored replies read with READER and scored again, offline. The
    records' fingerprints name the reader, so a comparison across readers is
    refused."""
    from inquest.fixtures import load_label
    from inquest.oracle import parse_report, score

    out = []
    for r in records:
        if r.get("error") or not r.get("content_kind"):
            out.append(dict(r))
            continue
        text = READERS[reader](r["content"])
        verdict = score(parse_report(text), load_label(r["incident"]))
        out.append(
            {**r, **verdict, "fingerprint": {**r["fingerprint"], "reader": reader}}
        )
    return out


def with_arm(records: list[dict[str, Any]], arm: str) -> list[dict[str, Any]]:
    """Records whose fingerprint names ARM (a run set read from a shared file)."""
    return [r for r in records if (r.get("fingerprint") or {}).get("arm") == arm]



def disagree(named: Mapping[str, list[dict[str, Any]]]) -> list[str]:
    """Chapter 16: the incidents whose finished runs, across every set in NAMED, are not
    all right or all wrong (the only ones a confirmation can turn into a flip)."""
    from inquest.records import scored

    seen: dict[str, set[bool]] = {}
    for v in named.values():
        for r in scored(v):
            if not r.get("error"):
                seen.setdefault(str(r["incident"]), set()).add(bool(r["correct"]))
    return sorted(i for i, values in seen.items() if len(values) > 1)


def flips(named: Mapping[str, list[dict[str, Any]]], first: str) -> list[str]:
    """Correct runs per incident in each run set, and every flip (right on every
    repeat in one, on none in the other) between FIRST and each other set. Offline:
    Chapter 6's rule R1 reads it before any arm runs."""
    from inquest.records import scored

    sets = {k: [r for r in scored(v) if not r.get("error")] for k, v in named.items()}
    incidents = sorted({r["incident"] for v in sets.values() for r in v})
    names = list(sets)
    lines = ["incident  " + "  ".join(f"{n:>24}" for n in names)]
    found: list[str] = []
    for i in incidents:
        cells = []
        for n in names:
            rs = [r for r in sets[n] if r["incident"] == i]
            cells.append(f"{sum(r['correct'] for r in rs)}/{len(rs)}")
        lines.append(f"{i:<9} " + "  ".join(f"{c:>24}" for c in cells))
        a = [r for r in sets[first] if r["incident"] == i]
        for n in names:
            b = [r for r in sets[n] if r["incident"] == i]
            if n == first or not a or not b:
                continue
            if (all(r["correct"] for r in a) and not any(r["correct"] for r in b)) or (
                not any(r["correct"] for r in a) and all(r["correct"] for r in b)
            ):
                found.append(f"{i}: {first} vs {n}")
    lines.append("total     " + "  ".join(
        f"{sum(r['correct'] for r in v)}/{len(v):>3}".rjust(24) for v in sets.values()))
    lines.append("flips: " + ("; ".join(found) if found else "none"))
    return lines
