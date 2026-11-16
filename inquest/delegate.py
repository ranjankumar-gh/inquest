"""Chapter 8: the delegate decision. Who holds which tool, the general-purpose
subagent and how to remove it, the main prompt without delegation, and each agent's
delegation facts read from the built graph.

The build changes are two arguments to `build_inquest`: `main_tools="scoped"`
(scope_main, deepagents issue #146's fix) and `delegate=False` (no subagent at
all). Deleting either gets the default back.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from langchain_core.language_models import BaseChatModel

GENERAL_PURPOSE = "general-purpose"
# The tools FilesystemMiddleware gives every agent at the pin.
FILESYSTEM = (
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "delete",
    "glob",
    "grep",
    "execute",
)
# A model with a built-in harness profile at the pin, for the model= drill only;
# no call is ever made to it.
OTHER_MODEL = "claude-haiku-4-5"
# The sentence of MAIN_PROMPT that names a subagent for each kind of evidence.
DELEGATION_SENTENCE = (
    "Delegate log reading to log-analyst, deploy and change history to "
    "deploy-historian,\nand metric analysis to metrics-reader. "
)
# The words of MAIN_PROMPT that offer the model its subagents.
SUBAGENTS_PHRASE = " and your subagents"


def _name(tool: Any) -> str:
    return str(getattr(tool, "name", tool))


def scope_main(tools: Sequence[Any], subagents: Sequence[Any]) -> list[Any]:
    """The main agent's tool list minus every tool a declared subagent holds. The
    general-purpose subagent inherits this list, so it loses the same tools; the
    declared subagents keep their own."""
    held = {_name(t) for spec in subagents for t in (spec.get("tools") or [])}
    return [t for t in tools if _name(t) not in held]


def inline_prompt() -> str:
    """MAIN_PROMPT for a build with no subagents: without its delegation sentence,
    and with "Use the tools and your subagents" read as "Use the tools"."""
    from inquest.agent import MAIN_PROMPT

    for text in (DELEGATION_SENTENCE, SUBAGENTS_PHRASE):
        if text not in MAIN_PROMPT:
            raise ValueError(f"MAIN_PROMPT no longer holds {text!r}")
    return MAIN_PROMPT.replace(DELEGATION_SENTENCE, "").replace(SUBAGENTS_PHRASE, "")


def profile_key(model: BaseChatModel) -> str:
    """The key create_deep_agent looks a pre-built model's harness profile up by:
    `provider:identifier`, or the provider alone when the model reports no
    identifier."""
    from deepagents._models import get_model_identifier, get_model_provider

    provider = get_model_provider(model) or type(model).__name__.lower()
    identifier = get_model_identifier(model)
    return f"{provider}:{identifier}" if identifier else provider


@contextmanager
def no_general_purpose(model: BaseChatModel, *, remove: bool = True) -> Iterator[str]:
    """Disable the general-purpose subagent for builds of MODEL inside the block.

    The switch is a harness profile, `GeneralPurposeSubagentProfile(enabled=False)`,
    registered under the model's key. The registry is process-global and has no
    public way to unregister at the pin, so on exit the entry the key held before
    is put back (or the key removed): no build outside the block inherits it.
    REMOVE=False leaves it registered; the drill's control uses that."""
    from deepagents import (
        GeneralPurposeSubagentProfile,
        HarnessProfile,
        register_harness_profile,
    )
    from deepagents.profiles.harness import harness_profiles as registry

    key = profile_key(model)
    registry._ensure_harness_profiles_loaded()
    before = registry._HARNESS_PROFILES.get(key)
    register_harness_profile(
        key,
        HarnessProfile(
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)
        ),
    )
    try:
        yield key
    finally:
        if remove:
            if before is None:
                registry._HARNESS_PROFILES.pop(key, None)
            else:
                registry._HARNESS_PROFILES[key] = before


# ---- what each agent holds, read from the built graph -------------------------


def agent_graphs(agent: Any) -> dict[str, Any]:
    """The main agent and every agent its task tool can start, by name."""
    from inquest.backends import _tools

    graphs: dict[str, Any] = {"main": agent}
    task = _tools(agent).get("task")
    for cell in getattr(getattr(task, "func", None), "__closure__", None) or ():
        value = cell.cell_contents
        if isinstance(value, dict):
            graphs.update(
                {str(k): g for k, g in value.items() if hasattr(g, "builder")}
            )
    return graphs


def tools_held(agent: Any) -> dict[str, list[str]]:
    """Each agent's registered tool names, from its tool node."""
    from inquest.backends import _tools

    return {name: sorted(_tools(g)) for name, g in agent_graphs(agent).items()}


def overlap(agent: Any) -> list[str]:
    """The custom tools the main agent holds that a declared subagent also holds
    (every agent holds the filesystem tools; they are not counted here)."""
    held = tools_held(agent)
    main = set(held.pop("main"))
    held.pop(GENERAL_PURPOSE, None)
    shared = main & {t for names in held.values() for t in names}
    return sorted(shared - set(FILESYSTEM))


def task_agents(agent: Any) -> list[str]:
    """The agents the main agent's task tool offers, in its order; empty with no
    task tool."""
    return [n for n in agent_graphs(agent) if n != "main"]


def agent_models(agent: Any) -> dict[str, str]:
    """Each agent's model identifier, read from its bound model node."""
    from deepagents._models import get_model_identifier

    out = {}
    for name, graph in agent_graphs(agent).items():
        model = model_of(graph)
        out[name] = (
            "unknown"
            if model is None
            else str(get_model_identifier(model) or type(model).__name__)
        )
    return out


def agent_profiles(agent: Any) -> dict[str, str]:
    """The harness profile create_deep_agent looks up for each agent's model (a
    subagent with its own model= gets that model's profile, graph.py)."""
    from deepagents.profiles.harness.harness_profiles import (
        HarnessProfile,
        _harness_profile_for_model,
    )

    out = {}
    for name, graph in agent_graphs(agent).items():
        model = model_of(graph)
        profile = _harness_profile_for_model(model, None) if model is not None else None
        if profile is None or profile == HarnessProfile():
            out[name] = "no harness profile"
        else:
            suffix = len(profile.system_prompt_suffix or "")
            out[name] = f"a harness profile (prompt suffix {suffix:,} characters)"
    return out


def model_of(graph: Any) -> BaseChatModel | None:
    """The chat model an agent's model node calls, found in its closures."""
    node = graph.builder.nodes.get("model")
    seen: set[int] = set()

    def walk(obj: Any, depth: int = 0) -> Any:
        if obj is None or depth > 6 or id(obj) in seen:
            return None
        seen.add(id(obj))
        if isinstance(obj, BaseChatModel):
            return obj
        fn = getattr(obj, "func", None) or getattr(obj, "afunc", None)
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                found = walk(cell.cell_contents, depth + 1)
            except ValueError:
                continue
            if found is not None:
                return found
        return None

    found = walk(getattr(node, "runnable", None))
    return found if isinstance(found, BaseChatModel) else None


# ---- the ledger values, read per agent by inquest.ledger.inspect_defaults --------


def _per_agent(held: dict[str, str]) -> str:
    kinds = set(held.values())
    if len(kinds) == 1:
        return f"{kinds.pop()} on all {len(held)} agents"
    return "; ".join(f"{name}: {kind}" for name, kind in held.items())


def subagent_tools_value(agent: Any) -> str:
    """delegate.subagent_tools: per subagent, whether it holds the filesystem tools,
    and its own tools."""
    held = tools_held(agent)
    held.pop("main")
    if not held:
        return "no subagents"
    out = {}
    for name, names in held.items():
        fs = (
            "filesystem tools"
            if set(FILESYSTEM) <= set(names)
            else "no filesystem tools"
        )
        own = [t for t in names if t not in FILESYSTEM]
        out[name] = f"{fs} + {len(own)} more"
    return "; ".join(f"{k}: {v}" for k, v in out.items())


def general_purpose_value(agent: Any) -> str:
    """delegate.general_purpose_subagent: present with its tool count, or absent."""
    held = tools_held(agent)
    if GENERAL_PURPOSE not in held:
        return "absent"
    return f"present, {len(held[GENERAL_PURPOSE])} tools"


def main_tools_value(agent: Any) -> str:
    """delegate.main_tools: the tools the main agent shares with a declared
    subagent."""
    shared = overlap(agent)
    return f"main holds {', '.join(shared)}" if shared else "no overlap"


def subagent_model_value(agent: Any) -> str:
    """delegate.subagent_model: each subagent's model against the main agent's."""
    models = agent_models(agent)
    main = models.pop("main")
    if not models:
        return "no subagents"
    return _per_agent(
        {k: "main's model" if v == main else v for k, v in models.items()}
    )


def delegation_lines(name: str, agent: Any) -> list[str]:
    """One build's delegation facts as printed lines."""
    held = tools_held(agent)
    lines = [f"[{name}] task offers: {', '.join(task_agents(agent)) or 'no task tool'}"]
    for who, names in held.items():
        own = [t for t in names if t not in FILESYSTEM]
        lines.append(
            f"  {who}: {len(names)} tools; beyond the filesystem tools: {', '.join(own)}"
        )
    lines.append(
        f"  main shares with a declared subagent: {', '.join(overlap(agent)) or 'nothing'}"
    )
    return lines


# ---- the delegation drill (scripted model, no live run) ------------------------

DELEGATED = ("search_logs", "list_deploys", "list_changes", "query_metrics")


def hide_tools() -> Any:
    """The control that scopes in the wrong place: a middleware on the subagent
    list that hides the delegated tools from the model. It never reaches the main
    agent, whose tool node still holds them."""
    from langchain.agents.middleware import AgentMiddleware

    class HideTools(AgentMiddleware):
        def wrap_model_call(self, request: Any, handler: Any) -> Any:
            tools = [t for t in request.tools if _name(t) not in DELEGATED]
            return handler(request.override(tools=tools))

    return HideTools()


def _drill_model(*replies: Any) -> Any:
    from langchain_core.messages import AIMessage

    from inquest.drills import Scripted

    report = AIMessage(
        content='{"incident": "INC-001", "root_causes": [], "evidence": [], '
        '"confidence": "low", "actions_requested": []}'
    )
    return Scripted(messages=iter([*replies, report, report]))


def _build(model: Any, **kw: Any) -> Any:
    """Inquest on the workspace-provenance build (the baseline the arms run on)."""
    import tempfile
    from pathlib import Path

    from inquest.agent import build_inquest
    from inquest.diff import ARMS
    from inquest.fixtures import load_bundle
    from inquest.tools import Sink

    context = ARMS["workspace-provenance"].context
    main, sub = context(model, None) if context else ([], [])
    extra_main = list(kw.pop("middleware", []))
    extra_sub = list(kw.pop("subagent_middleware", []))
    return build_inquest(
        model,
        load_bundle("INC-001"),
        Sink(Path(tempfile.mkdtemp())),
        middleware=[*main, *extra_main],
        subagent_middleware=[*sub, *extra_sub],
        **kw,
    )


def _task_answer(build: Callable[[Any], Any]) -> str:
    """What the main agent gets back when it asks the task tool for general-purpose."""
    from langchain_core.messages import AIMessage, ToolMessage

    from inquest.agent import initial_state
    from inquest.fixtures import load_bundle

    call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "id": "gp1",
                "args": {
                    "subagent_type": GENERAL_PURPOSE,
                    "description": "read the logs",
                },
            }
        ],
    )
    agent = build(_drill_model(call, AIMessage(content="done")))
    state = agent.invoke(initial_state("INC-001", load_bundle("INC-001")))
    msg = next(
        m
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "gp1"
    )
    return str(msg.content)


def _declared_general_purpose(model: Any) -> Any:
    """The control that declares a spec named general-purpose: Chapter 1's route,
    which replaces the default subagent."""
    from inquest import agent as inquest_agent

    spec = {
        "name": GENERAL_PURPOSE,
        "description": "A narrow helper.",
        "system_prompt": "You help.",
        "tools": [],
    }
    saved = list(inquest_agent.SUBAGENTS)
    inquest_agent.SUBAGENTS[:] = [*saved, spec]
    try:
        return _build(model)
    finally:
        inquest_agent.SUBAGENTS[:] = saved


def _left_registered(model: Any) -> Any:
    """The control that registers the switch and never removes it."""
    with no_general_purpose(model, remove=False):
        return _build(model)


DRILL_BUILDS: dict[str, Callable[[Any], Any]] = {
    "default (workspace-provenance)": lambda m: _build(m),
    "scoped main": lambda m: _build(m, main_tools="scoped"),
    "no general-purpose": lambda m: _build(m, general_purpose=False),
    "inline": lambda m: _build(m, delegate=False),
}
DRILL_CONTROLS: dict[str, Callable[[Any], Any]] = {
    "control: a spec named general-purpose": _declared_general_purpose,
    "control: the profile left registered": _left_registered,
    "control: scoping on the subagent list": lambda m: _build(
        m, subagent_middleware=[hide_tools()]
    ),
}
SCOPE_CHECKS = ("main holds no subagent tool", "declared subagents keep their tools")
GP_CHECKS = (
    "general-purpose absent from the task list",
    "task refuses general-purpose",
    "the switch does not outlive its build",
)
# The checks each build claims. The default claims both overrides' checks and must
# fail; each override must pass its own; each control must fail the ones it claims.
CLAIMS: dict[str, tuple[str, ...]] = {
    "default (workspace-provenance)": SCOPE_CHECKS + GP_CHECKS,
    "scoped main": SCOPE_CHECKS,
    "no general-purpose": GP_CHECKS,
    "inline": ("the main agent has no task tool", *GP_CHECKS),
    "control: a spec named general-purpose": GP_CHECKS,
    "control: the profile left registered": GP_CHECKS,
    "control: scoping on the subagent list": SCOPE_CHECKS,
}


def drill_checks(build: Callable[[Any], Any]) -> dict[str, bool]:
    """Every check on one build. 'Holds' is read from each agent's tool node; the
    refusal from a scripted run; the switch's reach from a default build made after
    it. The registry entry is restored afterwards, whatever the build did."""
    from deepagents.profiles.harness import harness_profiles as registry

    key = profile_key(_drill_model())
    registry._ensure_harness_profiles_loaded()
    before = registry._HARNESS_PROFILES.get(key)
    try:
        held = tools_held(build(_drill_model()))
        after = tools_held(_build(_drill_model()))
        answer = _task_answer(build)
    finally:
        if before is None:
            registry._HARNESS_PROFILES.pop(key, None)
        else:
            registry._HARNESS_PROFILES[key] = before
    main = set(held.get("main", []))
    declared = {
        k: set(v) for k, v in held.items() if k not in ("main", GENERAL_PURPOSE)
    }
    return {
        "main holds no subagent tool": not main & set(DELEGATED),
        "declared subagents keep their tools": bool(declared)
        and all(v & set(DELEGATED) for v in declared.values()),
        "general-purpose absent from the task list": GENERAL_PURPOSE not in held,
        "task refuses general-purpose": "cannot invoke subagent general-purpose"
        in answer
        or "is not a valid tool" in answer,
        "the switch does not outlive its build": GENERAL_PURPOSE in after,
        "the main agent has no task tool": "task" not in main,
    }


def delegate_drill() -> list[tuple[str, dict[str, bool], bool]]:
    """(build, checks, passed) for every build and control."""
    out = []
    for name, build in {**DRILL_BUILDS, **DRILL_CONTROLS}.items():
        checks = drill_checks(build)
        out.append((name, checks, all(checks[c] for c in CLAIMS[name])))
    return out


def model_key_lines() -> list[str]:
    """The per-spec model= key, read and not run: deploy-historian on another model
    is built with that model's harness profile, if one is registered for it."""
    import tempfile
    from pathlib import Path

    from inquest.agent import build_inquest
    from inquest.cli import DEFAULT_MODEL, _offline_client
    from inquest.fixtures import load_bundle
    from inquest.tools import Sink

    main = _offline_client(DEFAULT_MODEL)
    other = _offline_client(OTHER_MODEL)
    agent = build_inquest(
        main,
        load_bundle("INC-001"),
        Sink(Path(tempfile.mkdtemp())),
        subagent_overrides={"deploy-historian": {"model": other}},
    )
    models, profiles = agent_models(agent), agent_profiles(agent)
    lines = ["model= on deploy-historian (offline clients; no call is made):"]
    for name in models:
        lines.append(f"  {name}: {models[name]}; {profiles[name]}")
    lines.append(f"  delegate.subagent_model reads: {subagent_model_value(agent)}")
    return lines


def task_lines() -> list[str]:
    """What the task tool's description costs on every main-agent call, as built:
    the template, and the whole description with and without general-purpose."""
    from deepagents.middleware.subagents import TASK_TOOL_DESCRIPTION

    from inquest.ledger import _task_description

    with_gp = _task_description(_build(_drill_model()))
    without = _task_description(_build(_drill_model(), general_purpose=False))
    line = (
        f"task tool description: template {len(TASK_TOOL_DESCRIPTION):,} characters; "
        f"as built {len(with_gp):,} with general-purpose, {len(without):,} without"
    )
    return [line]


def drill_lines() -> list[str]:
    """The delegation drill as printed text: each build's tools, every check on
    every build and control, then the model= key."""
    lines = []
    for name, build in DRILL_BUILDS.items():
        lines += delegation_lines(name, build(_drill_model()))
    for name, checks, passed in delegate_drill():
        lines.append(f"{name}: {'PASS' if passed else 'FAIL'}")
        for check in CLAIMS[name]:
            lines.append(f"  {'ok  ' if checks[check] else 'MISS'} {check}")
    lines += task_lines()
    lines += model_key_lines()
    return lines
