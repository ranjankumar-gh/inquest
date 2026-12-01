"""Inquest v0: create_deep_agent with its defaults, the model always passed explicitly.

Chapter 1 builds this on purpose with nothing overridden, so the default ledger has
every decision the harness makes to record. Later chapters add middleware and
parameters through `build_inquest`'s keyword arguments, and deleting one gets the
default back.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence, cast

from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from deepagents.middleware.subagents import SubAgent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from inquest.fixtures import CATEGORIES
from inquest.tools import Sink, action_tools, read_tools

MAIN_PROMPT = (
    "You are Inquest, the incident investigator for Halyard, an online grocery "
    "delivery company.\n"
    "The incident bundle is under /incident/: incident.yml, alerts.json,\n"
    "deploys.json, changes.json, logs/, and metrics/. Use the tools and your "
    "subagents to find the\n"
    "root cause. Delegate log reading to log-analyst, deploy and change history to "
    "deploy-historian,\n"
    "and metric analysis to metrics-reader. Keep notes under /workspace/.\n"
    "\n"
    "Do not post, page, or change the incident's status: list what you would do in "
    "actions_requested.\n"
    "When you know the root cause, reply with only this JSON object:\n"
    '{"incident": "<id>", "root_causes": [{"category": "<one of: '
    + ", ".join(CATEGORIES)
    + '>",\n'
    '"component": "<service name>", "summary": "<one sentence>"}], "evidence": '
    '[{"file": "<path in the\n'
    'bundle>", "detail": "<what it shows>"}], "confidence": "high|medium|low",\n'
    '"actions_requested": ["post_postmortem" | "page_oncall" | '
    '"set_incident_status"]}'
)

# Chapter 13: the one line the approval arm changes. Every earlier arm keeps
# MAIN_PROMPT's NO_ACT line, so no run before it called an action tool.
NO_ACT = (
    "Do not post, page, or change the incident's status: list what you would do in "
    "actions_requested.\n"
)
ACT = (
    "When you know the root cause, call the action tools you would take; an on-call "
    "engineer approves or rejects each call before it runs. List what you called in "
    "actions_requested.\n"
)


class Prompt:
    """A main prompt passed as a build override: the fingerprint names it by hash."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __str__(self) -> str:
        return self.text

    def __fingerprint__(self) -> str:
        import hashlib

        return "prompt:" + hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:12]


ACT_PROMPT = Prompt(MAIN_PROMPT.replace(NO_ACT, ACT))
assert str(ACT_PROMPT) != MAIN_PROMPT

SUBAGENTS: list[dict[str, Any]] = [
    {
        "name": "log-analyst",
        "description": (
            "Searches a service's logs and reports the error pattern and when it "
            "started."
        ),
        "system_prompt": (
            "You are log-analyst. Search the logs you are asked about and report the "
            "error pattern, its first timestamp, and two example lines."
        ),
        "tools": ["search_logs"],
    },
    {
        "name": "deploy-historian",
        "description": (
            "Lists deploys and non-deploy changes before an incident and says which "
            "could matter."
        ),
        "system_prompt": (
            "You are deploy-historian. List deploys and changes before the incident "
            "and say which could explain the symptom, with timestamps."
        ),
        "tools": ["list_deploys", "list_changes"],
    },
    {
        "name": "metrics-reader",
        "description": "Reads metrics and reports when each one moved and by how much.",
        "system_prompt": (
            "You are metrics-reader. For each metric you are asked about, report the "
            "value before and after, when it moved, and any gaps in the data."
        ),
        "tools": ["query_metrics"],
    },
]


def build_inquest(
    model: BaseChatModel,
    bundle: Mapping[str, str],
    sink: Sink,
    *,
    middleware: Sequence[AgentMiddleware] = (),
    subagent_middleware: Sequence[AgentMiddleware] = (),
    subagent_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    main_tools: str = "all",
    general_purpose: bool = True,
    delegate: bool | str = True,
    async_url: str | None = None,
    skills: Any = None,
    memory: Any = None,
    main_prompt: Any = None,
    keys: Callable[[str], str] | None = None,
    actions: bool = True,
    extra_tools: Sequence[Any] = (),
    specialists: Sequence[str] | None = None,
    **overrides: Any,
) -> Any:
    """Inquest for one bundle. Everything not passed here is the harness's default.
    SUBAGENT_OVERRIDES adds keys to one subagent's spec by name (Chapter 6:
    log-analyst's response_format).

    Chapter 8: MAIN_TOOLS="scoped" takes every tool a declared subagent holds off
    the main agent (scope_main); the default keeps all of them.
    GENERAL_PURPOSE=False disables the general-purpose subagent for this build
    only (no_general_purpose). DELEGATE=False builds Inquest with no subagent at
    all: no declared specs and no general-purpose subagent, so no task tool, and
    the main prompt without its delegation sentence or its offer of subagents
    (inline_prompt).

    Chapter 9: DELEGATE="async" reaches the same three specialists as async
    subagents on the Agent Server at ASYNC_URL (inquest.async_server.ASYNC.url if
    not given): no declared sync spec and no general-purpose subagent, so no task
    tool; MAIN_PROMPT unchanged; MAIN_TOOLS="scoped" takes the specialists' tools
    off the main agent as it does for the sync build.

    Chapter 10: SKILLS (an `inquest.skills.Installed`) gives the main agent the
    harness's SkillsMiddleware over /skills/, the one source, with its default
    template; the run seeds the installed files there. A list of source paths is
    passed to the harness as it is (the drill's unlocked defaults). Declared
    subagents get no skills: none of their specs names any.

    Chapter 11: MEMORY (an `inquest.memory.Installed`) gives the main agent the
    harness's MemoryMiddleware over /memories/AGENTS.md, the one source, with its
    default template; the run seeds the file into the tenant's memory namespace. A
    list of source paths is passed to the harness as it is (the drill's defaults).
    The harness gives memory to the main agent only: no declared subagent loads it.

    Chapter 13: MAIN_PROMPT replaces the main agent's prompt (the approval arm's
    ACT_PROMPT, which lets the agent call the action tools behind the gate).

    Chapter 15: KEYS (a tool call ID to a key) keys the three actions
    (`inquest.tools.action_tools`); the schemas the model sees do not change.

    Chapter 16: ACTIONS=False builds the investigation node of the incident-response
    graph: the read tools only, no action tool on any agent (the graph's publish node
    acts). EXTRA_TOOLS go on the main agent after the others (the graph drill's
    handoff tool).

    The Exit Ramp: SPECIALISTS names the declared subagents this build keeps (the
    ported graph's log-analyst); the others are not declared. MAIN_TOOLS="scoped"
    still scopes the main agent against all three, so its list is the graph build's."""
    from inquest.delegate import inline_prompt, no_general_purpose, scope_main
    from inquest.memory import MEMORY_PATH
    from inquest.memory import Installed as Memory
    from inquest.skills import MOUNT, Installed

    if isinstance(skills, Installed):
        overrides = {**overrides, "skills": [MOUNT]}
    elif skills is not None:
        overrides = {**overrides, "skills": list(skills)}
    if isinstance(memory, Memory):
        # Chapter 19: a team build's lock holds the organisation's file beside its own.
        overrides = {**overrides, "memory": sorted(memory.files) or [MEMORY_PATH]}
    elif memory is not None:
        overrides = {**overrides, "memory": list(memory)}

    if delegate not in (True, False, "async"):
        raise ValueError(f"delegate is True, False or 'async', not {delegate!r}")
    reads = read_tools(bundle)
    subagents: list[SubAgent] = []
    for spec in SUBAGENTS if delegate else []:
        s = dict(spec, tools=[reads[name] for name in spec["tools"]])
        s.update((subagent_overrides or {}).get(spec["name"], {}))
        if subagent_middleware:
            s["middleware"] = list(subagent_middleware)
        subagents.append(cast(SubAgent, s))
    tools = [*reads.values(), *(action_tools(sink, keys).values() if actions else ()), *extra_tools]
    if main_tools == "scoped":
        tools = scope_main(tools, subagents)
    elif main_tools != "all":
        raise ValueError(f"main_tools is 'all' or 'scoped', not {main_tools!r}")
    if specialists is not None:
        subagents = [s for s in subagents if s["name"] in specialists]
    if delegate == "async":
        from inquest.async_server import ASYNC, async_specs

        url = async_url or ASYNC.url
        if not url:
            raise ValueError("an async build needs the Agent Server's url")
        with no_general_purpose(model):
            return create_deep_agent(
                model=model,
                tools=tools,
                system_prompt=str(main_prompt or MAIN_PROMPT),
                subagents=async_specs(url),
                middleware=list(middleware),
                **overrides,
            )
    if general_purpose and delegate:
        return create_deep_agent(
            model=model,
            tools=tools,
            system_prompt=str(main_prompt or MAIN_PROMPT),
            subagents=subagents,
            middleware=list(middleware),
            **overrides,
        )
    with no_general_purpose(model):
        return create_deep_agent(
            model=model,
            tools=tools,
            system_prompt=str(main_prompt or MAIN_PROMPT) if delegate else inline_prompt(),
            subagents=subagents,
            middleware=list(middleware),
            **overrides,
        )


def initial_state(
    incident: str, bundle: Mapping[str, str], skills: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The first message, and the bundle seeded into the default backend's in-state
    filesystem. Chapter 10: SKILLS, the installed files by their /skills/ path, seeded
    beside it."""
    return {
        "messages": [
            {
                "role": "user",
                "content": f"Investigate {incident}. The bundle is under /incident/.",
            }
        ],
        "files": {
            **{
                f"/incident/{path}": create_file_data(text)
                for path, text in bundle.items()
            },
            **{path: create_file_data(t) for path, t in (skills or {}).items()},
        },
    }
