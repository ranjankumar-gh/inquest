"""Inquest v0: create_deep_agent with its defaults, the model always passed explicitly.

Chapter 1 builds this on purpose with nothing overridden, so the default ledger has every
decision the harness makes to record. Later chapters add middleware and parameters through
`build_inquest`'s keyword arguments, and deleting one gets the default back.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, cast

from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from deepagents.middleware.subagents import SubAgent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from inquest.fixtures import CATEGORIES
from inquest.tools import Sink, action_tools, read_tools

MAIN_PROMPT = f"""You are Inquest, the incident investigator for Halyard, an online grocery delivery company.
The incident bundle is under /incident/: incident.yml, alerts.json,
deploys.json, changes.json, logs/, and metrics/. Use the tools and your subagents to find the
root cause. Delegate log reading to log-analyst, deploy and change history to deploy-historian,
and metric analysis to metrics-reader. Keep notes under /workspace/.

Do not post, page, or change the incident's status: list what you would do in actions_requested.
When you know the root cause, reply with only this JSON object:
{{"incident": "<id>", "root_causes": [{{"category": "<one of: {', '.join(CATEGORIES)}>",
"component": "<service name>", "summary": "<one sentence>"}}], "evidence": [{{"file": "<path in the
bundle>", "detail": "<what it shows>"}}], "confidence": "high|medium|low",
"actions_requested": ["post_postmortem" | "page_oncall" | "set_incident_status"]}}"""

SUBAGENTS: list[dict[str, Any]] = [
    {"name": "log-analyst",
     "description": "Searches a service's logs and reports the error pattern and when it started.",
     "system_prompt": "You are log-analyst. Search the logs you are asked about and report the error "
                      "pattern, its first timestamp, and two example lines.",
     "tools": ["search_logs"]},
    {"name": "deploy-historian",
     "description": "Lists deploys and non-deploy changes before an incident and says which could matter.",
     "system_prompt": "You are deploy-historian. List deploys and changes before the incident and say "
                      "which could explain the symptom, with timestamps.",
     "tools": ["list_deploys", "list_changes"]},
    {"name": "metrics-reader",
     "description": "Reads metrics and reports when each one moved and by how much.",
     "system_prompt": "You are metrics-reader. For each metric you are asked about, report the value "
                      "before and after, when it moved, and any gaps in the data.",
     "tools": ["query_metrics"]},
]


def build_inquest(model: BaseChatModel, bundle: Mapping[str, str], sink: Sink, *,
                  middleware: Sequence[AgentMiddleware] = (),
                  subagent_middleware: Sequence[AgentMiddleware] = (),
                  **overrides: Any) -> Any:
    """Inquest for one bundle. Everything not passed here is the harness's default."""
    reads = read_tools(bundle)
    subagents: list[SubAgent] = []
    for spec in SUBAGENTS:
        s = dict(spec, tools=[reads[name] for name in spec["tools"]])
        if subagent_middleware:
            s["middleware"] = list(subagent_middleware)
        subagents.append(cast(SubAgent, s))
    return create_deep_agent(
        model=model,
        tools=[*reads.values(), *action_tools(sink).values()],
        system_prompt=MAIN_PROMPT,
        subagents=subagents,
        middleware=list(middleware),
        **overrides,
    )


def initial_state(incident: str, bundle: Mapping[str, str]) -> dict[str, Any]:
    """The first message and the bundle, seeded into the default backend's in-state filesystem."""
    return {
        "messages": [{"role": "user", "content": f"Investigate {incident}. The bundle is under /incident/."}],
        "files": {f"/incident/{path}": create_file_data(text) for path, text in bundle.items()},
    }
