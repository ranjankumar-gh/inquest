"""Halyard support tickets, routed two ways: a two-node graph and a deep agent.

Chapter 2 uses this task as the contrast to Inquest: its shape can be written down
before the run (read the ticket, pick a queue), so a fixed graph does the whole job.
The deep agent version gets the same instructions and the same one tool. The tickets
are fictional, like everything in `fixtures/`, and their labels live apart from them,
as the incidents' do.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, TypedDict

from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph

from inquest.fixtures import FIXTURES, LABELS
from inquest.tools import Sink

QUEUES = ("refund", "delivery", "account", "billing")
FALLBACK = "human-triage"  # where the graph sends a reply it cannot validate

TICKETS: list[dict[str, Any]] = [
    {
        "id": "T-01",
        "queue": "refund",
        "text": "Order #4471 arrived with crushed eggs and no "
        "rice. I want my money back for those two items.",
    },
    {
        "id": "T-02",
        "queue": "delivery",
        "text": "The driver marked my order delivered at 7pm "
        "but nothing came. Where is it?",
    },
    {
        "id": "T-03",
        "queue": "account",
        "text": "I can't log in. The reset link says it has "
        "expired every time I click it.",
    },
    {
        "id": "T-04",
        "queue": "billing",
        "text": "Why was I charged the Halyard Plus fee again? "
        "I cancelled the membership in January.",
    },
    {
        "id": "T-05",
        "queue": "delivery",
        "text": "Can I move tomorrow's delivery slot from 6pm to 8pm?",
    },
    {
        "id": "T-06",
        "queue": "account",
        "text": "Please close my account and delete my data.",
    },
    {
        "id": "T-07",
        "queue": "billing",
        "text": "My card was charged twice for order #5120.",
    },
    {
        "id": "T-08",
        "queue": "refund",
        "text": "Half my items were substituted with things I "
        "did not ask for. Refund the substitutions, please.",
    },
    {
        "id": "T-09",
        "queue": "delivery",
        "accepted": ["delivery", "refund"],
        "text": "I paid for order #6031 on Monday and it never arrived.",
    },
    {
        "id": "T-10",
        "queue": "billing",
        "accepted": ["billing", "refund"],
        "text": (
            "My promo code did not apply, so I paid full price. "
            "I want the difference back."
        ),
    },
]

INSTRUCTIONS = (
    "You route Halyard support tickets. Halyard is an online grocery delivery company. "
    "Pick "
    "exactly one queue for the ticket: refund, delivery, account, or billing."
)


def generate(fixtures: Path = FIXTURES, labels: Path = LABELS) -> int:
    """Write the tickets (no labels) and their labels to separate files."""
    t = fixtures / "tickets" / "halyard.jsonl"
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text(
        "".join(json.dumps({"id": x["id"], "text": x["text"]}) + "\n" for x in TICKETS),
        encoding="utf-8",
        newline="\n",
    )
    lab = labels / "tickets" / "halyard.jsonl"
    lab.parent.mkdir(parents=True, exist_ok=True)
    lab.write_text(
        "".join(
            json.dumps(
                {
                    "id": x["id"],
                    "queue": x["queue"],
                    "accepted": x.get("accepted", [x["queue"]]),
                }
            )
            + "\n"
            for x in TICKETS
        ),
        encoding="utf-8",
        newline="\n",
    )
    return len(TICKETS)


def load_tickets(fixtures: Path = FIXTURES) -> list[dict[str, str]]:
    path = fixtures / "tickets" / "halyard.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_labels(labels: Path = LABELS) -> dict[str, list[str]]:
    path = labels / "tickets" / "halyard.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {r["id"]: r["accepted"] for r in rows}


def route_tool(sink: Sink) -> BaseTool:
    """The one action the router has: put the ticket in a queue."""

    @tool
    def route_ticket(queue: str) -> str:
        """Put the current ticket in a queue: refund, delivery, account, or billing."""
        sink.append("route_ticket", {"queue": queue.strip().lower()})
        return f"routed to {queue}"

    return route_ticket


class RouterState(TypedDict, total=False):
    ticket: str
    reply: str
    queue: str


def build_graph_router(model: BaseChatModel, sink: Sink) -> Any:
    """Classify, then route. The route node validates the reply before acting on it."""

    def classify(state: RouterState) -> RouterState:
        answer = model.invoke(
            [
                SystemMessage(INSTRUCTIONS + " Reply with the queue name only."),
                HumanMessage(state["ticket"]),
            ]
        )
        return {"reply": str(answer.content)}

    def route(state: RouterState) -> RouterState:
        # The validation half of the routing boundary: a reply that names no queue
        # goes to a person, not to a guess.
        words = state["reply"].strip().lower().replace(".", " ").split()
        queue = next((w for w in words if w in QUEUES), FALLBACK)
        sink.append("route_ticket", {"queue": queue})
        return {"queue": queue}

    g = StateGraph(RouterState)
    g.add_node("classify", classify)
    g.add_node("route", route)
    g.add_edge(START, "classify")
    g.add_edge("classify", "route")
    g.add_edge("route", END)
    return g.compile()


def build_agent_router(
    model: BaseChatModel, sink: Sink, *, middleware: list[AgentMiddleware] | None = None
) -> Any:
    """The same task through create_deep_agent: same instructions, same one tool."""
    return create_deep_agent(
        model=model,
        tools=[route_tool(sink)],
        system_prompt=INSTRUCTIONS
        + " Call route_ticket once with that queue, then stop.",
        middleware=middleware or [],
    )


def routed_queue(sink: Sink) -> str | None:
    """The last queue the run routed the ticket to, read from the sink."""
    path = sink.root / "route_ticket.jsonl"
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return str(json.loads(lines[-1])["queue"]) if lines else None


Builder = Callable[[BaseChatModel, Sink], Any]
