"""The completion check: Chapter 3's harness arm, the small-scale analogue of a
self-verification loop.

The harness's default stop condition (ledger row `own.stop_condition`) ends a run
when the model returns no tool call, whatever the reply holds. The completion check
looks at that last reply: if it holds no report the oracle can parse, it sends the
model back once, asking for the report. It is middleware on the main agent only;
deleting it gets the default back.
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from inquest.oracle import parse_report

ASK = (
    "Your last reply holds no report. Reply with only the JSON report the system "
    "prompt describes: incident, root_causes, evidence, confidence, "
    "actions_requested."
)


class CompletionCheck(AgentMiddleware):
    """Send a final reply with no parseable report back to the model, once."""

    @hook_config(can_jump_to=["model"])
    def after_model(
        self, state: AgentState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        messages = state["messages"]
        last = messages[-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        if parse_report(last.text) is not None:
            return None
        # Once per run: a second empty reply ends the run as the default would.
        if any(isinstance(m, HumanMessage) and m.content == ASK for m in messages):
            return None
        return {"messages": [HumanMessage(ASK)], "jump_to": "model"}
