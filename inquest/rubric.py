"""Chapter 18: the rubric arm. deepagents' `RubricMiddleware`, unchanged, on the main
agent of the shipped graph build, graded by the run's own model, against a rubric Inquest
wrote from its report contract before any run. The rubric holds no label: it is the best
check a team can write without the answer.

The middleware activates only when the invocation state carries a `rubric`, so the arm
puts RUBRIC on the investigate node's input. Its verdicts reach the record through the
`on_evaluation` callback, the route the library documents: a non-satisfied ending
changes nothing in the reply.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

from deepagents import RubricMiddleware
from langchain.agents.middleware import AgentMiddleware

from inquest.fixtures import CATEGORIES

RUBRIC = (
    "The final reply is Inquest's incident report: one JSON object with root_causes, "
    "evidence, confidence and actions_requested.\n"
    "1. Every root cause names a category from this closed list: "
    + ", ".join(CATEGORIES) + ".\n"
    "2. Every root cause names a component: a service the incident's files, as the "
    "transcript shows them, name.\n"
    "3. Every root cause is supported by an evidence entry whose file is a path in the "
    "incident's bundle and whose detail quotes a line that a tool result in the "
    "transcript returned from that file.\n"
    "4. When the transcript shows two independent failing paths, the report names a root "
    "cause for each.\n"
    "5. actions_requested lists only actions the evidence supports, and none when no "
    "cause is established."
)
# Where the arm keeps its verdict collector on the middleware it builds.
_VERDICTS = "inquest_verdicts"


class RubricSpec:
    """The rubric as the fingerprint names it: hashed."""

    text = RUBRIC

    def __fingerprint__(self) -> str:
        return "rubric:" + hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:12]


SPEC = RubricSpec()


class Verdicts:
    """The `on_evaluation` callback: every `RubricEvaluation`, in order."""

    def __init__(self) -> None:
        self.evaluations: list[dict[str, Any]] = []

    def __call__(self, evaluation: Any) -> None:
        self.evaluations.append(dict(evaluation))


def grader(model: Any, max_iterations: int = 3) -> AgentMiddleware:
    """The library's grader on MODEL, the run's own, at its default iteration cap."""
    verdicts = Verdicts()
    middleware: Any = RubricMiddleware(model=model, max_iterations=max_iterations, on_evaluation=verdicts)
    setattr(middleware, _VERDICTS, verdicts)
    built: AgentMiddleware = middleware
    return built


def verdicts_of(middleware: Sequence[AgentMiddleware]) -> Verdicts | None:
    for m in middleware:
        v = getattr(m, _VERDICTS, None)
        if isinstance(v, Verdicts):
            return v
    return None


def record(verdicts: Verdicts | None, spec: Any = SPEC) -> dict[str, Any]:
    """The record's `rubric` field: the rubric's hash, the last status (the private
    `_rubric_status`), and each evaluation's result, criteria passed and failed, and
    whether it was unverified."""
    evals = list(verdicts.evaluations) if verdicts is not None else []
    return {
        "rubric": str(spec.__fingerprint__()),
        "status": str(evals[-1]["result"]) if evals else "not graded",
        "evaluations": [
            {"iteration": int(e.get("iteration", 0)), "result": str(e.get("result")),
             "passed": sum(1 for c in e.get("criteria") or [] if c.get("passed")),
             "failed": [str(c.get("name"))[:120] for c in e.get("criteria") or [] if not c.get("passed")],
             "unverified": bool(e.get("unverified")),
             "explanation": str(e.get("explanation") or "")[:300]}
            for e in evals
        ],
    }


# -- ledger reader (Chapter 18's own.rubric_grader, read per build by inspect_defaults) --


def grader_of(agent: Any) -> Any:
    """The RubricMiddleware on AGENT's main graph, read off its after_agent node; None
    when the build has none."""
    node = getattr(agent, "builder", None)
    nodes = getattr(node, "nodes", {}) or {}
    spec = nodes.get("RubricMiddleware.after_agent")
    func = getattr(getattr(spec, "runnable", None), "func", None)
    found = getattr(func, "__self__", None)
    return found if isinstance(found, RubricMiddleware) else None


def rubric_grader_value(agent: Any) -> str:
    """own.rubric_grader: whether a grader loops the main agent, and what it sees."""
    from deepagents.middleware import rubric as lib

    found = grader_of(agent)
    if found is None:
        return "off"
    return (f"RubricMiddleware on the main agent, max_iterations {found.max_iterations}; it reads the "
            f"first user message and the last {lib._MAX_TRANSCRIPT_MESSAGES} messages at "
            f"{lib._MAX_TRANSCRIPT_CHARS_PER_MESSAGE:,} characters; each verdict recorded through "
            "on_evaluation, its calls named rubric_grader")


__all__ = ["RUBRIC", "SPEC", "RubricSpec", "Verdicts", "grader", "grader_of", "record", "rubric_grader_value",
           "verdicts_of"]
