"""Chapter 19: the tools each agent is offered, as the model receives them.

The scripted model every drill runs on returns itself from `bind_tools` and drops what
it was given, so no fingerprint and no request hash has ever covered a tool's schema:
the request hash is of the messages a call sends, and the tools travel beside them.
`Offered` keeps them. On each model call it files the schemas bound just before the
call under the agent whose system prompt it was sent, and the tool prints are one
block per arm: each agent's tool list, by name and hash, with the schemas themselves
kept apart (`--texts`) so a moved description can be shown as a diff.

The script dispatches each specialist once, so every agent of the build binds its
tools. `python -m inquest.surface OUT --texts TEXTS` writes the prints; the upgrade
gate's `tools` item compares two of them (`inquest.upgrade`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from inquest.skills_drill import Recording, _report

SPECIALISTS = ("log-analyst", "deploy-historian", "metrics-reader")
# The rubric arm is the graph arm's build plus a grader whose calls would take the
# script's replies; the two Agent Server arms need the server.
SET_ASIDE = ("async", "async-supervised", "rubric")


def schema(tool: Any) -> dict[str, Any]:
    """A bound tool as the provider receives it (the OpenAI tool shape LangChain
    converts every tool to before a chat client sends it)."""
    if isinstance(tool, dict):
        return dict(tool)
    return dict(convert_to_openai_tool(tool))


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()[:12]


class Offered(Recording):
    """Recording, and keeps what each agent was offered: the schemas bound before
    each call, under the agent the call's system prompt names."""

    offered: dict[str, list[list[dict[str, Any]]]] = Field(default_factory=dict)
    pending: list[dict[str, Any]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "Offered":
        self.pending = [schema(t) for t in tools]
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        system = next((str(m.content) for m in messages if m.type == "system"), "")
        who = next((n for n in SPECIALISTS if f"You are {n}" in system), "main")
        lists = self.offered.setdefault(who, [])
        if self.pending not in lists:
            lists.append(self.pending)
        return super()._generate(messages, *args, **kwargs)


def _task(name: str, i: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "task", "id": f"t{i}",
        "args": {"description": "Check INC-001", "subagent_type": name}}])


def script() -> Offered:
    """main dispatches each specialist in turn; each answers in text; main reports."""
    replies: list[Any] = []
    for i, name in enumerate(SPECIALISTS):
        replies += [_task(name, i), AIMessage(content=f"{name}: nothing unusual")]
    return Offered(messages=iter([*replies, _report(), _report(), _report()]))


def tool_arms() -> list[str]:
    from inquest.diff import ARMS

    return [name for name in ARMS if name not in SET_ASIDE]


def offered(name: str) -> dict[str, list[list[dict[str, Any]]]]:
    """One scripted run of arm NAME; what each of its agents was offered."""
    from inquest.arm_prints import _durable
    from inquest.bounds_drill import _scripted
    from inquest.diff import ARMS

    model = script()
    if ARMS[name].durable is not None:
        _durable(name, model=model)
    else:
        _scripted(name, model=model)
    return dict(model.offered)


def tool_lines(names: list[str]) -> tuple[list[str], dict[str, Any]]:
    """The prints, and every schema they name by its hash."""
    lines: list[str] = []
    texts: dict[str, Any] = {}
    for name in names:
        lines.append(f"arm {name}")
        for agent, lists in sorted(offered(name).items()):
            for n, tools in enumerate(lists, 1):
                head = agent if len(lists) == 1 else f"{agent} #{n}"
                lines.append(f"  {head}: {len(tools)} tools sha256:{digest(tools)}")
                for t in tools:
                    h = digest(t)
                    texts[h] = t
                    lines.append(f"    {t.get('function', t).get('name', '?')} sha256:{h}")
    return lines, texts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m inquest.surface")
    p.add_argument("out", help="write the tool prints here")
    p.add_argument("--texts", required=True, help="write every schema, by hash, here (JSON)")
    p.add_argument("--arms", nargs="*", default=None, help="these arms only (default: every arm but "
                   + ", ".join(SET_ASIDE) + ")")
    args = p.parse_args(argv)
    lines, texts = tool_lines(args.arms or tool_arms())
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    Path(args.texts).write_text(json.dumps(texts, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                newline="\n")
    sys.stdout.write(f"{len(lines)} lines, {len(texts)} schemas\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
