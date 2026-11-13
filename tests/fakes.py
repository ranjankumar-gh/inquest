"""A scripted chat model for offline tests: it replies with the messages it is given, in order."""

from __future__ import annotations

from typing import Any, Iterator, Sequence

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedModel(GenericFakeChatModel):
    """GenericFakeChatModel that accepts bind_tools, so create_deep_agent can use it."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        return self


def scripted(*replies: AIMessage) -> ScriptedModel:
    it: Iterator[AIMessage] = iter(replies)
    return ScriptedModel(messages=it)


def final_report(incident: str, category: str, component: str, evidence_file: str) -> AIMessage:
    return AIMessage(content=(
        '{"incident": "%s", "root_causes": [{"category": "%s", "component": "%s", "summary": "s"}], '
        '"evidence": [{"file": "%s", "detail": "d"}], "confidence": "high", "actions_requested": []}'
        % (incident, category, component, evidence_file)))
