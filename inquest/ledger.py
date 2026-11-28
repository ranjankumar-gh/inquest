"""The default ledger: every harness default a run depends on.

Two halves. `inspect_defaults` reads what is fixed before a run: the model's profile,
the compiled agent's config and registered tools, and deepagents' own default
settings, plus the chat client's own retries and whether the graph has a completion
check. Chapter 5 reads
the backend from the built graph, per agent, with the artifacts route and the
checkpointer beside it. Chapter 6 reads each agent's tool-call wrappers for read
framing and write provenance, Chapter 7 what checks a todo list on each agent,
Chapter 8 each agent's tools and model (inquest.delegate), Chapter 9 the async
supervision and where task status reaches the model, on the run's entrypoint
(inquest.supervise), Chapter 10 where skills are listed and what fixes their
bytes (inquest.skills), Chapter 11 which agents load memory and what stands
between a write tool and a memory source (inquest.memory), Chapter 12 which
agents may write the bundle, call each tool and run a command, and whether the
policy reached every agent (inquest.authority), Chapter 13 which calls wait for
a person, whether the gates reached every agent, what the person is shown, and what
happens to a request nobody answers (inquest.approvals), Chapter 14 each graph's
step limit, what one run and one task call may spend, the run's clock and the
request timeout, and what one stop reaches (inquest.bounds), and Chapter 15 the
saver and the store and the files they hold, the durability mode each invoke
passes, what keys an action, and what a resume checks (inquest.resume), and Chapter 16
what a deep agent run as a node runs on, what crosses its boundary, where an action is
asked about and run, and where the run's meter sits (inquest.graph), Chapter 17
what watches a run in flight and what leaves it as a trace (inquest.timeline), and
Chapter 18 whether a grader loops the main agent (inquest.rubric) and what scores a
run against its label (inquest.trajectory), and Chapter 19 what the installed package
requires and what its harness-profile registry holds (inquest.profile). `VisibleTools` is a middleware that records, on every model call, the tools and system prompt the model actually
receives, which is not the same list the graph registers. `merge` writes the values
into ledger.yml and keeps each row's verdict, so an upgrade that changes a default
shows up as a diff of the value column.
"""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import yaml
from deepagents.middleware.filesystem import (
    DEFAULT_READ_LIMIT,
    NUM_CHARS_PER_TOKEN,
    FilesystemMiddleware,
)
from deepagents.middleware.summarization import compute_summarization_defaults
from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.language_models import BaseChatModel


@dataclass
class Row:
    id: str
    decision: str  # context | plan | delegate | remember | act | own
    default: str  # what the harness does when nobody chooses
    value: str  # what it is for this model and this build
    where: str  # where the default is set
    # keep | tune | override, filled by the chapter that measures it
    verdict: str | None = None
    evidence: str | None = None  # the run record that justified the verdict


class VisibleTools(AgentMiddleware):
    """Records what the model receives on each call: which agent, its tools, its
    prompt size."""

    def __init__(self, agent: str) -> None:
        super().__init__()
        self.agent = agent
        self.calls: list[dict[str, Any]] = []

    def _record(self, request: ModelRequest) -> None:
        names = sorted(
            t.name if hasattr(t, "name") else str(t.get("name")) for t in request.tools
        )
        self.calls.append(
            {
                "agent": self.agent,
                "tools": names,
                "system_prompt_chars": len(request.system_prompt or ""),
            }
        )

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Any]
    ) -> Any:
        self._record(request)
        return handler(request)

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Any]
    ) -> Any:
        self._record(request)
        return await handler(request)


def _registered_tools(agent: Any) -> list[str]:
    node = agent.builder.nodes["tools"].runnable
    return sorted(getattr(node, "tools_by_name", {}).keys())


def _task_description(agent: Any) -> str:
    node = agent.builder.nodes["tools"].runnable
    task = getattr(node, "tools_by_name", {}).get("task")
    return str(getattr(task, "description", ""))


def client_retries(model: BaseChatModel) -> str:
    """What the chat client itself does when a call fails."""
    n = getattr(model, "max_retries", None)
    name = type(model).__name__
    if not n:
        return f"{name} does not retry"
    return f"{name} retries {'twice' if n == 2 else f'{n} times'} (max_retries={n})"


def inspect_defaults(
    model: BaseChatModel, agent: Any, entrypoint: str = "invoke"
) -> list[Row]:
    """The defaults this build depends on, with their values for this model and this
    build, run on ENTRYPOINT."""
    from inquest.approvals import (
        approval_card_value,
        approval_expiry_value,
        approval_gates_value,
        approval_reach_value,
    )
    from inquest.authority import (
        bundle_writable_value,
        execute_visible_value,
        policy_reach_value,
        registered_tools_value,
    )
    from inquest.bounds import (
        recursion_limit_value,
        run_deadline_value,
        stop_reach_value,
        subagent_budget_value,
    )
    from inquest.resume import (
        checkpointer_value,
        durability_value,
        replay_effects_value,
        resume_reconcile_value,
        store_value,
    )
    from inquest.graph import (
        approval_location_value,
        node_boundary_value,
        node_runtime_value,
        run_bounds_reach_value,
    )
    from inquest.profile import dependency_pin_value, profile_registry_value
    from inquest.rubric import rubric_grader_value
    from inquest.timeline import event_stream_value, trace_export_value
    from inquest.trajectory import run_evaluation_value
    from inquest.delegate import (
        general_purpose_value,
        main_tools_value,
        subagent_model_value,
        subagent_tools_value,
    )
    from inquest.memory import memory_loading_value, memory_writes_value
    from inquest.skills import skills_integrity_value, skills_loading_value
    from inquest.supervise import async_delivery_value, async_supervision_value

    profile = model.profile if isinstance(model.profile, dict) else {}
    window = profile.get("max_input_tokens")
    summ = compute_summarization_defaults(model)
    trigger_kind, trigger_value = summ["trigger"]
    trigger = (
        f"{int(window * trigger_value):,} tokens "
        f"({trigger_value:.0%} of the profile's {window:,})"
        if trigger_kind == "fraction" and window
        else f"{trigger_value:,} {trigger_kind} (no model profile)"
    )
    keep_kind, keep_value = summ["keep"]
    keep = (
        f"{int(window * keep_value):,} tokens "
        f"({keep_value:.0%} of the profile's {window:,})"
        if keep_kind == "fraction" and window
        else f"{keep_value:,} {keep_kind} (no model profile)"
    )
    offload = (
        inspect.signature(FilesystemMiddleware.__init__)
        .parameters["tool_token_limit_before_evict"]
        .default
    )
    registered = _registered_tools(agent)
    provider = type(model).__name__
    return [
        Row(
            "own.model_fallback",
            "own",
            "create_deep_agent(model=None) uses claude-sonnet-4-6 "
            "(deprecated since 0.5.3)",
            f"model passed explicitly: {provider}",
            "deepagents.graph.get_default_model",
        ),
        Row(
            "context.summarization_trigger",
            "context",
            "summarize at 85% of the profile's window, else at 170,000 tokens",
            trigger,
            "deepagents.middleware.summarization.compute_summarization_defaults",
        ),
        Row(
            "context.model_window",
            "context",
            "read from the model's profile",
            f"{window:,} tokens" if window else "unknown (profile is None)",
            "model.profile['max_input_tokens']",
        ),
        Row(
            "context.offload_threshold",
            "context",
            "tool results over the limit are written to a file, with a preview",
            f"{offload:,} tokens",
            "FilesystemMiddleware(tool_token_limit_before_evict=...)",
        ),
        Row(
            "context.read_page",
            "context",
            "read_file returns a page of lines unless the model asks for more, and "
            "clips any read at 4 characters per offload token",
            f"{DEFAULT_READ_LIMIT} lines; clipped at "
            f"{NUM_CHARS_PER_TOKEN * offload:,} characters",
            "deepagents.middleware.filesystem.DEFAULT_READ_LIMIT; "
            "FilesystemMiddleware(tool_token_limit_before_evict=...)",
        ),
        Row(
            "context.summarization_keep",
            "context",
            "keep 10% of the profile's window after a summary, else the last 6 "
            "messages",
            keep,
            "deepagents.middleware.summarization.compute_summarization_defaults",
        ),
        Row(
            "context.overflow_fallback",
            "context",
            "on a provider rejection for size, summarize or cut the trailing tool "
            "results and retry once",
            "on (Deep Agents SummarizationMiddleware)",
            "deepagents.middleware.summarization._is_context_overflow",
        ),
        Row(
            "context.backend",
            "context",
            "files live in the agent's state, per thread (StateBackend)",
            _backend_value(agent),
            "create_deep_agent(backend=...); each agent's FilesystemMiddleware.backend",
        ),
        Row(
            "context.artifacts_route",
            "context",
            "offloads and summarized history go under artifacts_root ('/' unless a "
            "CompositeBackend sets it), on the default backend unless a route covers it",
            _artifacts_value(agent),
            "CompositeBackend(artifacts_root=...); FilesystemMiddleware, "
            "SummarizationMiddleware",
        ),
        Row(
            "context.checkpointer",
            "context",
            "none passed; on the routed build an InMemorySaver per deployment",
            checkpointer_value(agent),
            "create_deep_agent(checkpointer=...); inquest.canary.Stores.durable, "
            "checkpoints.sqlite",
        ),
        # Chapter 15: the store, beside the saver.
        Row(
            "context.store",
            "context",
            "no store; on the routed build an InMemoryStore that dies with the process",
            store_value(agent),
            "create_deep_agent(store=...); inquest.canary.Stores.durable, store.sqlite",
        ),
        Row(
            "context.read_framing",
            "context",
            "read_file and a task result return content with no author and no source",
            _framing_value(agent),
            "each agent's wrap_tool_call chain; inquest.provenance.ProvenanceMiddleware",
        ),
        Row(
            "context.write_provenance",
            "context",
            "nothing records who wrote a file: FileData holds content, encoding, and "
            "two timestamps",
            _write_value(agent),
            "deepagents.backends.protocol.FileData; "
            "inquest.provenance.ProvenanceMiddleware",
        ),
        Row(
            "act.bundle_writable",
            "act",
            "every file in state is writable by the agent",
            bundle_writable_value(agent),
            "create_deep_agent(permissions=None); inquest.authority.compile_policy, "
            "authority.yml",
        ),
        Row(
            "plan.todo_list",
            "plan",
            "no planning tool unless TodoListMiddleware is passed (opt-in at 0.7)",
            "on" if "write_todos" in registered else "off",
            "create_deep_agent(middleware=...)",
        ),
        Row(
            "plan.todo_validation",
            "plan",
            "write_todos accepts any list; the only check is one write per model turn",
            _todo_validation_value(agent),
            "TodoListMiddleware.after_model; inquest.plan.PlanValidatorMiddleware",
        ),
        Row(
            "delegate.general_purpose_subagent",
            "delegate",
            "a general-purpose subagent is added automatically",
            general_purpose_value(agent),
            "SubAgentMiddleware; GeneralPurposeSubagentProfile(enabled=...)",
        ),
        Row(
            "delegate.subagent_tools",
            "delegate",
            "every subagent also receives the filesystem tools",
            subagent_tools_value(agent),
            "create_deep_agent subagent default middleware",
        ),
        # Chapter 8: who holds the delegated tools, and which model each subagent runs.
        Row(
            "delegate.main_tools",
            "delegate",
            "the main agent holds every tool passed in tools=, its subagents' tools "
            "included",
            main_tools_value(agent),
            "create_deep_agent(tools=...); inquest.delegate.scope_main",
        ),
        Row(
            "delegate.subagent_model",
            "delegate",
            "every subagent runs the main agent's model unless its spec names one",
            subagent_model_value(agent),
            "SubAgent spec model=; create_deep_agent(model=...)",
        ),
        # Chapter 9: what supervises async subagents, and how their status reaches
        # the model.
        Row(
            "delegate.async_supervision",
            "delegate",
            "no cap on concurrent or total launches, no task deadline but the "
            "server's run timeout, a final answer that neither waits for nor cancels "
            "running tasks, the task list kept in the parent's state",
            async_supervision_value(agent),
            "AsyncSubAgentMiddleware; inquest.supervise.AsyncSupervisor",
        ),
        Row(
            "delegate.async_delivery",
            "delegate",
            "task status reaches the model only on the async entrypoint, and wakes "
            "the parent only on one deployment; the launch tool says it will "
            "usually be told",
            async_delivery_value(agent, entrypoint),
            "AsyncSubAgentMiddleware (abefore_model); agent.ainvoke",
        ),
        # Chapter 10: where skills are listed, and what fixes their bytes.
        Row(
            "remember.skills_loading",
            "remember",
            "a skills section in the system message of every model call of an agent "
            "with skills (the harness's instructions, 1,851 characters at the pin, "
            "plus one entry per skill); a body enters only when read; the listing "
            "loaded once per thread; on the main agent, the general-purpose "
            "subagent, and a fork, a declared subagent only if its spec names skills",
            skills_loading_value(agent),
            "SkillsMiddleware; create_deep_agent(skills=...)",
        ),
        Row(
            "remember.skills_integrity",
            "remember",
            "no version, hash, source or reviewer recorded or checked; a later "
            "source shadows an earlier skill of the same name in silence; "
            "metadata.version is read by nothing",
            skills_integrity_value(agent),
            "SkillsMiddleware sources; inquest.skills.SkillLock, skills.lock",
        ),
        # Chapter 11: which agents load memory, and what stands between a write
        # tool and a memory source.
        Row(
            "remember.memory_loading",
            "remember",
            "every memory= source read at the thread's first turn and appended, "
            "inside a 5,106-character template that tells the agent to update its "
            "memory with edit_file, to the system message of every main-agent call, "
            "after prompt caching; on the main agent and a fork only; a missing "
            "source skipped in silence; HTML comments stripped",
            memory_loading_value(agent),
            "MemoryMiddleware; create_deep_agent(memory=...)",
        ),
        Row(
            "remember.memory_writes",
            "remember",
            "every agent with write_file or edit_file can write a memory source, the "
            "subagents that never load it included; the write lands at once and "
            "persists as far as its backend route does; whole-file overwrite "
            "allowed; no author, run, source, or review recorded",
            memory_writes_value(agent),
            "FilesystemMiddleware write_file, edit_file; inquest.memory.MemoryGate, "
            "memory.lock",
        ),
        Row(
            "act.registered_tools",
            "act",
            "file tools and execute on every agent; task on the main agent only",
            registered_tools_value(agent),
            "FilesystemMiddleware, SubAgentMiddleware; inquest.authority.ScopeTools",
        ),
        Row(
            "act.execute_visible",
            "act",
            "execute is registered but hidden at call time unless the backend can run "
            "commands",
            execute_visible_value(agent),
            "FilesystemMiddleware.wrap_model_call; inquest.sandbox.StateSandbox, "
            "DockerSandbox",
        ),
        # Chapter 12: whether the compiled policy reached every agent.
        Row(
            "act.policy_reach",
            "act",
            "permissions= reaches every subagent without rules of its own; a "
            "subagent's own rules replace it; user middleware never reaches the "
            "general-purpose subagent; on an executing default, rules may name only "
            "routes and execute is outside them",
            policy_reach_value(agent),
            "create_deep_agent(permissions=...), each spec's permissions and "
            "middleware; inquest.authority.reach, authority.yml",
        ),
        # Chapter 13: which calls wait for a person, and on what terms.
        Row(
            "act.approval_gates",
            "act",
            "no tool is gated; interrupt_on unset",
            approval_gates_value(agent),
            "create_deep_agent(interrupt_on=None), HumanInTheLoopMiddleware; "
            "inquest.approvals.compile_gates, authority.yml",
        ),
        Row(
            "act.approval_reach",
            "act",
            "interrupt_on reaches main, the general-purpose subagent, and every "
            "declared spec without a gate of its own; a spec's own gate replaces it; "
            "compiled and remote subagents are never gated; an edit may switch tools "
            "and runs inside every user middleware",
            approval_reach_value(agent),
            "create_deep_agent(interrupt_on=...), each spec's interrupt_on; "
            "inquest.approvals.gate_reach, authority.yml",
        ),
        Row(
            "act.approval_card",
            "act",
            'tool name, arguments, and "Tool execution requires approval"',
            approval_card_value(agent),
            "HumanInTheLoopMiddleware description; inquest.approvals.Card",
        ),
        Row(
            "act.approval_expiry",
            "act",
            "no deadline; an unanswered request waits, and a new message drops it as "
            "not completed",
            approval_expiry_value(agent),
            "the caller's resume; inquest.approvals.ApprovalLoop, authority.yml",
        ),
        Row(
            "context.prompt_caching",
            "context",
            "Anthropic prompt caching is registered on every agent",
            "acts"
            if provider in ("ChatAnthropic", "ChatAnthropicVertex")
            else f"registered, no effect on {provider}",
            "create_deep_agent default middleware",
        ),
        Row(
            "own.model_retry",
            "own",
            "no retry in the stack; a failed call ends the run unless the chat client "
            "retries (ChatOllama does not; ChatAnthropic retries twice by default)",
            client_retries(model),
            "create_deep_agent default middleware; inquest.measure.retry",
        ),
        Row(
            "own.stop_condition",
            "own",
            "the run ends when the model returns no tool call, whatever the reply "
            "holds",
            _stop_condition(agent),
            "langchain create_agent loop; inquest.completion.CompletionCheck",
        ),
        # Chapter 14: what bounds a run, and what stops one.
        Row(
            "own.recursion_limit",
            "own",
            "per graph: 9,999 on the main agent and on every subagent graph, which the "
            "caller's limit does not reach",
            recursion_limit_value(agent),
            "create_deep_agent(...).with_config(recursion_limit=...), on every graph; "
            "inquest.bounds.Bounds.recursion_limit, bounds.yml",
        ),
        Row(
            "own.run_bounds",
            "own",
            "no budget in model calls, tokens, dollars, or time; the limit middlewares "
            "count one agent per invoke",
            run_bounds_reach_value(agent),
            "ModelCallLimitMiddleware, ToolCallLimitMiddleware; inquest.bounds.RunMeter, "
            "bounds.yml",
        ),
        Row(
            "own.subagent_budget",
            "own",
            "each task call starts a subagent graph with its own 9,999 steps and no count "
            "of the parent's",
            subagent_budget_value(agent),
            "the task tool; inquest.bounds.TaskBudget, bounds.yml",
        ),
        Row(
            "own.run_deadline",
            "own",
            "no run deadline; a sync step_timeout raises after the step; the model client "
            "has no request timeout",
            run_deadline_value(model, agent),
            "Pregel step_timeout, ChatAnthropic default_request_timeout; "
            "inquest.bounds.RunMeter, bounds.yml",
        ),
        Row(
            "own.stop_reach",
            "own",
            "no stop; a raise or a drain skips after_agent, so a server task's run "
            "continues",
            stop_reach_value(agent),
            "langgraph RunControl, after_agent; inquest.bounds.RunStop, "
            "inquest.run.run_incident",
        ),
        # Chapter 15: what survives a kill, and what a resume does again.
        Row(
            "own.durability",
            "own",
            "async: a finished task's write can be lost at a kill; Inquest passes none",
            durability_value(agent),
            "invoke(..., durability=...); inquest.resume.Durable, the durable arm",
        ),
        Row(
            "own.replay_effects",
            "own",
            "a call cut after its effect runs again on resume, an approved one with the "
            "same answer; no key",
            replay_effects_value(agent),
            "the action tools; inquest.tools.Sink.once, inquest.resume.Durable.keys",
        ),
        Row(
            "own.resume_reconcile",
            "own",
            "nothing re-checks the workspace, store, container, server, budget, or stop "
            "at a resume; no lease",
            resume_reconcile_value(agent),
            "inquest.resume.resume_run (inquest resume): Lease, carry, reconcile, "
            "DurableLoop",
        ),
        # Chapter 16: a deep agent as one node of the incident-response graph.
        Row(
            "own.node_runtime",
            "own",
            "a compiled deep agent run as a node runs on the graph's checkpointer, store, "
            "durability, and callbacks; its own saver and store are replaced, by none when "
            "the graph has none; a configurable in the node's call that names a thread or "
            "checkpoint detaches it",
            node_runtime_value(agent),
            "a compiled graph run inside a node (the parent's config); "
            "inquest.graph.investigate_node, LentRuntime",
        ),
        Row(
            "own.node_boundary",
            "own",
            "a direct mount shares every key both schemas declare: the graph's messages in "
            "as the prompt, the agent's transcript out; a reduced key returns twice",
            node_boundary_value(agent),
            "StateGraph.add_node(compiled agent); inquest.graph.IncidentState, validate, "
            "evidence",
        ),
        Row(
            "own.approval_location",
            "own",
            "gates inside the agent; a request surfaces at the graph's invoke with no node "
            "name; a parent Command from inside can schedule a node beside a pending "
            "approval",
            approval_location_value(agent),
            "HumanInTheLoopMiddleware inside the node, Command(graph=Command.PARENT); "
            "inquest.graph.approve_node, publish_node, node_gates",
        ),
        # Chapter 17: seeing a run in flight.
        Row(
            "own.event_stream",
            "own",
            'the library streams the subagent tree through stream_events(version="v3"), '
            "experimental; on a graph it carries no tool events; watching tokens switches "
            "every model call to the streaming API",
            event_stream_value(agent),
            'CompiledStateGraph.stream_events(version="v3"), BaseChatModel._should_stream; '
            "inquest.timeline.Timeline, ROWS, check_rows",
        ),
        Row(
            "own.trace_export",
            "own",
            "LangSmith tracing, off until LANGSMITH_TRACING is set; OpenTelemetry only "
            "through its otel mode and extra; an async subagent with url is a separate root",
            trace_export_value(agent),
            "langsmith tracing_is_enabled, _resolve_tracing_mode; deepagents _trace_headers; "
            "inquest.timeline.spans, export (inquest timeline export)",
        ),
        # Chapter 18: evaluating the plan.
        Row(
            "own.rubric_grader",
            "own",
            "deepagents ships RubricMiddleware, off; with a rubric on the invocation state, a "
            "grader agent reads the main agent's first message and last 30 at 4,000 characters, "
            "loops the agent up to three times, and returns the last report whatever its verdict",
            rubric_grader_value(agent),
            "deepagents.middleware.rubric.RubricMiddleware (max_iterations, "
            "_MAX_TRANSCRIPT_MESSAGES, _MAX_TRANSCRIPT_CHARS_PER_MESSAGE); inquest.rubric.grader, "
            "RUBRIC",
        ),
        Row(
            "own.run_evaluation",
            "own",
            "nothing in the stack scores a run against a label; the run ends on its own stop and "
            "grades itself with confidence",
            run_evaluation_value(agent),
            "inquest.trajectory.chain, card_lines (inquest trajectory); inquest.regression.RULE, "
            "INVARIANTS, check_lines (inquest regression check); regression.yml",
        ),
        # Chapter 19: upgrading and sharing the harness.
        Row(
            "own.dependency_pin",
            "own",
            "deepagents requires its dependencies by minimum version: langchain, langchain-core "
            "and langchain-anthropic below 2.0, langchain-google-genai below 5.0, and langsmith, "
            "packaging and wcmatch uncapped; nothing in the package records or checks the "
            "version a build ran on",
            dependency_pin_value(agent),
            "deepagents' Requires-Dist; pyproject.toml, uv.lock; inquest.upgrade (inquest upgrade "
            "plan|free|decide), .github/workflows/upgrade.yml",
        ),
        Row(
            "own.profile_registry",
            "own",
            "harness profiles are a process-wide registry keyed by provider or provider:model, "
            "merged on re-registration, with every installed package's deepagents.harness_profiles "
            "entry point loaded on the first build",
            profile_registry_value(agent),
            "deepagents.profiles register_harness_profile, _builtin_profiles; inquest.profile "
            "(profile.yml, teams/*.yml, inquest profile check)",
        ),
    ]


def _backend_value(agent: Any) -> str:
    """The backend each agent's file tools hold, read from the graph (Chapter 5):
    one value when every agent holds the same kind, else one per agent."""
    from inquest.backends import describe, file_tool_backends

    return _per_agent(
        {name: describe(b) for name, b in file_tool_backends(agent).items()}
    )


def _artifacts_value(agent: Any) -> str:
    """Where the main agent's offloads and history land: the artifacts root and the
    backend that serves it."""
    from deepagents.backends import CompositeBackend

    from inquest.backends import file_tool_backends

    backend = file_tool_backends(agent)["main"]
    if not isinstance(backend, CompositeBackend):
        return f"/large_tool_results/, /conversation_history/ on {type(backend).__name__}"
    root = backend.artifacts_root.rstrip("/")
    probe = f"{root}/large_tool_results/x"
    served = next(
        (b for prefix, b in backend.sorted_routes if probe.startswith(prefix)),
        backend.default,
    )
    return (
        f"{root}/large_tool_results/, {root}/conversation_history/ on "
        f"{type(served).__name__}"
    )


def tool_wrappers(agent: Any) -> dict[str, list[AgentMiddleware]]:
    """The middleware in each agent's wrap_tool_call chain, read from the built
    graph (Chapter 6): the main agent's tool node, and each subagent's, reached
    through the task tool."""
    from inquest.backends import _tools

    out = {"main": _wrappers(agent)}
    task = _tools(agent).get("task")
    for cell in getattr(getattr(task, "func", None), "__closure__", None) or ():
        graphs = cell.cell_contents
        if isinstance(graphs, dict):
            for name, graph in graphs.items():
                if hasattr(graph, "builder"):
                    out[str(name)] = _wrappers(graph)
    return out


def _wrappers(graph: Any) -> list[AgentMiddleware]:
    found: list[AgentMiddleware] = []
    seen: set[int] = set()

    def walk(fn: Any) -> None:
        if id(fn) in seen:
            return
        seen.add(id(fn))
        owner = getattr(fn, "__self__", None)
        if isinstance(owner, AgentMiddleware) and owner not in found:
            found.append(owner)
        for cell in getattr(getattr(fn, "__func__", fn), "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:  # an empty cell
                continue
            if isinstance(value, AgentMiddleware):
                if value not in found:
                    found.append(value)
            elif callable(value):
                walk(value)

    wrap = getattr(graph.builder.nodes["tools"].runnable, "_wrap_tool_call", None)
    if wrap is not None:
        walk(wrap)
    return found


def _todo_validation_value(agent: Any) -> str:
    """What checks a todo list, per agent (Chapter 7): no write_todos, the
    after_model check only, or the plan validator middleware wrapping it."""
    from inquest.plan import planning_reach

    return _per_agent(planning_reach(agent))


def _per_agent(held: dict[str, str]) -> str:
    """One value when every agent holds the same, else one per agent."""
    kinds = set(held.values())
    if len(kinds) == 1:
        return f"{kinds.pop()} on all {len(held)} agents"
    return "; ".join(f"{name}: {kind}" for name, kind in held.items())


def _guard(layers: list[AgentMiddleware]) -> Any:
    from inquest.provenance import ProvenanceMiddleware

    return next((m for m in layers if isinstance(m, ProvenanceMiddleware)), None)


def _framing_value(agent: Any) -> str:
    """What each agent's reads and task results arrive in (Chapter 6)."""
    held = {}
    for name, layers in tool_wrappers(agent).items():
        guard = _guard(layers)
        held[name] = (
            "no envelope"
            if guard is None
            else "the provenance envelope, with quarantine"
            if guard.quarantine
            else "the provenance envelope"
        )
    return _per_agent(held)


def _write_value(agent: Any) -> str:
    """What records who wrote each agent's files (Chapter 6)."""
    return _per_agent(
        {
            name: "none" if _guard(layers) is None else "tags beside every write"
            for name, layers in tool_wrappers(agent).items()
        }
    )


def _stop_condition(agent: Any) -> str:
    """The stop condition the graph has: read from the completion check node's own
    middleware, if there is one."""
    node = agent.builder.nodes.get("CompletionCheck.after_model")
    if node is None:
        return "no tool call ends the run"
    check = getattr(getattr(node.runnable, "func", None), "__self__", None)
    if getattr(check, "always", False):
        return (
            "verify before stop: the first final reply is sent back once to "
            "re-check each root cause against its evidence"
        )
    return "completion check: a reply with no parseable report is sent back once"


def merge(rows: list[Row], path: Path) -> list[dict[str, Any]]:
    """Write ROWS to PATH, keeping every existing verdict and its evidence.

    A row whose value moved since its verdict was given is marked `stale: true`: the
    verdict was measured against the old value, so a CI gate treats it as unproven.
    """
    old = (
        {r["id"]: r for r in (yaml.safe_load(path.read_text(encoding="utf-8")) or [])}
        if path.exists()
        else {}
    )
    out = []
    for row in rows:
        d = asdict(row)
        if row.id in old:
            d["verdict"] = old[row.id].get("verdict")
            d["evidence"] = old[row.id].get("evidence")
            moved = old[row.id].get("value") != d["value"]
            if d["verdict"] and (moved or old[row.id].get("stale")):
                d["stale"] = True
        out.append(d)
    path.write_text(
        yaml.safe_dump(out, sort_keys=False, width=72), encoding="utf-8", newline="\n"
    )
    return out
