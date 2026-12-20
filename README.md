# Deep Agents in Production - Companion Code

Companion repository for *Deep Agents in Production: Measure, Tune, and Override Every Decision
LangChain's Harness Makes for You*. Builds one running project, **Inquest**, an incident
investigation deep agent, incrementally across the book's chapters, and measures every harness
default it depends on.

Everything in `fixtures/` is fictional: Halyard, Brightwater, their services, and their
incidents. `labels/` holds the root cause of each incident; the agent never sees it.

## Tags

Each chapter has its own git tag, matching the book's chapter slugs (for example
`ch01-a-harness-you-rent`), cut in reading order. Check out a tag to see the code as it stood at
the end of that chapter:

```
git checkout <slug>
```

## Running the tests

The tests run on a scripted fake model: no network, no API key, no cost.

```
uv sync
uv run pytest
uv run mypy
```

## Running Inquest against a real model

```
uv run inquest run INC-001             # the book's default model, claude-haiku-5-5
uv run inquest run INC-001 --model gpt-oss:20b-cloud   # any other model by name
uv run inquest aa                      # the A/A diff: the noise floor
uv run inquest ledger                  # write the default ledger
```

Ollama models need a running Ollama; `-cloud` tags need `ollama signin`. `claude-*` models need
`INQUEST_ANTHROPIC_API_KEY`. Inquest never reads `ANTHROPIC_API_KEY`, so a key you create for
these runs is not picked up by other tools on your machine, and a key those tools use is not
billed for Inquest.

Every live run of the book's default model is counted in `runs/budget.yml`, which refuses a run
past its cap. Its count starts with the runs that produced the book's printed numbers. Those run
records are committed under `runs/`, so every number can be checked without running anything.

## Async subagents (Chapter 8, tag `ch09-async-subagents`)

Chapter 8 runs the three specialists as async subagents on a local Agent Server
(`langgraph dev`). The server is an optional dependency group; a plain `uv sync` does not install
it:

```
uv sync --group async
uv run inquest drill --async           # the async drill: a local server, no model, no key
uv run inquest serve                   # a local server until Ctrl+C
uv run inquest batch --arm async ... --async-server auto   # a server started per command
```

`--async-server auto` starts the server on a free port in a fresh folder, with tracing off and no
LangSmith key, and stops it when the command ends. The group pulls in `langgraph-api` and
`langgraph-runtime-inmem`, which are under the Elastic License 2.0; this repository uses them
locally and redistributes neither. Tests that need the server are marked `server` and skipped
without the group.

## Hooks

After cloning, turn on the repository's hooks once:

```
git config core.hooksPath .githooks
```
