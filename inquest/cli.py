"""Command line: generate fixtures, run one incident, run the A/A diff, write the
ledger.

inquest generate
inquest run INC-001 [--model gpt-oss:20b-cloud]
inquest aa [--model ...] [--repeats 3] [--out runs/ch01/aa.jsonl]
inquest ledger [--model ...] [--out ledger.yml]
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel

DEFAULT_MODEL = "gpt-oss:20b-cloud"


KEY_VAR = "INQUEST_ANTHROPIC_API_KEY"


def anthropic_key() -> str:
    """The key Inquest uses for Claude models, from its own variable only.

    Inquest never reads ANTHROPIC_API_KEY: other tools on the machine (Claude Code
    among them) read that one, and a key set there would be billed for their work
    too.
    """
    key = os.environ.get(KEY_VAR, "").strip()
    if not key:
        raise SystemExit(
            f"{KEY_VAR} is not set; Inquest does not fall back to ANTHROPIC_API_KEY"
        )
    return key


def model_factory(name: str) -> Callable[[], BaseChatModel]:
    """A fresh chat model per run: Ollama tags go to ChatOllama, claude-* to
    ChatAnthropic."""

    def make() -> BaseChatModel:
        if name.startswith("claude-"):
            from langchain_anthropic import ChatAnthropic

            key = anthropic_key()
            # model_name and api_key are pydantic aliases, which mypy cannot see.
            chat: Any = ChatAnthropic
            return chat(model_name=name, api_key=key)  # type: ignore[no-any-return]
        from langchain_ollama import ChatOllama

        # The cloud serves its own window; num_ctx would only cap it.
        if name.endswith("-cloud"):
            return ChatOllama(model=name, temperature=0)
        # Local Ollama's default window is far smaller.
        return ChatOllama(model=name, temperature=0, num_ctx=32768)

    return make


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="inquest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate")
    r = sub.add_parser("run")
    r.add_argument("incident")
    r.add_argument("--model", default=DEFAULT_MODEL)
    a = sub.add_parser("aa")
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--out", default="runs/ch01/aa.jsonl")
    a.add_argument(
        "--no-retry",
        action="store_true",
        help="no retry and no reruns: rebuilds Chapter 1's first A/A",
    )
    rn = sub.add_parser("rent")
    rn.add_argument("--model", default=DEFAULT_MODEL)
    rn.add_argument("--repeats", type=int, default=2)
    rn.add_argument("--out", default="runs/ch02/rent.jsonl")
    sh = sub.add_parser("shape")
    sh.add_argument("--out", default="shapes")
    led = sub.add_parser("ledger")
    led.add_argument("--model", default=DEFAULT_MODEL)
    led.add_argument("--out", default="ledger.yml")
    args = ap.parse_args(argv)

    if args.cmd == "generate":
        from inquest import tickets
        from inquest.fixtures import generate

        print(f"wrote {generate()} bundles and {tickets.generate()} tickets")
    elif args.cmd == "run":
        from inquest.records import append
        from inquest.run import run_incident

        record = run_incident(model_factory(args.model), args.model, args.incident)
        # Every live run is kept, so its report can be scored again later.
        append(Path("runs/scratch") / f"{args.model.replace(':', '_')}.jsonl", record)
        print(json.dumps(asdict(record), indent=2))
    elif args.cmd == "aa":
        from inquest.aa import noise_floor, run_aa, summarize

        records = run_aa(
            model_factory(args.model),
            args.model,
            Path(args.out),
            repeats=args.repeats,
            retry_calls=not args.no_retry,
        )
        for row in summarize(records):
            print(row)
        print("noise floor (spread of model calls / median):", noise_floor(records))
    elif args.cmd == "rent":
        from inquest.rent import run_rent, summarize as summarize_rent

        records = run_rent(
            model_factory(args.model), args.model, Path(args.out), repeats=args.repeats
        )
        print(json.dumps(summarize_rent(records), indent=2))
    elif args.cmd == "shape":
        from inquest.shape import write_worksheets

        for name, sheet in write_worksheets(Path(args.out)).items():
            print(f"{name}: {sheet['outcome']}")
    elif args.cmd == "ledger":
        from inquest.agent import build_inquest
        from inquest.fixtures import load_bundle
        from inquest.ledger import inspect_defaults, merge
        from inquest.tools import Sink
        import tempfile

        model = model_factory(args.model)()
        agent = build_inquest(
            model, load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp()))
        )
        rows = merge(inspect_defaults(model, agent), Path(args.out))
        for row in rows:
            print(f"{row['id']:<36} {row['value']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
