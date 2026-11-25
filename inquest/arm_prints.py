"""R0's earlier-arm check: every arm that runs without the Agent Server, run once on
a scripted model, printed as its fingerprint and the hash of the request bodies it
sent.

Chapter 15's R0 asks that no earlier arm's scripted fingerprint move with the
chapter's code. `inquest.arm_prints OUT` writes one block per arm: each fingerprint
field, and the number and hash of the model requests (the body the chat client would
send, as the bounds drill compares them). `--compare A B` reads two such files and
names every field that differs, `ledger_harness` set aside: it hashes every harness
row's value, so a chapter that adds ledger rows moves it on every arm, as the bounds
drill's own fingerprint case allows. The module only reads what `run_incident`
returns, so it runs unchanged on an earlier commit's code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SET_ASIDE = ("ledger_harness",)
# The arms Chapter 15 adds, and the two that need the local Agent Server.
SKIPPED = ("async", "async-supervised", "durable")


def earlier_arms() -> list[str]:
    """The arms in diff.ARMS order, without the Agent Server's and Chapter 15's."""
    from inquest.diff import ARMS

    return [name for name in ARMS if name not in SKIPPED]


def arm_lines(names: list[str]) -> list[str]:
    from langchain_anthropic import ChatAnthropic

    from inquest.bounds_drill import MODEL, _scripted

    chat: Any = ChatAnthropic
    client = chat(model_name=MODEL, api_key="not-a-key")
    lines: list[str] = []
    for name in names:
        record, model = _scripted(name)
        bodies = [json.dumps(client._get_request_payload(r), sort_keys=True, default=str)
                  for r in model.requests]
        digest = hashlib.sha256("\n".join(bodies).encode("utf-8")).hexdigest()[:12]
        lines.append(f"arm {name}")
        for key, value in sorted(record.fingerprint.items()):
            lines.append(f"  {key}: {value}")
        lines.append(f"  requests: {len(bodies)} sha256:{digest}")
    return lines


def _blocks(path: Path) -> dict[str, dict[str, str]]:
    blocks: dict[str, dict[str, str]] = {}
    current: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("arm "):
            current = blocks.setdefault(line[4:], {})
        elif line.startswith("  ") and ": " in line:
            key, value = line[2:].split(": ", 1)
            current[key] = value
    return blocks


def compare_lines(before: Path, after: Path) -> list[str]:
    a, b = _blocks(before), _blocks(after)
    lines = [f"compared {before.name} and {after.name}, {', '.join(SET_ASIDE)} set aside"]
    same = 0
    for name in [*a, *(n for n in b if n not in a)]:
        if name not in a or name not in b:
            lines.append(f"{name}: only in {after.name if name not in a else before.name}")
            continue
        moved = sorted(k for k in set(a[name]) | set(b[name])
                       if k not in SET_ASIDE and a[name].get(k) != b[name].get(k))
        aside = [k for k in SET_ASIDE if a[name].get(k) != b[name].get(k)]
        if moved:
            lines.append(f"{name}: MOVED {', '.join(moved)}")
        else:
            same += 1
            lines.append(f"{name}: identical" + (f" ({', '.join(aside)} moved, set aside)" if aside else ""))
    lines.append(f"{same} of {len(set(a) | set(b))} arms identical in every other field and in their requests")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m inquest.arm_prints")
    p.add_argument("out", nargs="?", help="write the arms' prints here (default stdout)")
    p.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = p.parse_args(argv)
    if args.compare:
        lines = compare_lines(Path(args.compare[0]), Path(args.compare[1]))
    else:
        lines = arm_lines(earlier_arms())
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 1 if any(": MOVED " in line or ": only in " in line for line in lines) else 0


if __name__ == "__main__":
    raise SystemExit(main())
