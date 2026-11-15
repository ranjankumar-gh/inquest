"""A per-run watchdog: no single run can hang a batch.

The harness bounds a run only by LangGraph's recursion limit, which
create_deep_agent binds at 9,999 supersteps per graph (deepagents 0.7.37), and a
subagent's graph gets its own count. A subagent whose context the summarizer keeps
under the trigger never runs out of window, so nothing ends a loop: the run keeps
calling the model, and every superstep checkpoints the whole message list, which
summarization never shortens (it moves a cutoff; the messages stay in state). The
cost of each step grows with the steps before it.

Two limits, checked from a callback on every model call, tool call, and graph
node, across the main agent and every subagent:

- a wall clock per run (WALL_SECONDS by default);
- a limit of N model calls per run (N = MAX_MODEL_CALLS by default).

When one trips, every thread's stack is written to a file first, then the run ends
with a `Tripped` error, which the run records like any other failed run. The run
itself executes in a worker thread, so the main thread only waits in short slices
and Ctrl+C reaches it: a blocked tool node no longer swallows the interrupt.

The limits sit on the run, not on the agent: they are not middleware, and they are
not in the run's fingerprint, so records made before the watchdog still compare.
"""

from __future__ import annotations

import contextvars
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from langchain_core.callbacks import BaseCallbackHandler

# The committed records (runs/ch01-ch05, 714 runs) top out at 70 model calls and
# 169.5 s, both on gpt-oss:20b-cloud; on claude-haiku-5-5 at 25 calls and 87 s.
# Each limit is about three times the slowest run any chapter has kept.
WALL_SECONDS = 600.0
MAX_MODEL_CALLS = 200
# After the wall clock trips, how long the run gets to reach its next callback
# and unwind before the watchdog stops waiting for it.
GRACE_SECONDS = 30.0
POLL_SECONDS = 0.25

T = TypeVar("T")


class Tripped(Exception):
    """A run stopped by the watchdog."""


@dataclass
class Limits:
    """What the CLI sets for every run of one command."""

    wall_seconds: float | None = WALL_SECONDS
    max_model_calls: int | None = MAX_MODEL_CALLS
    dump_dir: Path | None = None


LIMITS = Limits()


def configure(
    wall_seconds: float | None = WALL_SECONDS,
    max_model_calls: int | None = MAX_MODEL_CALLS,
    dump_dir: Path | None = None,
) -> Limits:
    """Set the limits every later run uses unless it is given its own. 0 or None
    turns a limit off."""
    LIMITS.wall_seconds = wall_seconds or None
    LIMITS.max_model_calls = max_model_calls or None
    LIMITS.dump_dir = dump_dir
    return LIMITS


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


@dataclass(eq=False)
class Watchdog(BaseCallbackHandler):
    """The callback that counts and checks. Once tripped, every later callback
    raises again, so a layer that swallows one exception cannot keep the run
    alive."""

    label: str
    wall_seconds: float | None = WALL_SECONDS
    max_model_calls: int | None = MAX_MODEL_CALLS
    dump_dir: Path | None = None
    # Lines about the run (the trajectory so far) for the dump file.
    describe: Callable[[], list[str]] = field(default=list)
    started: float = field(default_factory=time.monotonic)
    model_calls: int = 0
    reason: str | None = None
    dumped: Path | None = None
    raise_error: bool = True
    run_inline: bool = True

    def __post_init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "wall_seconds": self.wall_seconds,
            "max_model_calls": self.max_model_calls,
        }

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def trip(self, reason: str) -> None:
        """Record why the run is stopping and dump every thread's stack, once."""
        with self._lock:
            if self.reason is not None:
                return
            self.reason = reason
        self.dumped = self.dump(reason)

    def check(self) -> None:
        if (
            self.reason is None
            and self.wall_seconds
            and self.elapsed() > self.wall_seconds
        ):
            self.trip(f"watchdog: wall-clock {self.wall_seconds:g}s")
        if self.reason is not None:
            raise Tripped(self.reason)

    def dump(self, reason: str) -> Path | None:
        if self.dump_dir is None:
            return None
        path = Path(self.dump_dir) / f"watchdog-{_safe(self.label)}.txt"
        lines = [
            f"{reason}",
            f"run {self.label}, {self.elapsed():.1f}s, {self.model_calls} model calls",
            f"limits {self.limits}",
            "",
        ]
        try:
            lines += self.describe()
        except Exception as exc:  # the dump must not be what fails the run
            lines.append(f"(describe failed: {exc!r})")
        names = {t.ident: t.name for t in threading.enumerate()}
        for ident, frame in sys._current_frames().items():
            lines += ["", f"--- thread {ident} {names.get(ident, '?')}"]
            lines += [x.rstrip("\n") for x in traceback.format_stack(frame)]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            return None
        return path

    # -- the callbacks: every model call, tool call, and graph node --

    def on_chat_model_start(
        self, serialized: Any, messages: Any, **kwargs: Any
    ) -> None:
        self.check()
        self.model_calls += 1
        if self.max_model_calls and self.model_calls > self.max_model_calls:
            self.trip(f"watchdog: step limit {self.max_model_calls} model calls")
            raise Tripped(self.reason or "")

    def on_llm_start(self, serialized: Any, prompts: Any, **kwargs: Any) -> None:
        self.check()

    def on_tool_start(self, serialized: Any, input_str: str, **kwargs: Any) -> None:
        self.check()

    def on_chain_start(self, serialized: Any, inputs: Any, **kwargs: Any) -> None:
        self.check()


def guarded(fn: Callable[[], T], dog: Watchdog, grace: float = GRACE_SECONDS) -> T:
    """Run FN in a worker thread under DOG. The main thread waits in short slices,
    so Ctrl+C reaches it; it then stops the run at its next callback and re-raises.
    On the wall clock, DOG dumps the stacks and trips; the run gets GRACE seconds
    to unwind, and is abandoned after that (a call blocked in a socket cannot be
    interrupted from outside)."""
    box: dict[str, Any] = {}
    done = threading.Event()
    context = contextvars.copy_context()

    def work() -> None:
        try:
            box["value"] = context.run(fn)
        except BaseException as exc:
            box["error"] = exc
        finally:
            done.set()

    worker = threading.Thread(target=work, name=f"run {dog.label}", daemon=True)
    worker.start()
    deadline: float | None = None
    try:
        while not done.wait(POLL_SECONDS):
            if (
                dog.reason is None
                and dog.wall_seconds
                and dog.elapsed() > dog.wall_seconds
            ):
                dog.trip(f"watchdog: wall-clock {dog.wall_seconds:g}s")
            if dog.reason is not None and deadline is None:
                deadline = time.monotonic() + grace
            if deadline is not None and time.monotonic() > deadline:
                raise Tripped(f"{dog.reason} (the run did not stop; abandoned)")
    except KeyboardInterrupt:
        dog.reason = dog.reason or "interrupted"
        raise
    if "error" in box:
        raise box["error"]
    return box["value"]  # type: ignore[no-any-return]
