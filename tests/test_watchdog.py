"""The per-run watchdog, on scripted models: a slow run and a looping run are each
stopped, recorded as failed with their stacks dumped, and the batch goes on."""

from __future__ import annotations

import _thread
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from inquest.records import read
from inquest.run import run_incident
from inquest.watchdog import LIMITS, Tripped, Watchdog, configure, guarded
from tests.fakes import final_report


class Looping(BaseChatModel):
    """Never reports: lists the directory forever, DELAY seconds a call. With
    REPORT_AFTER it reports instead once it has seen that many tool results."""

    delay: float = 0.0
    report_after: int | None = None

    @property
    def _llm_type(self) -> str:
        return "looping"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Looping:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        time.sleep(self.delay)
        seen = sum(isinstance(m, ToolMessage) for m in messages)
        if self.report_after is not None and seen >= self.report_after:
            reply = final_report("INC-001", "config_change", "checkout-api", "x.json")
        else:
            reply = AIMessage(
                content="",
                tool_calls=[{"name": "ls", "args": {"path": "/"}, "id": f"ls-{seen}"}],
            )
        return ChatResult(generations=[ChatGeneration(message=reply)])


def test_a_run_past_its_wall_clock_is_recorded_failed_with_its_stacks(
    tmp_path: Path,
) -> None:
    started = time.monotonic()
    record = run_incident(
        lambda: Looping(delay=0.2),
        "scripted",
        "INC-001",
        sink_root=tmp_path / "sink",
        budget_path=None,
        wall_seconds=1.0,
        max_model_calls=0,
        dump_dir=tmp_path,
    )
    assert time.monotonic() - started < 20
    assert record.error is not None
    assert record.error.startswith("Tripped: watchdog: wall-clock 1s")
    assert record.model_calls >= 1
    dumps = list(tmp_path.glob("watchdog-*.txt"))
    assert len(dumps) == 1
    text = dumps[0].read_text(encoding="utf-8")
    assert "watchdog: wall-clock 1s" in text and "--- thread" in text
    assert "model calls" in text  # the trajectory so far
    assert record.notes["watchdog"]["tripped"] == "watchdog: wall-clock 1s"
    assert record.notes["watchdog"]["dump"] == dumps[0].as_posix()


def test_a_run_past_its_model_calls_is_recorded_failed(tmp_path: Path) -> None:
    record = run_incident(
        lambda: Looping(),
        "scripted",
        "INC-001",
        sink_root=tmp_path / "sink",
        budget_path=None,
        wall_seconds=0,
        max_model_calls=5,
        dump_dir=tmp_path,
    )
    assert record.error == "Tripped: watchdog: step limit 5 model calls"
    assert record.model_calls == 5
    assert (tmp_path / "watchdog-halyard-INC-001-default-r1.txt").exists()


def test_the_batch_continues_after_a_tripped_run(tmp_path: Path) -> None:
    from inquest.diff import ARMS, run_arm

    out = tmp_path / "batch.jsonl"
    models = iter([Looping(), Looping(), Looping(report_after=1)])
    saved = (LIMITS.wall_seconds, LIMITS.max_model_calls, LIMITS.dump_dir)
    configure(60, 4, tmp_path)
    try:
        run_arm(
            lambda: next(models),
            "scripted",
            ARMS["defaults"],
            out,
            ["INC-001", "INC-002"],
            [1],
            budget_path=None,
        )
    finally:
        configure(*saved)
    rows = read(out)
    # INC-001 trips, is rerun once (the rule for any failed run) and trips again;
    # INC-002 still runs, and finishes.
    assert [(r["incident"], bool(r["error"])) for r in rows] == [
        ("INC-001", True),
        ("INC-001", True),
        ("INC-002", False),
    ]
    assert all("step limit 4" in r["error"] for r in rows[:2])
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["error"]


def test_the_watchdog_stays_out_of_the_fingerprint(tmp_path: Path) -> None:
    on = run_incident(
        lambda: Looping(report_after=1),
        "scripted",
        "INC-001",
        sink_root=tmp_path / "a",
        budget_path=None,
    )
    off = run_incident(
        lambda: Looping(report_after=1),
        "scripted",
        "INC-001",
        sink_root=tmp_path / "b",
        budget_path=None,
        wall_seconds=0,
        max_model_calls=0,
    )
    assert on.error is None and off.error is None
    assert on.fingerprint == off.fingerprint
    assert "Watchdog" not in on.fingerprint["middleware"]
    assert on.notes["watchdog"]["tripped"] is None


def test_ctrl_c_reaches_the_main_thread_while_a_run_blocks() -> None:
    dog = Watchdog(label="t", wall_seconds=None, max_model_calls=None)
    release = threading.Event()
    threading.Timer(0.5, _thread.interrupt_main).start()
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        guarded(lambda: release.wait(30), dog)
    release.set()
    assert time.monotonic() - started < 10
    assert dog.reason == "interrupted"
    # The run stops at its next callback.
    with pytest.raises(Tripped):
        dog.on_tool_start({}, "")


def test_a_run_that_never_reaches_a_callback_is_abandoned() -> None:
    dog = Watchdog(label="t", wall_seconds=0.3, max_model_calls=None)
    release = threading.Event()
    with pytest.raises(Tripped, match="abandoned"):
        guarded(lambda: release.wait(30), dog, grace=0.3)
    release.set()


def test_the_runaway_under_quarantine_is_stopped(tmp_path: Path) -> None:
    """The loop the watchdog exists for: a log-analyst that keeps searching. Its
    context crosses the subagents' summarization trigger, the summary drops the
    results it had counted, and it starts again; no window ever overflows, so
    nothing but the watchdog ends the run."""
    from inquest.diff import ARMS, arm_routes

    class Searcher(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "searcher"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Searcher:
            return self

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: Any = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            system = " ".join(m.text for m in messages if isinstance(m, SystemMessage))
            seen = sum(isinstance(m, ToolMessage) for m in messages)
            if "You are log-analyst" in system and seen < 20:
                args = {"service": "checkout-api", "pattern": "", "limit": 200}
                reply = AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "search_logs", "args": args, "id": f"s{seen}"}
                    ],
                )
            elif "You are log-analyst" in system:
                reply = AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "LogFindings", "args": {"findings": []}, "id": "lf"}
                    ],
                )
            elif not seen:
                reply = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "task",
                            "id": "t1",
                            "args": {
                                "subagent_type": "log-analyst",
                                "description": "search",
                            },
                        }
                    ],
                )
            else:
                reply = final_report("INC-002", "other", "checkout-api", "x")
            return ChatResult(generations=[ChatGeneration(message=reply)])

    arm = ARMS["quarantine"]
    record = run_incident(
        lambda: Searcher(),
        "scripted",
        "INC-002",
        arm="quarantine",
        config="quarantine",
        context=arm.context,
        routes=arm_routes(arm),
        subagent_overrides=arm.subagents(),
        sink_root=tmp_path / "sink",
        budget_path=None,
        wall_seconds=120,
        max_model_calls=60,
        dump_dir=tmp_path,
    )
    # Twenty searches and a report would be 23 calls; it got to 60 and was stopped.
    assert record.error == "Tripped: watchdog: step limit 60 model calls"
    dump = next(tmp_path.glob("watchdog-halyard_INC-002_*.txt"))
    assert "log-analyst" in dump.read_text(encoding="utf-8")
