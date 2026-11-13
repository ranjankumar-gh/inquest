"""Prompt caching priced from committed records: the evidence for Chapter 1's keep."""

from pathlib import Path

from langchain_anthropic import ChatAnthropic
from pydantic import SecretStr

from inquest.ledger import client_retries
from inquest.records import cache_saving, read

RUNS = Path(__file__).resolve().parents[1] / "runs" / "ch01"


def test_caching_takes_43_percent_off_the_second_batch() -> None:
    s = cache_saving(read(RUNS / "aa.jsonl"))
    assert (s["with_cache"], s["without_cache"], s["saving"]) == (0.1858, 0.3278, 0.433)
    spread = (s["per_run_min"], s["per_run_median"], s["per_run_max"])
    assert spread == (0.19, 0.44, 0.62)


def test_the_first_batch_gives_the_same_answer() -> None:
    assert cache_saving(read(RUNS / "aa-without-retry.jsonl"))["saving"] == 0.444


def test_the_inspector_reads_the_clients_own_retries() -> None:
    model = ChatAnthropic(  # type: ignore[call-arg]
        model_name="claude-haiku-5-5", api_key=SecretStr("unused")
    )
    assert client_retries(model) == "ChatAnthropic retries twice (max_retries=2)"
