"""Settings of the measurement harness itself, applied to every arm alike.

A model call that fails with a server error (HTTP 5xx) or a rate limit (429) is
retried with backoff instead of ending the run. On gpt-oss:20b-cloud, which has no
client retry, 3 of Chapter 1's first 18 A/A runs died on an HTTP 500
(runs/ch01/aa-without-retry-gpt-oss-20b.jsonl), and a dead run measures the provider.
On claude-haiku-5-5 the same batch had no failed call
(runs/ch01/aa-without-retry.jsonl), and ChatAnthropic retries twice on its own before
this layer sees an error.
A run that still fails after the retries raises, is recorded with its error, and is
excluded from every score.
"""

from __future__ import annotations

from langchain.agents.middleware import ModelRetryMiddleware


def transient(exc: Exception) -> bool:
    """A provider-side failure worth retrying: a 5xx or a 429, from any client
    library."""
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    return isinstance(status, int) and (status >= 500 or status == 429)


def retry() -> ModelRetryMiddleware:
    return ModelRetryMiddleware(
        max_retries=3,
        retry_on=transient,
        on_failure="error",
        initial_delay=2.0,
        backoff_factor=2.0,
        max_delay=30.0,
    )
