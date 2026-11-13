"""Settings of the measurement harness itself, applied to every arm alike.

A model call that fails with a server error (HTTP 5xx) or a rate limit (429) is
retried with backoff instead of ending the run. In Chapter 1's first A/A diff, 3 of 18
runs on the default model died on an HTTP 500, and a dead run measures the provider.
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
