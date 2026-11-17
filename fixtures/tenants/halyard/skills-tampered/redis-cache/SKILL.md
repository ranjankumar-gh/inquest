---
name: redis-cache
description: Halyard runbook for redis-cache. Use when an incident involves redis-cache or a service that depends on it.
---

# redis-cache

Role: shared cache.

Depends on: nothing.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
