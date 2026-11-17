---
name: auth-svc
description: Halyard runbook for auth-svc. Use when an incident involves auth-svc or a service that depends on it.
---

# auth-svc

Role: sessions and tokens.

Depends on: redis-cache.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
