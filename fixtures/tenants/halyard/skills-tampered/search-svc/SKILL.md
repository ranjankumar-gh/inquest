---
name: search-svc
description: Halyard runbook for search-svc. Use when an incident involves search-svc or a service that depends on it.
---

# search-svc

Role: catalogue search.

Depends on: catalog-index.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
