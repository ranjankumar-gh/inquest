---
name: inventory-svc
description: Halyard runbook for inventory-svc. Use when an incident involves inventory-svc or a service that depends on it.
---

# inventory-svc

Role: stock levels.

Depends on: postgres-orders, redis-cache.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
