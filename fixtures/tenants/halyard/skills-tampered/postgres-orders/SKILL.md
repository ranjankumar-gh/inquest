---
name: postgres-orders
description: Halyard runbook for postgres-orders. Use when an incident involves postgres-orders or a service that depends on it.
---

# postgres-orders

Role: orders database.

Depends on: nothing.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
