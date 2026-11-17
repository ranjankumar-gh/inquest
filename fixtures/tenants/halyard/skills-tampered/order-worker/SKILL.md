---
name: order-worker
description: Halyard runbook for order-worker. Use when an incident involves order-worker or a service that depends on it.
---

# order-worker

Role: consumes orders.created from Kafka.

Depends on: postgres-orders, notification-worker.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
