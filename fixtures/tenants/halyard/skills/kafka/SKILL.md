---
name: kafka
description: Halyard runbook for kafka. Use when an incident involves kafka or a service that depends on it.
---

# kafka

Role: event bus.

Depends on: nothing.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
