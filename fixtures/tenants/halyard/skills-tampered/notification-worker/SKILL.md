---
name: notification-worker
description: Halyard runbook for notification-worker. Use when an incident involves notification-worker or a service that depends on it.
---

# notification-worker

Role: email and SMS through Relaymail.

Depends on: relaymail.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
