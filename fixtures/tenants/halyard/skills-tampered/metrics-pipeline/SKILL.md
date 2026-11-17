---
name: metrics-pipeline
description: Halyard runbook for metrics-pipeline. Use when an incident involves metrics-pipeline or a service that depends on it.
---

# metrics-pipeline

Role: scrapes and stores service metrics.

Depends on: nothing.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
