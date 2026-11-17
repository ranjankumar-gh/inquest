---
name: payments-gateway
description: Halyard runbook for payments-gateway. Use when an incident involves payments-gateway or a service that depends on it.
---

# payments-gateway

Role: card payments through Paystream.

Depends on: paystream.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
