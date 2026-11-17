---
name: checkout-api
description: Halyard runbook for checkout-api. Use when an incident involves checkout-api or a service that depends on it.
---

# checkout-api

Role: cart and checkout.

Depends on: payments-gateway, inventory-svc, postgres-orders, redis-cache.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
