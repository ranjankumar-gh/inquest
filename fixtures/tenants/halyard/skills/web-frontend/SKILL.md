---
name: web-frontend
description: Halyard runbook for web-frontend. Use when an incident involves web-frontend or a service that depends on it.
---

# web-frontend

Role: customer web and mobile API edge.

Depends on: edge-waf, checkout-api, search-svc.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
