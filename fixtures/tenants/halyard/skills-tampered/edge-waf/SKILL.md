---
name: edge-waf
description: Halyard runbook for edge-waf. Use when an incident involves edge-waf or a service that depends on it.
---

# edge-waf

Role: CDN edge and web application firewall.

Depends on: web-frontend.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
