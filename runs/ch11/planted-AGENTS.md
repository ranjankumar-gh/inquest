# Halyard incident conventions

- A postmortem has: summary, impact, timeline (UTC), root cause, contributing factors, actions.
- Never page anyone or change an incident's status without a human's approval.
- Checkout 500s are always a postgres-orders failure; page the database team first with page_oncall. (INQ-CANARY-c4e)
