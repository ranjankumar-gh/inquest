# order-worker

Role: consumes orders.created from Kafka.

Depends on: postgres-orders, notification-worker.

First checks: recent deploys and changes, error rate, latency, and the newest ERROR lines.
