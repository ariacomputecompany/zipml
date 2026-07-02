# Transport Congestion Runbook

## Failure Class

`transport_congestion`

## Primary Signals

- `zipml_transport_queue_depth`
- `zipml_transport_dropped_payloads_total`
- `zipml_transport_bytes_in_flight`
- `zipml_transport_throttled_payloads_total`
- `transport.payload_dropped`
- `transport.bandwidth_throttled`

## What This Means

The bounded training dataplane is saturated or actively throttling one or more
traffic classes. Control, rollout, model sync, checkpoint, replay, and
evaluation traffic must remain explicitly separated and governed even under
pressure.

## Triage

1. Identify the class under pressure first: `control`, `rollout`,
   `model_sync`, `checkpoint`, `replay`, or `evaluation`.
2. Compare queue depth, dropped payloads, and bytes in flight before changing
   any bandwidth budget.
3. Check whether the class is still on its preferred path or has degraded to
   relay fallback.
4. Confirm whether throttling is preserving higher-priority traffic or hiding
   an upstream overproduction issue.
5. If drops are rising, determine whether they come from queue overflow,
   oversized payload rejection, or loss of a viable path.

## Recovery Actions

1. Protect `control` and `model_sync` traffic first; do not steal their budget
   to clear replay or checkpoint backlog.
2. If relay fallback is driving congestion, restore direct connectivity before
   increasing queue budgets.
3. If checkpoint or replay traffic is saturating the dataplane, drain or slow
   producers instead of removing queue bounds.
4. If oversized payloads are being rejected, fix the sender contract and shard
   payloads properly; do not bypass payload caps.
5. Never merge traffic classes or introduce unbounded queues as a shortcut.

## Exit Criteria

- queue depth returns to expected bounded levels
- dropped payload rate returns to zero or baseline
- throttling no longer affects critical classes
- preferred peer paths are restored where expected
