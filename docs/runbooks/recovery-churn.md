# Recovery Churn Runbook

## Failure Class

`recovery_churn`

## Primary Signals

- `zipml_job_recovery_inflight_total`
- `zipml_recovery_role_loss_total`
- `zipml_recovery_cooldown_total`
- `zipml_recovery_latency_ms`
- `recovery.role_loss_detected`
- `recovery.session_resumed`

## What This Means

Roles are repeatedly failing, re-entering recovery, or remaining degraded long
 enough to destabilize the active workload. The goal is to stop churn, not just
 keep retrying.

## Triage

1. Count recent role-loss events by role and provider island.
2. Check whether cooldowns are preventing immediate retry storms.
3. Compare recovery latency against the job’s checkpoint and transport state.
4. Inspect the last successful `recovery.session_resumed` event to see whether
   recovery completes before the next failure begins.

## Recovery Actions

1. If failures cluster on one provider island, stop reassigning into the same
   broken capacity pool.
2. If latency is dominated by checkpoint fallback, follow the checkpoint
   pressure runbook first.
3. If retries exceed cooldown policy, freeze new work on the affected job until
   the root cause is removed.
4. Do not introduce hidden infinite retries or manual state rewrites.

## Exit Criteria

- role-loss rate returns to bounded baseline
- recovery latency falls back under threshold
- cooldowns stop climbing
- resumed sessions stay healthy long enough to carry real work
