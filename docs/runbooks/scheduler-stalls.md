# Scheduler Stall Runbook

## Failure Class

`scheduler_stall`

## Primary Signals

- `zipml_scheduler_blocked_work_items`
- `zipml_scheduler_fairness_soft_cap_hits_total`
- `zipml_scheduler_stale_policy_rejections_total`
- `scheduler.work_blocked`
- `scheduler.assignment_leased`

## What This Means

The scheduler has runnable or expected work that is not progressing through
claim, lease, or activation at the expected rate. This is a production control
path issue, not a dashboard-only anomaly.

## Triage

1. Inspect blocked reasons and confirm one of the canonical labels is rising:
   `queue_missing`, `waiting_for_dataset`, `waiting_for_replay`,
   `waiting_for_checkpoint`, `waiting_for_policy`, `waiting_for_transfer`,
   `waiting_for_cohort`, `waiting_for_recovery`, `waiting_for_topology`,
   `lease_held_by_peer`, `already_running`, `not_eligible`,
   `role_mismatch`, `queue_mismatch`, `claim_mode_mismatch`,
   `worker_offline`, `worker_busy`, `insufficient_capacity`,
   `fairness_submitter_cap`, `fairness_pool_cap`,
   `fairness_workload_cap`, `fairness_model_cap`,
   `stale_version`, `stale_policy`, or `restart_required`.
2. Compare `blocked_work_items`, `leased_work_items`, and `active_work_items`
   on the affected network and job.
3. Check for stale policy or stale version rejections before forcing requeue.
4. If fairness soft caps are rising, validate submitter, pool, workload, and
   model distribution before overriding queue order.
5. Review recent `scheduler.work_blocked` and `scheduler.assignment_leased`
   events to confirm whether work is failing before or after lease.

## Recovery Actions

1. If the blocker is dataset or replay readiness, hand off to the data owner
   and do not force scheduler bypasses.
2. If the blocker is transfer or cohort readiness, inspect checkpoint and
   transport runbooks before recycling workers.
3. If the blocker is stale policy/version, republish the authoritative policy
   and allow reconciliation to requeue work.
4. If the blocker is fairness saturation, reduce competing pressure or add
   capacity instead of bypassing scheduler ranking locally.
5. If leases are stranded after worker loss, trigger bounded recovery and
   stale-work reclamation instead of manual database edits.

## Exit Criteria

- blocked work returns to expected baseline
- canonical blocked reason stops climbing
- new leases are being issued
- no manual compatibility or fallback path was introduced
