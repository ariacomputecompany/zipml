# Checkpoint Pressure Runbook

## Failure Class

`checkpoint_pressure`

## Primary Signals

- `zipml_job_checkpoint_backlog_total`
- `zipml_checkpoint_publish_total`
- `zipml_checkpoint_failures_total`
- `zipml_checkpoint_fallback_transfers_total`
- `checkpoint.publish_failed`
- `checkpoint.restore_started`

## What This Means

Checkpoint publication, restore, or transfer demand is exceeding the bounded
 checkpoint path budget. This can cascade into learner pause, recovery delay,
 and degraded scheduler throughput.

## Triage

1. Check whether backlog is caused by publish delay, restore failure, or
   fallback transfer growth.
2. Compare fallback transfer counts to preferred live handoff behavior.
3. Inspect the most recent failing checkpoint event and note the failing stage.
4. Confirm the backlog is tied to real production checkpoints, not a disabled
   retention policy or missing checkpoint owner.

## Recovery Actions

1. If publish failures dominate, inspect artifact custody and integrity before
   restarting learners.
2. If restore failures dominate, stop scheduling new dependent work on the
   affected checkpoint lineage until restore is green.
3. If fallback transfers spike, review transport and recovery pressure before
   scaling checkpoint writers.
4. Never bypass checksum or lineage validation to clear backlog faster.

## Exit Criteria

- backlog drains to normal operating levels
- successful checkpoint publication resumes
- fallback transfer rate returns to expected baseline
