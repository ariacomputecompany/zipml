# Replay Pressure Runbook

## Failure Class

`replay_pressure`

## Primary Signals

- `zipml_job_replay_lag_items`
- `replay.lag_threshold_exceeded`
- role-level replay lag fields in telemetry snapshots

## What This Means

Replay artifacts are being generated or retained faster than learners can bind
them into valid update windows. Left untreated, this causes stale-policy drift,
storage pressure, and learner starvation.

## Triage

1. Measure replay lag by job and role and identify whether the bottleneck is
   learner admission or replay indexing.
2. Confirm the affected job’s model and reference versions are still current.
3. Check whether lag is isolated to one provider island or is network-wide.
4. Review recent `replay.lag_threshold_exceeded` events for repeated trace IDs
   or device-local hotspots.

## Recovery Actions

1. If learners are healthy but lag still grows, escalate replay indexing or
   dataset cache ownership issues.
2. If lag aligns with version skew, block further learner intake until version
   publication catches up.
3. If lag is isolated to a provider island, re-evaluate planner placement and
   provider compatibility rather than draining globally.
4. Never drop replay data silently; use explicit retention or requeue actions.

## Exit Criteria

- replay lag returns to bounded steady state
- learner windows consume fresh replay traces again
- no stale-policy growth remains on the same job
