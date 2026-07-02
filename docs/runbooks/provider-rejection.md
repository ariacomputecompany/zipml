# Provider Rejection Runbook

## Failure Class

`provider_rejection`

## Primary Signals

- `zipml_provider_rejections_total`
- `zipml_provider_low_vram_rejections_total`
- `zipml_provider_runtime_bind_failures_total`
- `provider.runtime_rejected`

## What This Means

The runtime is correctly refusing an unsafe or unsupported provider placement.
This is an admission-control event and must remain explicit. No silent fallback
 to a different provider is allowed.

## Triage

1. Identify the rejection reason: capability mismatch, low VRAM, or runtime
   bind failure.
2. Confirm the rejected workload class is actually supported by the declared
   provider contract.
3. Inspect whether the planner is repeatedly targeting an incompatible provider
   island.
4. Review recent `provider.runtime_rejected` events for the same role and job.

## Recovery Actions

1. If the provider contract is wrong, fix the source capability publication.
2. If the planner is wrong, correct placement logic or constraints upstream.
3. If the runtime bind is failing, repair the local provider runtime rather than
   coercing the role onto another backend.
4. If low-VRAM policy is the issue, reduce workload pressure or move the role to
   a compatible pool with explicit rescheduling.

## Exit Criteria

- rejected placements stop recurring for the same reason
- the workload is admitted only on valid providers
- no coercion or compatibility shim was added
