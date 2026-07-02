# zipml Component Tree

This document is the canonical component map for the first production build.

## Repo Layout

- `crates/shared`
  Shared wire contracts, persistence manifests, state machines, and architecture
  governance. Every cross-service type lands here first.
- `crates/control-plane`
  Durable APIs, migrations, state storage, registration, publication, lineage,
  and operator status surfaces.
- `services/planner`
  Authoritative workload planning and execution-plan construction.
- `services/scheduler`
  Claim-time ranking, fairness, blocked reasons, leases, and reconciliation.
- `services/artifacts`
  Artifact manifests, checkpoint tiering, replay packaging, and restore flows.
- `services/recovery`
  Restart, failover, regroup, and resume orchestration.
- `runtimes/rollout`
  Actor, verifier, reward, and replay-oriented execution path.
- `runtimes/sft`
  Adapter-first and supervised fine-tuning learner runtime.
- `runtimes/preference`
  DPO and online preference runtimes.
- `runtimes/rl`
  RL learner plus disaggregated actor/reward integration.
- `runtimes/sync-train`
  Tighter synchronous training inside bounded homogeneous islands.
- `crates/worker`
  Device bootstrap, heartbeat supervision, local resource locking, host-local
  runtime state under `~/.zipml`, placement, sample transport, and runtime
  launch shell.
- `tools/fozzy`
  Deterministic system testing, replay, trace verification, and CI checks.

## Ownership Rules

- Shared contracts live in `shared` only.
- Services consume shared contracts; they do not fork them.
- Runtime crates own local execution code only, not control-plane state.
- External trainer libraries may run inside runtime roles, but they never become
  the distributed system boundary.
