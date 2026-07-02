# zipml Production Checklist

This document is the full production checklist for building `zipml` correctly
 from the core.

This checklist assumes:

- one shared codebase
- many engineers working in parallel
- the shared contract and persistence foundation already exists and should be
  treated as baseline, not re-litigated in feature work
- no backwards compatibility obligations
- no sample, mock, synthetic, placeholder, demo-only, or false execution logic
- no “temporary” runtime paths that stay in production by accident
- no silent fallback between incompatible runtime modes

Every workstream below is intended to land production architecture, not a toy
 version that will need to be replaced later.

## Global Rules

- Build one explicit production path per subsystem.
- Delete fake or deprecated paths instead of keeping compatibility shims alive.
- Prefer durable state machines over implicit in-memory behavior.
- Every runtime mode must have explicit admission, planning, scheduling,
  execution, checkpoint, and recovery contracts.
- Every major subsystem must surface operator-visible metrics and blocked
  reasons.
- Every major subsystem must have deterministic tests, real trace capture, and
  recovery validation.
- No engineer should modify another engineer's core contract without an explicit
  interface review.
- Shared types and interfaces must be stabilized before downstream feature work
  starts consuming them broadly.
- If two implementations conflict, stop and resolve the boundary instead of
  papering over it with compatibility code.

## Definition Of Done

Production is not complete until all of the following are true:

- there is exactly one real runtime path for each supported workload family
- every supported workload has explicit planner and scheduler semantics
- provider support is explicit and validated
- transport has bounded backpressure and operator visibility
- checkpoints and recovery are durable, bounded, and tested
- no mock execution path exists in the main runtime
- end-to-end traces exist for rollout, SFT, preference optimization, and RL
- failure handling has been tested under real role loss and restart conditions
- no subsystem depends on undocumented tribal knowledge to operate safely

## Engineer 5: Artifact And Checkpoint Lead

Own artifact lineage, checkpoint formats, optimizer-state shards, adapter
 exports, replay artifacts, and restore flows. This engineer must ensure that
 every checkpoint is explicit, versioned, resumable, and safe under partial
 failure. No ad hoc file dumps. No unnamed artifacts. No “best effort” restore
 semantics. Coordinate tightly with the control plane, learner runtime, and
 recovery lead, but own the artifact contract. Deliver the complete production
 checkpointing and lineage system.

Checklist:

- wire actual resumable upload/download executors against the transfer session state
- enforce integrity validation and checksum rules during upload, download, and restore
- wire tier promotion, demotion, and fallback behavior across hot / warm / cold checkpoint stores
- wire restore executors for actor, learner, verifier, and evaluator roles against the durable restore state
- implement retention policy enforcement
- wire artifact cleanup and stale lineage cleanup execution against retention and lineage state
- add tests for corruption, partial upload, interrupted restore, and tier
  fallback

Boundary:

- this engineer owns artifact formats and restore semantics, not scheduler
  policy or trainer algorithm logic

## Engineer 9: RL Runtime Lead

Own the learner side of RLHF / RLVR / verifier-driven learning. Build policy
 update loops, actor/learner separation, replay consumption, learner version
 publication, and off-policy or async safety rules. Coordinate tightly with the
 rollout runtime lead and checkpoint lead, but keep the update loop explicit and
 production-safe. No hidden assumptions about synchronized samples. Deliver the
 full RL production runtime without fake algorithm stubs.

Checklist:

- enforce actor/learner version skew accounting in runtime admission and rollout coordination
- add end-to-end runtime tests for version skew, off-policy lag, actor loss, and restart

Boundary:

- this engineer owns RL learner execution, not rollout serving or environment
  vectorization internals

## Engineer 10: Environment And Simulation Lead

Own environment execution interfaces and simulation surfaces for RL workloads.
 This includes vectorized environment workers, remote environment roles,
 simulator packaging, and reward/verifier environment integration. PufferLib can
 inform throughput and vectorization design, but this engineer must produce
 `zipml`-native contracts rather than copy a single-process RL library shape.
 Deliver the production environment layer with explicit transport and recovery
 rules.

Checklist:

- implement local and remote environment worker modes
- add host-backed runtime tests for large fanout, vectorized throughput, and
  environment crash handling

Boundary:

- this engineer owns environment execution, not policy learning or checkpoint
  lineage

## Engineer 13: Recovery And Failover Lead

Own runtime recovery and failover semantics across all workload families. Define
 restart behavior, stale work cleanup, partial replay continuation, learner
 resume boundaries, and checkpoint fallback rules. Every recovery action must be
 explicit, durable, bounded, and operator-visible. No “just retry” logic with
 hidden loops. Deliver production recovery behavior with tests for every major
 role loss.

Checklist:

- wire learner loss handling into the live trainer/runtime control path
- wire environment worker loss handling into the live environment/runtime control path
- wire checkpoint writer loss handling into the live artifact/runtime control path
- wire stale work reclamation and reassignment into scheduler execution paths
- add role-loss end-to-end tests for learner, environment worker, and checkpoint writer loss across live runtime paths

Boundary:

- this engineer owns failover semantics, not planner topology formation or
  transport internals

## Engineer 14: Dataset And Replay Lead

Own dataset ingestion, dataset shard lifecycle, replay stores, trace indexing,
 and requeue semantics. This engineer must make data flow durable and explicit,
 not an afterthought hidden behind local trainer code. Build the production data
 path for SFT, preference optimization, and RL replay. Deliver the full durable
 dataset and replay subsystem.

Checklist:

- implement dataset shard assignment and lease/ownership semantics
- implement replay ingestion and indexing
- implement shard requeue after worker loss
- add runtime and control-plane tests for lease ownership, partial consumption,
  duplication, and replay corruption

Boundary:

- this engineer owns data lifecycle, not policy update algorithms or checkpoint
  lineage

## Engineer 15: Security And Policy Lead

Own trust boundaries, peer policy, role permissioning, artifact access rules,
 and unsafe runtime rejection. The system will be coordinating model weights,
 adapters, traces, datasets, and potentially public or semi-public roles, so
 security must be explicit from the start. Deliver the production security and
 policy layer with no “open by default” shortcuts hidden in the codebase.

Checklist:

- wire role permission and capability verification into real runtime admission paths
- enforce artifact access policy in control plane and runtime data paths
- enforce replay and dataset access controls in control plane and runtime data paths
- enforce peer allow/block policy surfaces in live connectivity decisions
- wire audit logging for sensitive actions into real control-plane and runtime flows
- add integration tests for unauthorized role claims, artifact access, and
  dataset/replay access denial through live enforcement paths

Boundary:

- this engineer owns trust and policy enforcement, not scheduler ranking or UI

## Cross-Team Sequencing Constraints

- Artifact, Recovery, and Dataset/Replay work must stay aligned so lineage,
  restore, and replay semantics do not drift apart.
- RL and Environment work may proceed in parallel, but they must converge on
  one shared recovery and data-flow contract before being called
  production-ready.
- Security review must happen inside every remaining subsystem, not as a final
  cleanup phase.

## Shared Review Gates

No subsystem may merge as “production-complete” until:

- interface review is signed off
- observability hooks are present
- recovery semantics are documented
- deterministic tests exist
- host-backed end-to-end validation exists where feasible
- no placeholder or fallback path remains

## Final Production Exit Checklist

- architecture docs are current and match implementation
- no sample execution path exists in runtime code
- all workload families have explicit runtime contracts
- all provider restrictions are enforced
- all planner and scheduler blocked reasons are surfaced
- artifact lineage and checkpoint restore are validated
- rollout, SFT, preference, and RL traces can be recorded and replayed
- role-loss recovery is green across critical paths
- operational runbooks exist for scheduler stalls, replay pressure, checkpoint
  pressure, provider rejection, and recovery churn
- release gates enforce the real production path only

If any item above is false, the system is not production-ready.
