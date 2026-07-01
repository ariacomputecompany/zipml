# zipml Production Checklist

This document is the full production checklist for building `zipml` correctly
 from the core.

This checklist assumes:

- one shared codebase
- many engineers working in parallel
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

## Engineer 1: Architecture Lead

Own the top-level system architecture, repo structure, shared contracts, and
 interface governance. Define the canonical subsystem map, the shared type
 system, the runtime mode boundaries, and the rules for when `zipml` hosts a
 local trainer backend versus when it owns the loop directly. Approve every
 cross-cutting interface before downstream teams lock it in. Do not implement
 local-only shortcuts for any team. Coordinate with all engineers but do not
 absorb ownership of their subsystems. Deliver the architecture RFC set,
 component tree, shared API contracts, state machine definitions, and the
 “single production path only” policy enforcement.

Checklist:

- define repo layout and package boundaries
- define canonical runtime families and supported workload matrix
- define shared object model:
  `TrainingJob`, `RoleAssignment`, `DatasetShard`, `RolloutShard`,
  `BatchWindow`, `OptimizerStateShard`, `ModelVersion`, `AdapterVersion`,
  `CheckpointRecord`, `ReplayTrace`, `EvaluationResult`
- define hard non-goals and rejected architectures
- define interface review process for shared contracts
- define rules for interop with `TRL`, `OpenRLHF`, `Unsloth`, and
  `LLaMA-Factory`
- define “remove, do not deprecate” compatibility policy

Boundary:

- this engineer does not own planner logic, scheduler ranking, local training
  kernels, transport internals, or UI implementation

## Engineer 2: Control Plane Lead

Own the durable control plane end to end. Build the authoritative APIs, durable
 tables, migrations, role registration flows, policy publication surfaces,
 checkpoint lineage storage, and status/event APIs. Make every important state
 transition durable and observable. Work with the planner and scheduler leads
 through stable interfaces only. Do not embed planning heuristics or transport
 behavior into control-plane persistence code. Deliver the canonical control
 plane as a production service with no fake state or frontend-only assumptions.

Checklist:

- define durable schema for all primary state objects
- implement migrations with no placeholder columns
- implement worker registration and heartbeat for `zipml` roles
- implement job submission API for all workload classes
- implement model / adapter / reward / policy version publication APIs
- implement replay trace registration and lookup APIs
- implement checkpoint lineage, custody, retention, and lookup APIs
- implement status endpoints for job, role, pool, scheduler, planner, and
  recovery state
- implement structured event history for all major state transitions
- implement explicit rejection reasons and error surfaces

Boundary:

- this engineer owns storage and APIs, not planning policy, scheduler ranking,
  or local execution loops

## Engineer 3: Planner Lead

Own the authoritative planning service. Convert workload requests plus topology,
 provider capability, artifact metadata, and governance policy into explicit
 execution plans. Plans must include roles, islands, shard assignments,
 checkpoint custody, sync strategy, and recovery strategy. Reject impossible
 workloads instead of producing soft-invalid plans. Do not leak scheduler
 heuristics into planner logic. Deliver one production planner with explicit
 workload-aware planning and zero serving-era inference assumptions.

Checklist:

- define planner inputs and outputs for each workload family
- implement capability-aware role grouping
- implement provider-compatible execution island formation
- implement dataset shard and rollout shard placement
- implement learner/actor/verifier/reference assignment planning
- implement optimizer-state placement planning
- implement checkpoint custody and locality planning
- implement sync vs async runtime planning rules
- implement topology-aware restrictions for sync training
- implement explicit invalid-plan rejection paths
- add planner validation tests across mixed-provider and mixed-capacity pools

Boundary:

- this engineer owns plan construction only, not claim-time scheduling or local
  runtime execution

## Engineer 4: Scheduler Lead

Own claim-time and runtime-time scheduling. Build the queues, blocked reasons,
 fairness rules, ranking logic, reconciliation loops, lease or ownership
 semantics where appropriate, and recovery-triggered requeue behavior. The
 scheduler must be role-aware, version-aware, and workload-aware. It must not
 inherit inference-native decode concepts. Do not alter planner contracts
 locally to make scheduling easier; escalate interface issues instead. Deliver a
 production scheduler with observable reasons for every idle, blocked, or
 rejected unit of work.

Checklist:

- define queue model for rollout, learner, verifier, evaluation, and checkpoint
  work
- define explicit blocked reasons per workload
- implement fairness policy per submitter, pool, workload class, and model
- implement scheduler snapshots and ranking pipeline
- implement role-aware claim logic
- implement stale-version and stale-policy handling
- implement requeue behavior after worker loss or restart
- implement scheduler reconciliation loop
- implement scheduler event log and telemetry
- implement tests for starvation, fairness, topology churn, and recovery

Boundary:

- this engineer owns scheduling, not storage schema ownership, planner outputs,
  or local training code

## Engineer 5: Artifact And Checkpoint Lead

Own artifact lineage, checkpoint formats, optimizer-state shards, adapter
 exports, replay artifacts, and restore flows. This engineer must ensure that
 every checkpoint is explicit, versioned, resumable, and safe under partial
 failure. No ad hoc file dumps. No unnamed artifacts. No “best effort” restore
 semantics. Coordinate tightly with the control plane, learner runtime, and
 recovery lead, but own the artifact contract. Deliver the complete production
 checkpointing and lineage system.

Checklist:

- define artifact manifest format
- define model, adapter, reward model, and merged export versioning
- define optimizer-state shard format
- define replay trace artifact format
- implement resumable upload/download
- implement integrity validation and checksum rules
- implement hot / warm / cold checkpoint tiers
- implement restore flows for actor, learner, verifier, and evaluator roles
- implement retention policy enforcement
- implement artifact cleanup and stale lineage cleanup
- add tests for corruption, partial upload, interrupted restore, and tier
  fallback

Boundary:

- this engineer owns artifact formats and restore semantics, not scheduler
  policy or trainer algorithm logic

## Engineer 6: Rollout Runtime Lead

Own the rollout runtime: actor serving, policy version sync, rollout shard
 execution, trace creation, reward/verifier hookups, and throughput-oriented
 distributed sample collection. Reuse Mesh-style transport and serving
 discipline where it helps, but do not import prefill/decode semantics. Keep
 the rollout runtime explicitly versioned and recovery-aware. Deliver the
 production rollout path first, because it is the strongest product wedge and
 the best fit for existing Mesh architecture.

Checklist:

- implement actor runtime lifecycle
- implement policy publication subscription and activation
- implement rollout shard execution
- implement trace emission with version provenance
- implement reward model and verifier call surfaces
- implement rollout batching and throughput telemetry
- implement actor role recovery and replay continuation rules
- implement stale-policy detection
- implement evaluation-only actor mode
- add end-to-end tests for rollout throughput, actor loss, verifier slowness,
  and version skew

Boundary:

- this engineer owns rollout execution, not learner update internals or dataset
  ingestion for SFT

## Engineer 7: SFT Runtime Lead

Own supervised fine-tuning execution, with strong emphasis on adapter-first
 modes. Build the learner runtime, dataset shard ingestion, microbatch windows,
 accumulation logic, adapter checkpointing, and merged export paths. Interop
 with `Unsloth`, `TRL`, or `LLaMA-Factory` is allowed if wrapped behind stable
 `zipml` runtime contracts, but no trainer-specific assumptions should leak into
 the system boundary. Deliver a production SFT runtime with no notebook-era
 shortcuts.

Checklist:

- implement learner runtime lifecycle for `sft` and `adapter_sft`
- implement dataset shard assignment consumption
- implement batch window and accumulation handling
- implement adapter-first update path
- implement optional full-weight fine-tune path for restricted pods
- implement learner checkpoint cadence and resume
- implement export and merged-model publication flow
- implement local trainer backend adapter interface
- implement tests for resume, accumulation correctness, dataset requeue, and
  learner restart

Boundary:

- this engineer owns SFT execution, not reward modeling or PPO-style RL loops

## Engineer 8: Preference Optimization Lead

Own `dpo`, `orpo`, `online_dpo`, and closely related preference runtime modes.
 Build batch-window semantics, policy/reference version binding, preference
 shard ingestion, and learner execution for these methods. Ensure the runtime is
 distinct from both generic SFT and full RL. Do not let these paths devolve
 into hand-wavy “just run trainer X” logic. Deliver the production preference
 runtime with explicit contracts and recoverability.

Checklist:

- define preference workload contracts
- implement policy/reference version binding
- implement preference shard ingestion and deterministic window formation
- implement learner execution for offline and online preference modes
- implement checkpoint and restore semantics for preference learners
- implement evaluation and metric reporting for preference runs
- add tests for stale reference version, online batch skew, and restart safety

Boundary:

- this engineer owns preference runtimes only, not rollout generation or reward
  model training

## Engineer 9: RL Runtime Lead

Own the learner side of RLHF / RLVR / verifier-driven learning. Build policy
 update loops, actor/learner separation, replay consumption, learner version
 publication, and off-policy or async safety rules. Coordinate tightly with the
 rollout runtime lead and checkpoint lead, but keep the update loop explicit and
 production-safe. No hidden assumptions about synchronized samples. Deliver the
 full RL production runtime without fake algorithm stubs.

Checklist:

- define `rl_learn` workload contract
- implement replay ingestion and filtering
- implement learner update lifecycle
- implement policy version publication after learner commits
- implement actor/learner version skew accounting
- implement reward/verifier provenance binding
- implement sync, async, and hybrid learner policies where supported
- implement recovery after learner interruption mid-update
- implement tests for version skew, off-policy lag, actor loss, and restart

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

- define environment role contract
- define vectorized environment execution interface
- implement local and remote environment worker modes
- implement observation/action trace binding
- implement environment reset, failure, and resume rules
- implement simulation throughput telemetry
- implement tests for large fanout, vectorized throughput, and environment crash
  handling

Boundary:

- this engineer owns environment execution, not policy learning or checkpoint
  lineage

## Engineer 11: Provider And Local Runtime Lead

Own the provider abstraction and local execution runtime across `cpu`, `metal`,
 and `cuda`. Define what workload classes are valid on which providers, how
 memory accounting works, how low-precision modes are validated, and how local
 kernels or trainer backends attach safely. No silent fallback. No “best effort”
 provider coercion. Deliver a production provider contract model for `zipml`
 similar in rigor to Mesh.

Checklist:

- define provider capability matrix by workload class
- implement explicit provider binding at runtime startup
- implement local memory accounting for learner and actor roles
- implement precision mode validation
- implement low-VRAM policy surfaces
- implement role-provider compatibility validation
- implement tests across `cpu`, `metal`, and `cuda` where supported
- implement operator-visible provider metrics and rejection reasons

Boundary:

- this engineer owns local runtime/provider contracts, not distributed planning
  or scheduling policy

## Engineer 12: Transport Lead

Own all transport internals: tensor path, artifact path, replay path, control
 traffic classes, queue budgets, bandwidth shaping, and transport metrics. This
 engineer must preserve the dedicated Mesh-style production dataplane discipline
 while adapting the traffic classes to training and rollout workloads. No
 unbounded queues. No transport ambiguity between critical and bulk flows.
 Deliver a production dataplane with explicit traffic-class behavior.

Checklist:

- define transport traffic classes:
  control, rollout, model sync, checkpoint, replay, evaluation
- implement bounded ingress and egress queues
- implement bandwidth governors
- implement priority and fairness between traffic classes
- implement peer capability-aware path selection
- implement transport telemetry and drop accounting
- implement tests for congestion, starvation, and oversized payload rejection

Boundary:

- this engineer owns transport behavior, not planner role assignment or local
  learner algorithm code

## Engineer 13: Recovery And Failover Lead

Own runtime recovery and failover semantics across all workload families. Define
 restart behavior, stale work cleanup, partial replay continuation, learner
 resume boundaries, and checkpoint fallback rules. Every recovery action must be
 explicit, durable, bounded, and operator-visible. No “just retry” logic with
 hidden loops. Deliver production recovery behavior with tests for every major
 role loss.

Checklist:

- define recovery state machine by role
- implement actor loss handling
- implement verifier loss handling
- implement learner loss handling
- implement environment worker loss handling
- implement checkpoint writer loss handling
- implement stale work reclamation and reassignment
- implement bounded retry and cooldown policy
- implement recovery telemetry and timelines
- add role-loss end-to-end tests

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

- define dataset shard manifest and lifecycle
- implement dataset shard assignment and lease/ownership semantics
- implement replay ingestion and indexing
- implement replay filtering by policy/reference/reward version
- implement durable data cursor and progress tracking
- implement shard requeue after worker loss
- implement retention, cleanup, and deduplication rules
- add tests for partial consumption, duplication, and replay corruption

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

- define trust model for workers, pools, and roles
- implement role permission and capability verification
- implement artifact access policy
- implement policy publication authorization
- implement replay and dataset access controls
- implement peer allow/block policy surfaces
- implement audit logging for sensitive actions
- add tests for unauthorized role claims and artifact access

Boundary:

- this engineer owns trust and policy enforcement, not scheduler ranking or UI

## Engineer 16: Observability Lead

Own metrics, logs, traces, dashboards, blocked-reason surfacing, and runbook
 readiness. Every production subsystem must be legible to operators. This
 engineer must coordinate with every subsystem owner to ensure signals are
 emitted from the real hot paths and not reconstructed indirectly from weak
 metadata. Deliver production observability and operational docs.

Checklist:

- define canonical metrics dictionary
- implement structured event logging standards
- implement per-role and per-job telemetry
- implement version skew and replay lag metrics
- implement checkpoint and recovery metrics
- implement scheduler and planner observability
- implement provider and transport observability
- write production runbooks for all major failure classes
- add telemetry coverage checks in CI

Boundary:

- this engineer owns visibility, not business logic for planning, transport, or
  training

## Engineer 17: CLI And Operator Experience Lead

Own the operator-facing CLI, status surfaces, doctor flows, and admin workflows.
 The CLI should mirror Mesh's seriousness: explicit commands, truthful status,
 and no frontend-only fantasy state. This engineer must consume real APIs and
 real runtime signals only. Deliver the production operational interface.

Checklist:

- define `zipml` CLI command surface
- implement device, pool, role, job, checkpoint, replay, eval, and doctor
  commands
- implement rich status output for planner, scheduler, role health, and
  recovery
- implement operator-safe mutation commands
- implement CLI integration tests against live services

Boundary:

- this engineer owns operator UX, not control-plane storage or runtime
  algorithms

## Engineer 18: Test And Verification Lead

Own the full verification program. This engineer must enforce deterministic
 scenario tests, trace capture, trace replay, host-backed end-to-end tests,
 failure injection, and production readiness gates. No subsystem is “done”
 without meaningful verification. Deliver the production verification framework
 and release gates.

Checklist:

- define scenario matrix by workload family
- implement deterministic scenario test harness
- implement real trace capture and replay
- implement host-backed end-to-end tests
- implement failure injection for role loss and restart
- implement mixed-provider and mixed-capacity validation scenarios
- implement performance and soak readiness gates
- wire readiness gates into CI and release policy

Boundary:

- this engineer owns verification systems and release gates, not subsystem
  runtime logic

## Cross-Team Sequencing Constraints

- Architecture Lead must publish shared contracts before widespread subsystem
  implementation begins.
- Control Plane, Planner, Scheduler, Artifact, and Provider leads must lock core
  interfaces before downstream runtime teams depend on them.
- Rollout Runtime, SFT Runtime, Preference Runtime, RL Runtime, and Environment
  teams may proceed in parallel once shared contracts are stabilized.
- Transport and Recovery leads must review all role runtimes before those
  runtimes are considered production-ready.
- Observability and Test leads must be embedded throughout, not at the end.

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
