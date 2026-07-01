# zipml Specification

## 1. Purpose

`zipml` is a distributed machine learning runtime and control-plane system for:

- supervised fine-tuning
- adapter tuning
- preference optimization
- reinforcement learning from feedback or verifiers
- distributed rollout generation
- selected forms of broader training over heterogeneous devices

It is designed as a sibling system to Mesh/`zip`.

The intent is to preserve as much of Mesh's production architecture as possible
 while changing the execution semantics from inference-native serving to
 training-native and post-training-native workloads.

## 2. Non-Goals

At the start, `zipml` is not:

- a direct extension of decode scheduling
- a generic “run arbitrary Python everywhere” system
- a promise of datacenter-class synchronous scaling on random edge hardware
- a replacement for FSDP, ZeRO, or Megatron in tightly coupled GPU clusters
- a commitment to full-model, fully synchronous pretraining as v1

## 3. Core Positioning

### 3.1 Strong Fit

- distributed rollouts for RLHF / RLVR
- verifier-heavy or judge-heavy post-training
- adapter-based SFT on mixed hardware
- learner/actor disaggregation
- local-network and edge-heavy post-training systems

### 3.2 Moderate Fit

- small-cluster full-weight fine-tuning
- periodic-averaging training
- pod-based synchronous training inside homogeneous subgroups

### 3.3 Weakest Fit

- large-scale fully synchronous training across highly heterogeneous peers
- workloads that assume Infiniband-class transport and static cluster behavior

## 4. Adoption Map From Mesh

### 4.1 Adopt As-Is or Nearly As-Is

#### Device Identity And Lifecycle

- device initialization
- durable device identity
- heartbeat and capability reporting
- local resource locking
- explicit provider selection

#### Control Plane

- durable network and pool state
- topology inventory
- scheduler/planner separation
- claim-time work assignment
- operator status APIs
- durable event history

#### Provider Contract Model

- provider kinds: `cpu`, `metal`, `cuda`
- compatibility classes
- explicit provider validation
- no silent fallback

#### Dataplane Discipline

- dedicated high-priority transport path
- queue and bandwidth budgets
- peer capability awareness
- structured transport metrics

#### Recovery Discipline

- explicit checkpoint contracts
- bounded retries
- cooldowns
- recovery metrics
- operational runbooks

#### Governance

- admission control
- capacity classes
- bounded concurrency
- rejection accounting
- fairness surfaces

### 4.2 Adopt With Adaptation

#### Planner

Mesh planner concepts should map from:

- execution groups
- support groups
- capability islands
- transport tiers

to `zipml` concepts such as:

- learner groups
- actor groups
- verifier groups
- optimizer-state islands
- dataset ownership groups
- checkpoint custody groups

#### Scheduler

Mesh scheduler concepts should map from:

- decode readiness
- lease ownership
- cohort formation
- blocked reasons tied to prefill/transfer

to `zipml` concepts such as:

- rollout shard readiness
- learner window readiness
- batch accumulation readiness
- optimizer sync readiness
- blocked reasons tied to dataset, checkpoint, stale weights, or role mismatch

#### Checkpointing

Mesh checkpointing currently emphasizes:

- KV handoff
- recovery continuation

`zipml` should instead emphasize:

- model checkpoint lineage
- adapter checkpoints
- optimizer state checkpoints
- replay / trace checkpoints
- learner versioning
- policy publication history

### 4.3 Do Not Port Directly

- prefill/decode segmentation
- decode microbatch execution
- KV cache residency as central runtime state
- serving-session semantics
- token-step lease logic
- checkpoint handoff assumptions shaped around continuation of generation

## 5. New Primary Concepts

### 5.1 Workloads

The system should support explicit workload classes:

- `sft`
- `adapter_sft`
- `dpo`
- `online_dpo`
- `reward_model`
- `rl_rollout`
- `rl_learn`
- `evaluation`
- `sync_train`
- `async_train`

### 5.2 Roles

Roles are first-class and durable:

- `learner`
- `actor`
- `reference_model`
- `reward_model`
- `verifier`
- `environment`
- `aggregator`
- `checkpoint_store`
- `dataset_cache`

Nodes may advertise compatibility with multiple roles, but assignments stay
 explicit.

### 5.3 State Objects

Primary runtime state should include:

- `TrainingJob`
- `RoleAssignment`
- `DatasetShard`
- `RolloutShard`
- `BatchWindow`
- `OptimizerStateShard`
- `ModelVersion`
- `AdapterVersion`
- `CheckpointRecord`
- `ReplayTrace`
- `EvaluationResult`

### 5.4 Versioned Publication

Every learner-produced model artifact must be versioned:

- base model version
- adapter version
- merged export version
- reward model version
- actor-serving version

This is essential for RL where rollouts, rewards, and updates may be generated
 at different wall-clock times.

## 6. Runtime Families

## 6.1 Rollout Runtime

### Purpose

Generate trajectories, samples, judge/verifier outputs, and evaluation signals
 across many devices.

### Shape

- many actor-like workers
- optional reference model workers
- optional reward/verifier workers
- one or a few aggregation points

### Execution Contract

- publish a policy version
- assign rollout shards
- collect sample traces
- attach reward/verifier outputs
- persist replay artifacts durably

### Mesh Reuse

- strongest reuse of current inference substrate
- current `zip`-style distributed inference may remain useful underneath some
  roles

### PufferLib Influence

Borrow:

- vectorized environment thinking
- throughput-first batching
- explicit train/eval loop separation
- aggressive sample-pipeline accounting

Do not borrow blindly:

- single-process assumptions
- gym-first abstractions as the top-level system boundary

## 6.2 SFT Runtime

### Purpose

Run supervised fine-tuning with emphasis on adapters first.

### Initial Contract

- assign dataset shards
- colocate compatible workers into pods or islands
- accumulate microbatches locally
- checkpoint adapters frequently
- publish adapter versions explicitly

### Recommended v1 Bias

- `LoRA`
- `QLoRA`
- mixed-precision adapters
- optional centralized or semi-central parameter aggregation
- strong support for consumer-GPU and laptop-class fine-tuning paths

### Why

This reduces:

- bandwidth
- optimizer-state explosion
- recovery complexity
- edge hardware requirements

### Ecosystem Interop

`zipml` should be able to host or coordinate trainer stacks such as:

- `Unsloth`
- `TRL`
- `LLaMA-Factory`

The preferred model is:

- `zipml` owns distributed orchestration, role placement, policy/version
  publication, lineage, replay, checkpoint custody, and recovery
- trainer libraries may own the local learner loop inside a role when that
  accelerates support for more models or algorithms

## 6.3 Preference Runtime

### Purpose

Support DPO-like and online preference methods.

### Contract

- bind a policy version
- bind a reference version when required
- assign preference or comparison shards
- form deterministic batch windows
- checkpoint learner state and metrics

### Notes

This mode is often much easier to operationalize than PPO-style RL and should
 be treated as a first-class runtime, not an afterthought.

## 6.4 RL Runtime

### Purpose

Support distributed RLHF / RLVR / verifier-driven learning.

### Core Design

Disaggregate:

- rollout generation
- reward or verifier execution
- learner updates
- policy publication

### Suggested Topology

- actor pool
- verifier/reward pool
- learner pool
- evaluation pool

### Version Discipline

Every rollout must record:

- actor policy version
- reference model version
- reward or verifier version
- prompt shard and environment metadata
- timestamp and provenance

### OpenRLHF Influence

Borrow:

- disaggregated actor/learner architecture
- generation-heavy throughput awareness
- versioned multi-role execution

Avoid:

- making Ray-like assumptions the system boundary
- coupling the architecture to a single Python orchestrator

### Consumer-GPU Reality

Research from tools like `Unsloth` strongly suggests that low-VRAM and
consumer-GPU efficiency are not side concerns for post-training. `zipml`
therefore should bias early RL and SFT runtime design toward:

- adapter-first updates
- quantized local learners where appropriate
- low-memory rollout workers
- explicit separation of generation-heavy and update-heavy roles

## 6.5 Sync-Train Runtime

### Purpose

Support tighter synchronous training inside homogeneous clusters or sub-pools.

### Contract

- explicit pod formation
- topology-aware parameter/gradient reduction groups
- optimizer-state placement
- step barriers
- deterministic checkpoint boundaries

### Warning

This mode should initially be limited to:

- compatible provider classes
- stable membership
- bounded latency pools

It should not be treated as the universal path for arbitrary edge workers.

## 7. Parallelism Strategies

`zipml` should support multiple strategies with explicit runtime declarations.

### 7.1 Data Parallel

Use when:

- replicas fit locally
- network is moderate
- consistency matters

### 7.2 Adapter Parallel / Replica Fine-Tuning

Use when:

- base weights are frozen
- only small trainable deltas move

This is likely a key early success mode.

### 7.3 Tensor Parallel

Use when:

- models exceed single-device memory
- workers are tightly enough coupled

This may reuse ideas from `zip`, but the backward pass and optimizer step make
 it a separate implementation problem.

### 7.4 Pipeline Parallel

Use when:

- model stages map cleanly to workers
- transport is acceptable
- activation checkpointing is manageable

### 7.5 Periodic Averaging / Async Aggregation

Use when:

- workers are heterogeneous
- perfect step lock is too expensive
- edge realism matters more than strict synchronous convergence behavior

This is where Mesh-style environments may become most differentiated.

## 8. Planner Design

The planner should stay authoritative and explicit.

### Inputs

- workload type
- model family and artifact metadata
- provider compatibility
- dataset or rollout shard sizes
- memory and bandwidth envelopes
- topology and latency tiers
- governance policy

### Outputs

- role groups
- execution islands
- shard assignments
- checkpoint custody assignments
- synchronization strategy
- recovery strategy

### Planner Responsibilities

- reject impossible plans
- prefer stable islands over fragile broad spread
- bias toward adapter and rollout modes on weak hardware
- keep sync-train restricted to safe topologies

## 9. Scheduler Design

The scheduler must be role-aware and version-aware.

### Scheduler Queues

- rollout queue
- learner queue
- verifier queue
- evaluation queue
- checkpoint queue

### Blocked Reasons

Examples:

- waiting_on_dataset
- waiting_on_policy_version
- waiting_on_reference_version
- waiting_on_reward_version
- waiting_on_optimizer_state
- waiting_on_checkpoint_upload
- waiting_on_sync_group
- incompatible_provider
- insufficient_memory
- topology_unstable

### Fairness

Like Mesh, fairness should be explicit and observable:

- per submitter
- per workload class
- per model family
- per pool

## 10. Storage And Artifact Model

### Artifacts

- base model weights
- adapter weights
- optimizer state
- replay traces
- verifier outputs
- merged exports

### Requirements

- content-addressable identifiers where possible
- versioned lineage
- resumable upload/download
- partial restore support
- explicit retention policy

### Checkpoint Tiers

- hot local checkpoint
- warm pool-local checkpoint
- cold durable export

## 11. Recovery Model

Recovery must be as explicit as in Mesh, but training-native.

### Recovery Cases

- actor loss during rollout
- verifier loss during reward pass
- learner loss mid-update
- checkpoint writer loss
- stale policy publication
- partial dataset-cache loss

### Recovery Strategies

- replay and reassign unfinished rollout shard
- resume from last committed learner version
- drop speculative samples past a publication boundary
- restore adapter state without full base-model reload where possible
- demote from sync mode to async or paused mode if topology degrades

## 12. Provider Strategy

Provider support remains explicit:

- `cpu`
- `metal`
- `cuda`

### Initial Bias

- rollout and evaluation can tolerate broader heterogeneity
- learner-heavy SFT and RL updates should prefer stronger accelerators
- sync training should be limited to highly compatible islands

### Policy

No silent fallback. If a workload requires `cuda`-class behavior, the plan must
 say so and reject other nodes.

## 13. Observability

`zipml` should inherit Mesh's operator seriousness.

### Core Metrics

- queue depth by role
- samples per second
- tokens per second
- learner step time
- gradient sync time
- checkpoint bytes written/read
- policy publication latency
- stale-version rollout count
- rollout discard rate
- replay size and replay lag
- provider utilization
- blocked reason counts

### RL-Specific Metrics

- reward model latency
- verifier latency
- rollout horizon completion rate
- actor/learner version skew
- off-policy lag windows

### SFT-Specific Metrics

- examples/sec
- tokens/sec
- accumulation depth
- optimizer step duration
- checkpoint interval health

## 14. API Surface

Planned high-level commands should mirror Mesh's explicitness.

Examples:

- `zipml device`
- `zipml pool`
- `zipml role`
- `zipml job submit`
- `zipml job status`
- `zipml model publish`
- `zipml checkpoint`
- `zipml replay`
- `zipml eval`
- `zipml doctor`

## 15. Testing Strategy

The Mesh testing culture should carry over directly.

### Required

- deterministic scenario tests
- real trace capture and replay
- host-backed end-to-end tests where feasible
- role-loss and recovery coverage
- mixed-provider coverage

### Workload Scenarios

- rollout-only job
- verifier-coupled rollout
- adapter SFT job
- DPO job
- learner restart during RL
- actor version skew handling
- checkpoint corruption and restore

## 16. Recommended Phasing

### Phase 0: Docs And Contracts

- establish repo
- define runtime families
- define adoption boundaries from Mesh

### Phase 1: Rollout Mesh

- distributed actor scheduling
- policy publication
- replay persistence
- reward/verifier integration

### Phase 2: Adapter SFT

- dataset sharding
- learner pods
- adapter checkpoints
- merged export flow
- interop path for `Unsloth` / `TRL` / `LLaMA-Factory` learner backends

### Phase 3: Preference Optimization

- DPO / ORPO / online DPO
- reference version binding
- deterministic batch windows

### Phase 4: RLHF / RLVR

- actor/learner disaggregation
- reward and verifier pools
- async and hybrid execution

### Phase 5: Restricted Sync Training

- homogeneous subgroup formation
- explicit sync-train pods
- gradient and optimizer-state coordination

## 17. Immediate Build Recommendation

If we optimize for the strongest path from the current Mesh system, the first
 build should be:

1. A control-plane and runtime for distributed rollouts.
2. A versioned policy publication system.
3. A replay and verifier pipeline.
4. Adapter-based SFT and preference optimization on top.

That path maximizes reuse, minimizes fantasy, and still gives `zipml` a very
 real wedge into modern post-training systems.

## 18. Summary

`zipml` should inherit Mesh's:

- explicit contracts
- planner/scheduler split
- provider model
- transport discipline
- governance
- recovery rigor
- observability

But it must replace Mesh's serving-native runtime with a new execution core
 built around:

- roles
- versions
- shards
- batch windows
- checkpoints
- replay traces
- learner/actor separation

That is the right boundary if we want to adopt as much existing production
 architecture as possible without pretending inference and training are the same
 systems problem.
