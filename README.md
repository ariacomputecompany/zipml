# zipml

`zipml` is a sibling project to Mesh/`zip` for distributed post-training,
supervised fine-tuning, and reinforcement learning over heterogeneous devices.

It is not a direct extension of the Mesh inference runtime. The goal is to
reuse as much of Mesh's production architecture as possible while replacing the
inference-native execution semantics with training-native ones.

## Thesis

Mesh already proves a number of hard production properties:

- capability-aware worker registration
- explicit provider contracts across `cpu`, `metal`, and `cuda`
- control-plane-owned planning and scheduling
- direct tensor/data transport between workers
- bounded runtime governance and backpressure
- checkpointing, recovery, and failover discipline
- rich operator telemetry and durable state

Those are valuable far beyond inference.

What does not transfer cleanly is the hot-path execution model:

- prefill/decode segmentation
- decode cohorts and lease ownership
- KV mobility as the central state problem
- token-by-token serving microbatching

`zipml` therefore reuses the Mesh product shell and systems discipline, but
ships a new runtime core for:

- SFT and instruction tuning
- adapter tuning (`LoRA`, `QLoRA`, low-rank variants)
- preference optimization (`DPO`, `ORPO`, online DPO)
- RLHF and RLVR pipelines
- asynchronous and hybrid RL with distributed rollouts
- eventually, broader pretraining and curriculum workloads

## Why This Exists

Mainstream distributed training systems assume:

- fast interconnects
- fairly homogeneous hardware
- relatively static cluster membership
- centrally coordinated synchronous steps

That is the right answer for many datacenter workloads, but it is not a perfect
fit for the Mesh world:

- mixed Apple Silicon, NVIDIA, and CPU workers
- local-network and edge-heavy topologies
- variable availability
- uneven memory and throughput
- an operator experience built around pooling many imperfect machines

`zipml` aims to answer a different question:

> How much of modern post-training and training can be decomposed across a
> heterogeneous Mesh-style device pool without losing production rigor?

## Design Principles

### 1. Mesh First

Adopt the strongest existing Mesh contracts before inventing new ones:

- device identity and worker lifecycle
- pool and network membership
- provider capability reporting
- planner and scheduler separation
- durable control-plane state
- structured recovery and telemetry

### 2. Sibling Runtime, Not Feature Creep

Inference and training optimize for different bottlenecks. `zipml` is a sibling
runtime with its own execution model, not a pile of training branches hidden
inside `zip`.

### 3. Rollouts Before Full Sync Training

The highest-confidence wedge is distributed generation and post-training:

- actor/reference/reward-model inference
- sample generation
- trajectory collection
- evaluation and verifier execution

That aligns with Mesh's strongest existing capabilities.

### 4. Adapters Before Full Weight Mutation

The first broadly practical fine-tuning modes should prefer:

- `LoRA`
- `QLoRA`
- sparse or partial-parameter updates

These reduce bandwidth, memory pressure, checkpoint size, and recovery cost.

### 5. Explicit Runtime Modes

Like Mesh, there should be one explicit runtime contract at a time:

- rollout mode
- SFT mode
- preference mode
- RL mode
- sync-train mode
- async-train mode

No silent fallback between modes.

## What We Intend To Reuse From Mesh

### Control Plane

- worker registration and heartbeat flows
- durable network / pool / device metadata
- capability inventory and provider contracts
- topology-aware planning service
- claim-time scheduling service
- observability APIs and event streams
- bounded governance and admission control

### Worker / Agent Shell

- device bootstrap and identity
- provider selection and runtime binding
- resource locking and local lifecycle management
- host-local runtime state under `~/.zipml`
- durable checkpoint interactions
- transport initialization and health reporting

### Dataplane

- dedicated tensor/data transport path
- bandwidth shaping and queue budgeting
- transport-class separation
- peer capability awareness

### Production Discipline

- explicit contracts over hidden heuristics
- failure-aware state transitions
- deterministic test and trace culture
- operator runbooks and surfaced metrics

## What We Intend To Replace

### Inference-Native Runtime Semantics

- prefill/decode phase planning
- decode queue ownership
- decode-step microbatch formation
- KV residency as primary runtime state
- token streaming as the dominant control loop

### Serving-Focused Planner Abstractions

These become training-native concepts such as:

- dataset shard placement
- rollout shard placement
- learner / actor / evaluator role assignment
- optimizer-state placement
- checkpoint and adapter ownership
- batch window and accumulation planning

## External Ideas Worth Borrowing

`zipml` should stay Mesh-shaped, but the following external systems are useful
 reference points:

- PyTorch `FSDP`:
  sharding parameters, gradients, and optimizer state; all-gather and
  reduce-scatter discipline
- DeepSpeed `ZeRO`:
  optimizer/gradient/state partitioning and offload strategies
- Megatron-LM:
  combinations of tensor, pipeline, data, context, and expert parallelism
- Hivemind:
  decentralized and unreliable-peer training patterns
- Petals:
  distributed partial-model serving and flexible fine-tuning surfaces
- OpenRLHF:
  disaggregated rollout + learner architecture for modern RLHF
- TRL:
  practical post-training workloads and trainer taxonomy
- Unsloth:
  aggressive consumer-GPU and low-VRAM fine-tuning/RL ergonomics
- LLaMA-Factory:
  unified SFT/DPO/RLHF workflow surface and broad trainer interoperability
- PufferLib:
  vectorized, throughput-first RL runtime design and simulation discipline

## Ecosystem Position

`zipml` should not assume it must replace every trainer stack.

In many deployments, the better answer will be:

- use `zipml` for role placement, policy publication, replay, transport,
  checkpoint lineage, and distributed job coordination
- use trainer ecosystems like `TRL`, `OpenRLHF`, `Unsloth`, or
  `LLaMA-Factory` inside selected learner or actor roles where that is the
  fastest path to broad model support

That keeps `zipml` focused on the production distributed-systems problem while
 still interoperating with the training stacks people already use.

## Runtime Families

### 1. Rollout Runtime

Primary goal:

- maximize distributed sample generation throughput

Candidate roles:

- actor
- reference
- reward model
- verifier / judge
- environment executor
- replay / trace writer

Best fit for current Mesh strengths:

- yes

### 2. SFT Runtime

Primary goal:

- efficient supervised fine-tuning over pooled devices

Initial emphasis:

- adapter training
- colocated micro-pods
- periodic checkpoint aggregation

Best fit for current Mesh strengths:

- moderate

### 3. Preference Runtime

Primary goal:

- DPO / ORPO / online preference optimization

Likely shape:

- dataset and batch orchestration
- optional rollout coupling
- learner-heavy central or semi-central update path

Best fit for current Mesh strengths:

- strong

### 4. RL Runtime

Primary goal:

- actor/learner separation with distributed experience collection

Likely shape:

- many rollout workers
- few learner workers
- explicit versioned policy distribution
- trace-aware recovery

Best fit for current Mesh strengths:

- very strong

### 5. Full Sync Training Runtime

Primary goal:

- tightly synchronized gradient-based training across devices

Reality:

- highest complexity
- weakest fit for heterogeneous edge pools
- should arrive much later, if at all

## Initial Product Direction

The first real product should probably be:

> A Mesh-native distributed post-training platform that uses pooled devices for
> rollout generation, reward/verifier passes, evaluation, and adapter-based
> fine-tuning.

That gives us:

- immediate leverage from the current inference substrate
- a credible path into RLHF / RLVR
- practical support for small and mid-sized labs
- interop with the existing SFT/DPO/RL trainer ecosystem
- a differentiated edge/local-network story

without overcommitting to full edge-native ZeRO/Megatron on day one.

## Repository Layout

This repo is docs-first, with the long-form project documentation consolidated
under `docs/`.

- `README.md`
  product and architectural overview
- `docs/README.md`
  documentation index and navigation hub
- `docs/reference/specification.md`
  detailed system contract and phased design
- `docs/architecture/`
  component maps and Mesh alignment notes
- `docs/governance/`
  shared-contract ownership and freeze policies
- `docs/operations/`
  verification program and operator-facing procedures
- `docs/rfcs/`
  durable architectural decisions
- `docs/runbooks/`
  production response guides
- `crates/`
  runtime, control-plane, and shared implementation

## Current Status

Status as of July 1, 2026:

- architecture and scope definition only
- no runtime code yet
- adoption plan anchored to Mesh production contracts

## Read Next

See [docs/README.md](/Users/deepsaint/Desktop/zipml/docs/README.md) for the
full documentation map, then start with
[docs/reference/specification.md](/Users/deepsaint/Desktop/zipml/docs/reference/specification.md)
for:

- adoption boundaries from Mesh
- runtime design for SFT / training / RL
- control-plane and scheduler design
- data, checkpoint, and recovery contracts
- phased implementation plan
