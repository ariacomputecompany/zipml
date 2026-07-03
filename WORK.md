## Model Runtime And Device Backends

- Replace the bespoke rollout model implementations with real supported model-family execution for decoder-only causal language models, beginning with one production family and rejecting unknown families rather than silently degrading.
- Implement a strict model runtime loader that materializes policy, reference, reward, and verifier runtimes from real model config, tokenizer, and safetensors assets.
- Add a canonical ZipML execution target abstraction for `cpu`, `cuda`, `rocm`, and `mps`, with Rust-side scheduling and worker-admission contracts mapped to Torch device selection in the Python worker.
- Extend worker capability reporting to include supported execution targets, supported dtypes, supported model families, generation support, training support, refit support, and checkpoint import or export support.
- Make backend selection and placement fail closed when a requested workload cannot run correctly on the target machine.
- Keep upstream PyTorch as the tensor and autograd engine for v0, then vendor and surgically internalize the required PyTorch source surface only after baseline throughput, latency, memory, and refit measurements exist.

## Asset IO And Contracts

- Standardize tokenizer, model config, safetensors weights, adapter assets, dtype policy, sequence-length limits, and backend requirements behind one strict runtime manifest contract.
- Implement asset integrity verification with revision identity, content hashes, compatibility checks, and shape validation across policy, reference, reward, and verifier bundles.
- Implement native Hugging Face import and export for base models, adapters, tokenizers, optimizer shards, merged exports, and replay bundles.
- Refuse partial, incompatible, or shape-invalid asset sets before worker startup rather than tolerating degraded execution.
- Implement resumable artifact transfer, artifact retention, artifact cleanup, and integrity verification for large model and replay assets.

## Rollout Runtime

- Replace the current custom one-sample rollout loop with real batched causal language model generation over loaded model weights.
- Implement exact per-token policy logprob capture from real forward passes and exact reference-policy logprob capture for KL anchoring.
- Implement real reward-model and verifier-model execution over generated sequences using loaded model assets rather than bespoke scorer heads.
- Implement true KV-cache ownership, cache lifecycle management, and cache invalidation on refit or activation changes.
- Implement continuous batching, decode-step scheduling, queue admission, and overlapping actor execution so rollout throughput scales under mixed prompt lengths and mixed auxiliary scoring roles.
- Implement real hot weight refresh with activation barriers, cache invalidation, routing-version alignment, and actual tensor replacement rather than metadata-only refresh semantics.
- Implement routing-aware rollout behavior when routing provenance is present, including router activation, routing replay preservation, and mismatch diagnostics.
- Preserve deterministic replay by storing the actual generation inputs, outputs, routing data, rewards, verifier outputs, and logprobs needed to reproduce execution.

## SFT Runtime

- Replace the current toy vocab-matrix SFT kernel with real sequence-model forward and backward execution on supported decoder-only model families.
- Implement packed prompt and response sequence construction, prompt masking, response-loss masking, gradient accumulation, gradient clipping, optimizer stepping, scheduler stepping, and deterministic resume against real model weights.
- Implement LoRA as the first production update mode on top of the real model runtime.
- Implement full-weight fine-tuning after the LoRA path is stable and verified.
- Add BF16-first training support for CUDA and ROCm as the primary production path, with MPS and CPU treated as constrained or development-capable targets where appropriate.
- Implement checkpoint state for optimizer, scheduler, scaler if used, adapter state, merged export state, and dataset cursor state.
- Implement merged export publication for inference-ready artifacts that correspond exactly to the trained session state.

## Preference Runtime

- Replace the current simplified preference path with real chosen and rejected forward passes against the live policy and reference model runtimes.
- Implement DPO as the first production preference algorithm on top of the real sequence-model execution path.
- Add ORPO and KTO only after DPO is stable, verified, and running through the same model and asset substrate.
- Reuse the same tokenizer, batching, checkpoint, backend-selection, and device-capability layers used by SFT so preference training does not diverge into a separate runtime shape.

## RL Runtime

- Make rollout traces with real sample bodies, rewards, verifier outputs, policy logprobs, reference logprobs, routing provenance, and token accounting the canonical source of RL learner updates.
- Remove the production dependence on synthetic replay-sample fallback once the real rollout-envelope path is complete.
- Implement one real production RL algorithm first, with GRPO or PPO as the initial supported algorithm, including advantage computation, KL control, reward normalization, minibatching, optimizer stepping, checkpointing, and policy publication.
- Implement off-policy correction from captured rollout and reference logprobs rather than proxy-only approximations.
- Ensure RL checkpoints persist optimizer state, curriculum position, replay admission position, publication state, and recovery state needed for deterministic resume.

## Worker Protocol And Process Model

- Preserve the current Rust-to-worker RPC seam and turn it into the stable production control contract for all real Python worker execution.
- Extend the worker handshake so every runtime reports supported backends, dtypes, model families, max tested context length, generation support, training support, refit support, and checkpoint import or export support.
- Version the worker protocol strictly and fail hard on contract mismatches.
- Implement worker launch, heartbeat, shutdown, restart, health reporting, and log streaming as first-class runtime behaviors rather than incidental process management.
- Keep Python out of the Rust process and continue to run trainer and rollout execution in separately supervised worker processes.

## Rust Control Plane And Scheduling

- Keep the high-hyperparallel control plane in Rust for scheduling, worker supervision, queueing, transport, persistence, placement, batching policy, checkpoint orchestration, and rollout-to-learner overlap.
- Implement backend-aware placement and admission for heterogeneous fleets so CUDA, ROCm, MPS, and CPU nodes are assigned intentionally by capability and workload type.
- Implement bounded rollout-to-learner queues, learner-drain backpressure, queue-health metrics, and starvation detection.
- Implement native placement constraints for learner, actor, reward, verifier, and environment roles across colocated and disaggregated layouts.
- Implement durable host-local runtime state under `~/.zipml` for worker identity, session recovery, queue state, checkpoint lineage, and restart-safe restoration.
- Implement crash recovery and restart-safe session restoration across worker and host boundaries.

## Checkpointing And Publication

- Standardize checkpoint directory structure and checkpoint metadata for rollout, SFT, preference, and RL runtimes.
- Persist model state, adapter state, optimizer state, scheduler state, scaler state if present, replay cursor state, dataset cursor state, and environment progress where applicable.
- Implement retention policies, cleanup policies, and resumable publication for large training artifacts.
- Implement publication gates so only verified checkpoints can become active promoted candidates.

## Agent Environment Runtime

- Build first-class environment primitives for filesystem, shell, git, patching, testing, structured tool calls, and strict JSON tasks as native training and rollout environments.
- Record every action, observation, tool output, error, and environment-state delta in a deterministic replay format.
- Implement resumable goal and task state so long-horizon agent episodes can survive interruption and be continued or scored consistently.
- Implement fault injection for tool failures, malformed outputs, partial side effects, timeouts, and interrupted tasks so the model is trained on recovery behavior rather than happy-path-only flows.
- Implement strict JSON and tool-call contract evaluators with parser-enforced failure states and repair-aware scoring.

## Data Ingestion And Curation

- Implement native ingestion of local repositories with source files, docs, tests, commit diffs, and engineering context converted into versioned training artifacts.
- Implement native ingestion of public repositories with license filtering, deduplication, language tagging, quality heuristics, and architecture labeling.
- Normalize human traces, synthetic traces, and replay traces into one shared schema used by SFT, preference, and RL.
- Implement a synthetic-teacher data pipeline that stores prompts, completions, rationales, verifier outputs, and provenance as reproducible artifacts.
- Implement hard-negative and counterexample mining for false-finish, wrong-tool, brittle-recovery, and schema-break cases.
- Implement deterministic dataset versioning, lineage tracking, and replayable sampling curricula.

## Evaluation And Trust

- Implement exact schema evaluators for strict JSON, tool-call envelopes, and pure-JSON-only modes.
- Implement coding and math task evaluators that combine parser checks, test execution, verifier rules, diff inspection, and final-state assertions.
- Implement false-finish detection and explicit penalties so persuasive but incomplete runs are scored as failures.
- Implement tool-selection and recovery scoring that measures correct tool choice, sane retry behavior, proper escalation, and graceful handling of failure.
- Implement long-horizon agent benchmarks with interruption recovery, stalled-progress detection, and stable termination criteria.
- Implement teacher-disagreement and verifier-disagreement analysis for synthetic corpora so generated labels are challengeable rather than blindly trusted.
- Implement checkpoint promotion gates that require passing evaluation bundles before publication.

## Observability And Operator Surface

- Extend the CLI and operator tooling to launch, inspect, pause, resume, debug, and audit real rollout, SFT, preference, RL, and agent-environment jobs.
- Add experiment tracking for train and eval metrics, reward distributions, tool-use failure classes, queue health, checkpoint lineage, and environment failure rates.
- Add trace inspection tooling for rollout traces, learner updates, preference windows, RL updates, and agent episodes.
- Add operator diagnostics and runbooks for trainer stalls, rollout backlog, verifier bottlenecks, checkpoint pressure, asset mismatches, and replay corruption.

## Verification And Hardening

- Add Fozzy-backed end-to-end scenarios for real rollout generation, real SFT training, real preference training, real RL learning, and real agent-environment tasks.
- Add deterministic trace replay for rollout and agent episodes as a required verification path.
- Add host-backed tests where feasible so the runtime is exercised against real process, filesystem, and transport behavior.
- Add soak tests for long-running rollout and learner overlap, weight refresh, checkpoint publication, and recovery behavior.
- Add node-scaling efficiency tests for multi-node rollout and learner throughput so added machines yield measured gains rather than coordination collapse.
- Add crash, restart, and failover drills across worker and host boundaries.

## Deferred Until After First Baseline

- After real rollout, real SFT, and one real RL path are running against upstream PyTorch with measured baselines, vendor the required PyTorch source surface into the repo and perform targeted surgery against measured hot paths only.
- Keep future pluggable backend expansion possible at the contract level, but do not widen the runtime seam beyond the immediate `cpu`, `cuda`, `rocm`, and `mps` execution targets right now.
