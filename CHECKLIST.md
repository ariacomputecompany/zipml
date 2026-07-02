## Native Training Backends

- Standardize all real learner execution on Rust-supervised PyTorch worker processes with an explicit backend protocol over IPC or RPC; do not embed Python in the Rust process and do not rely on ad hoc script invocation.
- Standardize all Python environment creation, dependency locking, dependency installation, and trainer worker launch on `uv` only; do not support `pip`, `poetry`, `conda`, or mixed environment managers.
- Keep the high-hyperparallel performance plane in Rust: scheduling, worker supervision, queueing, transport, replay flow, checkpoint orchestration, and rollout-to-learner overlap should be optimized there so heterogeneous CPU and GPU resources stay saturated without Python becoming the control-path bottleneck.
- After the initial working demo and first real performance baseline are in hand, vendor PyTorch source into the repo and move the trainer runtime onto a ZipML-owned local torch tree so we can inspect, patch, slim, and optimize the tensor engine before locking the v1 shape.
- Once the vendored PyTorch lane exists, perform targeted surgery against measured hot paths only: remove unused general-purpose surfaces, simplify the build/runtime shape around ZipML workloads, and tune startup, memory, kernel-selection, and worker-execution behavior without widening the trainer-worker seam.
- Implement a native PyTorch SFT backend behind `LocalTrainerBackend` with tokenizer loading, prompt/response masking, packed sequence construction, gradient accumulation, mixed precision, optimizer stepping, gradient clipping, scheduler support, checkpoint save/restore, merged export publication, and deterministic resume.
- Implement native parameter-efficient training support for LoRA, QLoRA, and adapter merge/unmerge inside the SFT backend rather than delegating the hot path to an external trainer stack.
- Implement native full-weight fine-tuning support with BF16 first, then FP8 and quantization-aware follow-ons once the BF16 path is stable and verified.
- Implement a native preference-training backend for DPO, ORPO, KTO, and online preference updates so the existing preference session/planning layer drives real forward/backward passes, optimizer state, checkpointing, and evaluation rather than only window bookkeeping.
- Implement a native RL learner backend behind `RlTrainerBackend` with GRPO or PPO as the first production algorithm, including policy/value losses, KL control, reward normalization, advantage computation, minibatch iteration, optimizer state, checkpoint save/restore, and policy publication.
- Add native off-policy correction support for rollout-vs-trainer logprob mismatch, including trace-side logprob capture, correction-policy selection, replay admission logic, and metric surfacing.
- Add native optimizer and precision recipes that span SFT, preference, and RL consistently, including AdamW first and later fused optimizers, FP8, and QAT where they materially improve throughput.

## Native Rollout And Scoring

- Implement a native generation backend for actor, reference, reward, and verifier roles instead of test doubles, including model loading, tokenizer/runtime binding, exact logprob capture, batching, and deterministic replay surfaces.
- Implement native continuous batching and paged-cache style rollout scheduling so actor throughput does not collapse when sample generation, verifier passes, and tool-using agent trajectories are mixed.
- Implement native hot weight refresh for rollout workers with pause/resume safety, weight version activation barriers, routing-version alignment, and real tensor transfer instead of metadata-only refit flow.
- Implement native reward-model and verifier execution services with support for scalar rewards, structured rule-based verification, hybrid model-plus-rules scoring, and remote score attachment into the rollout trace.
- Implement native reference-policy execution for KL anchoring and preference/RL baselines rather than leaving the reference path implicit.
- Implement native MoE-aware rollout/training alignment if routing provenance is present, including router artifact activation, routing replay preservation, and mismatch diagnostics.
- Implement native async rollout queues, trainer-drain loops, and partial-rollout admission so rollout and learning can overlap safely without losing trace lineage or recovery guarantees.

## Native Agent Environment

- Build a first-class agent task environment for coding and tool use, including filesystem, shell, git, build, test, patch, and structured tool-call interactions as native environment primitives rather than ad hoc prompts.
- Add deterministic environment replay and trace recording for multi-turn agent tasks so long-horizon episodes can be reproduced exactly during debugging and regression verification.
- Add fault injection for tool failures, timeouts, malformed outputs, partial state changes, and interrupted tasks so the model can be trained and scored on recovery behavior rather than only happy paths.
- Implement task state and goal persistence across many turns, including explicit stop/continue decisions, resumable objectives, and durable environment state under checkpoint/restore.
- Implement environment wrappers for strict JSON output and tool-calling contracts, including parser-enforced failure states, repair opportunities, and refusal when the schema cannot be satisfied.
- Implement environment templates for repo-local engineering tasks, cross-repo coding tasks, algorithmic/math tasks, debugging tasks, and long-running distributed-systems tasks so the agent does not train only on one episode shape.

## Data Ingestion And Curation

- Build a native repo-ingestion pipeline for local repositories that extracts source files, docs, tests, issue context, commit diffs, and review-style edits into training-ready artifacts with versioned provenance.
- Build a native public-repo ingestion pipeline with license filtering, deduplication, quality heuristics, language tagging, and architecture/topic labeling so public code improves breadth without poisoning the personal distribution.
- Build a native trajectory-normalization pipeline that converts human and synthetic traces into a unified schema for SFT, preference, and RL, including tool observations, environment state deltas, and completion labels.
- Build a native synthetic-data generation pipeline that can orchestrate teacher models, store prompts/completions/rationales/verifier outputs, run quality filters, and emit reproducible distilled datasets without making the final training loop dependent on external trainer runtimes.
- Build native hard-negative and counterexample mining so the dataset contains false-finish cases, wrong-tool cases, brittle-recovery cases, schema-break cases, and superficially plausible but incorrect engineering outputs.
- Build dataset versioning, lineage, and replayable sampling curricula so training runs can be reproduced exactly and data improvements can be attributed cleanly.

## Evaluation, Trust, And Rewarding

- Implement native exact-schema evaluators for strict JSON, tool-call envelopes, and pure-JSON-only modes, including refusal to score malformed samples as partial success.
- Implement native task-completion evaluators for coding and math that combine parser checks, test execution, diff inspection, verifier rules, and final-state assertions.
- Implement native false-finish detection and penalties so the model is scored on actual task completion rather than persuasive-looking partial progress.
- Implement native tool-selection and recovery scoring so the model is rewarded for using the right tool, handling failure sanely, retrying correctly, and escalating only when necessary.
- Implement native long-horizon agent benchmarks with multi-turn success tracking, interruption recovery, stalled-progress detection, and stable termination criteria.
- Implement native teacher-disagreement and verifier-disagreement analysis so synthetic labels can be challenged instead of trusted blindly.
- Implement native checkpoint promotion gates that require passing evaluation bundles before a trained artifact can become the active candidate.

## Distributed Runtime And Transport

- Turn the current runtime contracts into real worker processes with launch, heartbeats, shutdown, restart, log streaming, and backend admission across learner, actor, reward, verifier, environment, dataset, and checkpoint roles.
- Implement supervision, versioning, health checks, and restart policy for external PyTorch trainer worker processes so learner roles are first-class managed workers inside the same runtime model as the Rust services.
- Implement native high-throughput sample transport for prompts, completions, rewards, verifier outputs, and replay traces with bounded queues, admission control, and backpressure tied to learner drain rate.
- Implement native dedicated weight-sync paths for rollout refresh and learner failover, starting with production-correct host/device transfer and leaving CUDA-specific zero-copy fast paths as a later provider-gated optimization.
- Implement native placement logic for colocated and disaggregated layouts across heterogeneous devices, including role-pairing constraints for learner, actor, reward, verifier, and environment groups.
- Implement native async coordination primitives for rollout-to-learner queues, replay admission, and partial-rollout recycling so throughput gains from added nodes are realized in the actual hot path.
- Implement native multi-node launch and recovery flows outside of tests, including durable runtime identity, host-local state under `~/.zipml`, and restart-safe session restoration.
- Add explicit performance gates for dispatch overhead, queue latency, learner starvation, CPU utilization, GPU utilization, and node-scaling efficiency so the Rust control plane is measured on the throughput work it is meant to own.

## Checkpointing, Artifacts, And Model IO

- Implement native Hugging Face import/export for base models, adapters, tokenizers, optimizer shards, and replay/trace artifacts so the platform can ingest strong open bases and emit reusable trained outputs.
- Implement native distributed checkpoint materialization for SFT, preference, and RL with optimizer state, scaler state, curriculum position, replay bindings, and environment progress.
- Implement native parallelism-aware checkpoint loading and conversion across supported layouts so trained artifacts survive layout changes without brittle manual conversion steps.
- Implement native artifact publishing, retention, promotion, and cleanup flows for large training outputs, including base checkpoints, adapter checkpoints, merged exports, reward models, verifier models, and replay bundles.
- Implement native artifact integrity verification and resumable transfer for all large model and replay assets used by end-to-end training.

## Observability And Operator Product

- Extend the CLI and operator surface to launch, inspect, pause, resume, and debug real SFT, preference, rollout, RL, and agent-environment jobs rather than only rendering snapshots and mutations from fixtures.
- Add native experiment tracking for train/eval metrics, environment metrics, reward distributions, tool-use failure classes, queue health, and checkpoint lineage.
- Add native trace inspection tools for agent episodes, rollout traces, preference windows, and RL updates so failures can be diagnosed without raw backend spelunking.
- Add native runbooks and operator diagnostics for trainer stalls, rollout backlog, reward-model bottlenecks, verifier drift, checkpoint pressure, and environment failure churn.

## Security, Policy, And Governance

- Extend runtime security to cover native teacher-model orchestration, dataset ingestion, synthetic data generation, environment execution, and model publication so end-to-end training remains policy-controlled.
- Add native secret and credential handling for teacher APIs, gated model downloads, and remote artifact stores without leaking credentials into traces, prompts, or checkpoints.
- Add native license and provenance tracking across local repos, public repos, synthetic traces, and exported checkpoints so curated personal training corpora remain auditable.
- Add native sandbox policy controls for agent environments, including per-task filesystem scope, network policy, command allow/deny rules, and destructive-action gating.

## Verification And Production Readiness

- Add Fozzy-backed end-to-end scenarios for real native SFT backends, real preference trainers, real RL learners, native rollout generation, and agent-environment tasks rather than contract-only or fixture-only verification.
- Add deterministic and host-backed verification for the synthetic-data pipeline, evaluator pipeline, and long-horizon environment recovery flows.
- Add soak and throughput gates for distributed rollout generation, learner drain, weight synchronization, and checkpoint publication under increasing node counts.
- Add production regression suites that specifically measure schema-break rate, wrong-tool rate, false-finish rate, recovery success rate, and long-horizon completion rate for agent-model candidates.

## Deferred

- Pluggable trainer and rollout backends are not immediate work, but the current contracts should stay backend-agnostic enough not to block them later.
- CUDA-specific fast paths such as NCCL, RDMA, or CUDA IPC weight sync should remain provider-gated follow-on work rather than present architectural assumptions.
- Speculative RL and online draft-model acceleration remain lower priority than parity, refit, replay, checkpoint, and rollout-control completion.
