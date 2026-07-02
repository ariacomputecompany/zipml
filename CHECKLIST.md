# zipml Checklist

- Add rollout engine control contracts for `pause_generation`, `continue_generation`, `release_memory`, `resume_memory`, and explicit engine-idle handoff semantics.
- Add rollout weight refit contracts for `from_disk`, `from_tensor`, and `from_distributed` update paths with version labels, cache-flush policy, abort policy, and step bookkeeping.
- Extend replay trace schemas to capture rollout engine identity, backend version, precision recipe, determinism mode, and training-inference parity metadata.
- Extend replay trace schemas to support MoE routing provenance, including router decision payload references or durable routing artifact handles.
- Add policy-alignment contracts for acceptable logprob drift, deterministic-inference requirements, and explicit reject-or-mitigate behavior when rollout and learner numerics diverge.
- Add async and hybrid RL correction policies for stale replay, including bounded importance weighting and explicit sample-admission behavior beyond pure hard rejection.
- Extend checkpoint records and artifact manifests with distributed training layout metadata for tensor, pipeline, context, expert, and data parallel shapes.
- Add checkpoint restore compatibility metadata so a saved checkpoint can declare what reshaping and parallel-layout migration is valid at resume time.
- Add rollout partial-progress and postponed-generation contracts so half-finished trajectories can be paused, resumed, reassigned, or recycled without provenance loss.
- Add explicit rollout engine memory-state tracking so `kv_cache`, weights, and other heavy runtime regions can be governed as first-class operational state.
- Add scheduler and planner inputs for rollout/training co-location versus disaggregation preferences, including memory-pressure-aware handoff planning.
- Add long-tail mitigation contracts for multi-turn RL rollouts, including oversubscription policy, recycle policy, and fairness accounting for stalled trajectories.
- Add richer rollout/reward routing telemetry for queue depth, tail latency, route instability, cache locality effectiveness, and policy-refit propagation lag.
- Add verification scenarios for deterministic rollout/learner parity, weight refit failure and rollback, paused-generation recovery, and routing-provenance integrity.
- Add verification scenarios for async stale-replay correction, partial-rollout recycling, and checkpoint resume under changed parallelism layout.
- Add provider capability flags for deterministic inference support, distributed weight refit support, distributed checkpoint reshape support, and routing-replay support.
- Add operator status surfaces for active weight version per rollout group, refit progress, paused requests, resumed requests, and rollout engine memory state.
- Add security and audit coverage for refit endpoints, distributed weight-update groups, routing-provenance artifacts, and forced rollout interruption actions.

## Deferred

- Pluggable trainer and rollout backends should stay out of the immediate implementation pass, but the contracts above should be written so they do not block that later.
- CUDA-specific fast paths such as NCCL/RDMA or CUDA IPC weight sync are worth supporting later behind provider-gated capabilities, not as current platform-defining assumptions.
- Speculative RL and online draft-model acceleration look useful, but they are not core-foundation work compared with parity, replay, checkpoint, and rollout-control surfaces.
