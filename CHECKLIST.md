# zipml Checklist

- Implement rollout-engine execution for `pause_generation`, `continue_generation`, `release_memory`, `resume_memory`, and idle-handoff semantics so the new contracts are enforced by the real runtime rather than only carried in shared state.
- Implement distributed weight refit orchestration across rollout workers, including real `from_disk`, `from_tensor`, and `from_distributed` update paths, cache invalidation, abort handling, and refit step publication.
- Populate checkpoint parallelism layout and restore-compatibility metadata from real SFT, RL, and preference training topologies instead of the current `None` placeholders.
- Wire rollout-engine memory-region state, active weight version, refit progress, and paused or resumed request counts through live coordinator and operator status responses everywhere they are surfaced.
- Implement deterministic rollout-versus-learner parity enforcement and mitigation in the actual rollout pipeline, including measured drift checks and reject-or-recycle behavior on divergence.
- Implement routing-provenance persistence beyond default placeholders so MoE or routed rollout paths store durable router decision artifacts and can be replayed or audited end to end.
- Add full rollback and recovery behavior for failed refits, including partial fanout failure handling, safe resumption, and checkpoint or replay continuity guarantees.
- Add production verification coverage for refit failure and rollback, paused-generation recovery, routing-provenance integrity, stale-replay correction under load, partial-rollout recycling, and checkpoint resume across changed parallelism layouts.
- Add security and audit enforcement for refit endpoints, distributed update groups, routing-provenance artifacts, and forced rollout interruption operations.

## Deferred

- Pluggable trainer and rollout backends are not immediate work, but the current contracts should stay backend-agnostic enough not to block them later.
- CUDA-specific fast paths such as NCCL, RDMA, or CUDA IPC weight sync should remain provider-gated follow-on work rather than present architectural assumptions.
- Speculative RL and online draft-model acceleration remain lower priority than parity, refit, replay, checkpoint, and rollout-control completion.
