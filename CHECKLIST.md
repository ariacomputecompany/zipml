## Deferred

- Pluggable trainer and rollout backends are not immediate work, but the current contracts should stay backend-agnostic enough not to block them later.
- CUDA-specific fast paths such as NCCL, RDMA, or CUDA IPC weight sync should remain provider-gated follow-on work rather than present architectural assumptions.
- Speculative RL and online draft-model acceleration remain lower priority than parity, refit, replay, checkpoint, and rollout-control completion.
