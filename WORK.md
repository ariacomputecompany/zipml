## SFT Runtime

- Replace the current toy vocab-matrix SFT kernel with real sequence-model forward and backward execution on supported decoder-only model families.
- Implement packed prompt and response sequence construction, prompt masking, response-loss masking, gradient accumulation, gradient clipping, optimizer stepping, scheduler stepping, and deterministic resume against real model weights.
- Implement LoRA as the first production update mode on top of the real model runtime.
- Implement full-weight fine-tuning after the LoRA path is stable and verified.
- Add BF16-first training support for CUDA and ROCm as the primary production path, with MPS and CPU treated as constrained or development-capable targets where appropriate.
- Implement checkpoint state for optimizer, scheduler, scaler if used, adapter state, merged export state, and dataset cursor state.
- Implement merged export publication for inference-ready artifacts that correspond exactly to the trained session state.

## Preference Runtime

- Run the new decoder-only DPO preference runtime against supported Torch hosts and close out any host-specific execution issues found under real policy/reference weights.

## RL Runtime

- Run the new decoder-only GRPO RL learner against supported Torch hosts and close out any host-specific execution issues under real rollout samples and model weights.
- Wire the rollout side to emit the learner handoff envelope directly at the runtime boundary and verify the end-to-end actor-to-learner path on real workers.

## Deferred Until After First Baseline

- Add ORPO and KTO only after the real DPO preference path is stable, verified, and baselined.
- After real rollout, real SFT, and one real RL path are running against upstream PyTorch with measured baselines, vendor the required PyTorch source surface into the repo and perform targeted surgery against measured hot paths only.
- Keep future pluggable backend expansion possible at the contract level, but do not widen the runtime seam beyond the immediate `cpu`, `cuda`, `rocm`, and `mps` execution targets right now.
