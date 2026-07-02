# RFC 0005: Native Trainer Stack Compatibility Matrix

## Decision

`zipml` will maintain a single shared compatibility matrix for native trainer
 handoffs across `sft`, `preference`, `rl`, `rollout`, and checkpoint/model-IO
 surfaces.

This matrix is authoritative for:

- checkpoint resume payload expectations
- durable checkpoint publication requirements
- rollout activation inputs
- weight-refit lineage requirements
- layout-compatibility checks during restore

## Why

The trainer family is now broad enough that implicit agreements are no longer
 safe:

- SFT checkpoints carry dataset cursor state and optional merged-export intent
- preference checkpoints carry window order and policy/reference binding state
- RL checkpoints carry replay-aware learner state and explicit policy
  publication lineage
- rollout consumes promoted policy versions and hot-refit requests, not hidden
  backend-local swaps

Without one shared matrix, each runtime can evolve a slightly different notion
 of what "resume", "publish", or "activate" means.

## Canonical Rule

The shared crate owns the native trainer matrix.

- every trainer family must declare its checkpoint semantics
- every trainer family must declare its publication semantics
- every cross-family handoff must declare its required payloads
- rollout activation must stay explicit about which upstream families are
  allowed to promote weights
- resume safety must stay explicit about checkpoint publication and layout
  compatibility requirements

## Non-Goals

- this RFC does not replace specialist backend implementations
- this RFC does not invent compatibility shims for legacy shapes
- this RFC does not let runtimes bypass control-plane lineage or publication
  records
