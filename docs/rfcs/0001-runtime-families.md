# RFC 0001: Canonical Runtime Families

## Decision

`zipml` supports exactly six runtime families:

- `rollout`
- `sft`
- `preference`
- `rl`
- `sync_train`
- `async_train`

Every workload kind maps to exactly one family. There is no mixed-family job
 mode and no silent fallback between families.

## Workload Matrix

- `rl_rollout` and `evaluation` map to `rollout`
- `sft`, `adapter_sft`, and `reward_model` map to `sft`
- `dpo` and `online_dpo` map to `preference`
- `rl_learn` maps to `rl`
- `sync_train` maps to `sync_train`
- `async_train` maps to `async_train`

## Policy

- `sync_train` only runs in `sync_train` mode.
- `async_train` only runs in `async_train` mode.
- Rollout-family workloads run on the `zipml` loop directly.
- Embedded trainer backends are explicit and workload-scoped, never implicit.
