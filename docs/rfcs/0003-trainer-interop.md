# RFC 0003: External Trainer Interop Boundaries

## Decision

`zipml` may host external trainer ecosystems only inside explicitly assigned
 runtime roles. `zipml` remains the system boundary for admission, planning,
 scheduling, checkpoint lineage, replay provenance, and publication.

## Approved Backends

- `TRL`
  Allowed in `sft` and `preference` families inside learner roles only.
- `OpenRLHF`
  Allowed in `preference` and `rl` families inside learner or actor roles.
- `Unsloth`
  Allowed in `sft` family inside learner roles only.
- `LLaMA-Factory`
  Allowed in `sft` and `preference` families inside learner roles only.

## Non-Goals

- external trainers do not own the control plane
- external trainers do not publish private wire contracts
- external trainers do not introduce fallback runtime families
