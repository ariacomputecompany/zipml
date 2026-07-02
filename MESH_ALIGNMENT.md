# Mesh Alignment

This document is the first authoritative adoption map from Mesh into `zipml`.

The goal is not “inspiration.” The goal is structural compatibility wherever
 that compatibility creates leverage.

## Source Of Truth Surfaces In Mesh

### Provider Contracts

Mesh source:

- [control-plane/src/provider.rs](/Users/deepsaint/Desktop/meshnet/control-plane/src/provider.rs)

Adopted in `zipml`:

- [/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/provider.rs](/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/provider.rs)

Policy:

- preserve provider identity, compatibility class, memory model, maturity, and
  hashed backend contract discipline
- extend verified capabilities for rollout, reward serving, SFT, preference
  optimization, and RL training

### Connectivity Contracts

Mesh source:

- [control-plane/src/connectivity.rs](/Users/deepsaint/Desktop/meshnet/control-plane/src/connectivity.rs)

Adopted in `zipml`:

- [/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/connectivity.rs](/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/connectivity.rs)

Policy:

- preserve direct vs relayed path semantics
- preserve ranked direct candidate model
- preserve capacity-governance scheduling policy shape
- rename scheduling policy to general work scheduling instead of inference-only

### Device Capability Contracts

Mesh source:

- [control-plane/src/device.rs](/Users/deepsaint/Desktop/meshnet/control-plane/src/device.rs)

Adopted in `zipml`:

- [/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/device.rs](/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/device.rs)

Policy:

- preserve tier model
- preserve execution provider inventory
- preserve default provider contract hash discipline

### Execution Plan Shapes

Mesh source:

- [control-plane/src/api/types.rs](/Users/deepsaint/Desktop/meshnet/control-plane/src/api/types.rs)

Adopted in `zipml`:

- [/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/runtime.rs](/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/runtime.rs)

Policy:

- preserve plan/group/member/segment structure
- replace inference-only phases with workload and role-oriented semantics
- preserve topology and backend metadata on group members
- keep a single authoritative execution-plan envelope

## Intentional Differences

- `InferenceRuntimeMode` becomes broader `RuntimeMode`
- `ExecutionPhase` becomes `WorkloadKind` plus `RoleKind`
- `ShardInfo` becomes a more general `ArtifactShard`
- `ExecutionGroup` / `SupportGroup` become `RoleGroup` / `AuxiliaryGroup`
- `ExecutionSegment` becomes `WorkSegment`
- `InferenceExecutionPlan` becomes `ExecutionPlan`

These are not arbitrary renames. They preserve the Mesh plan skeleton while
 removing serving-native assumptions.

## Active Follow-Ons

Use the shared crate and ownership docs as baseline assumptions.

The remaining Mesh-alignment work is now strictly forward-looking:

- keep new service crates conformant with the shared contract surface instead of
  introducing private variants
- preserve Mesh-style planner/scheduler/failover separation as service
  implementations land
- add only additive shared-contract extensions unless an explicit versioning
  plan is approved
- keep persistence migrations mapped back to the canonical manifest rather than
  service-local schema drift
- extend contract tests whenever a new cross-service type or persistence record
  is introduced
