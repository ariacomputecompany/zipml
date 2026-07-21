# zipml Docs

This directory is the canonical home for project documentation beyond the root
[`README.md`](/Users/deepsaint/Desktop/zipml/README.md).

## Start Here

- [reference/specification.md](/Users/deepsaint/Desktop/zipml/docs/reference/specification.md)
  Full product, runtime, and control-plane specification.
- [architecture/component-tree.md](/Users/deepsaint/Desktop/zipml/docs/architecture/component-tree.md)
  Repository and subsystem map for the current implementation.
- [LEARNERPAYLOAD.md](/Users/deepsaint/Desktop/zipml/docs/LEARNERPAYLOAD.md)
  Future learner payload refactor note and success criteria.
- [operations/verification-program.md](/Users/deepsaint/Desktop/zipml/docs/operations/verification-program.md)
  Deterministic test, trace, and host-backed verification policy.

## Architecture

- [architecture/component-tree.md](/Users/deepsaint/Desktop/zipml/docs/architecture/component-tree.md)
  High-level component and ownership map.
- [architecture/architecture-principles.md](/Users/deepsaint/Desktop/zipml/docs/architecture/architecture-principles.md)
  Standalone architecture and contract-design principles.

## Governance

- [governance/foundation-ownership.md](/Users/deepsaint/Desktop/zipml/docs/governance/foundation-ownership.md)
  Shared-crate ownership rules for cross-service contracts.
- [governance/foundation-freeze.md](/Users/deepsaint/Desktop/zipml/docs/governance/foundation-freeze.md)
  Freeze policy for the initial shared contract surface.
- [rfcs/0001-runtime-families.md](/Users/deepsaint/Desktop/zipml/docs/rfcs/0001-runtime-families.md)
  Canonical runtime family decisions.
- [rfcs/0002-interface-governance.md](/Users/deepsaint/Desktop/zipml/docs/rfcs/0002-interface-governance.md)
  Shared contract review and change policy.
- [rfcs/0003-trainer-interop.md](/Users/deepsaint/Desktop/zipml/docs/rfcs/0003-trainer-interop.md)
  External trainer interoperability boundaries.
- [rfcs/0004-state-machines.md](/Users/deepsaint/Desktop/zipml/docs/rfcs/0004-state-machines.md)
  Durable lifecycle and state-machine policy.
- [rfcs/0005-native-trainer-stack.md](/Users/deepsaint/Desktop/zipml/docs/rfcs/0005-native-trainer-stack.md)
  Canonical native trainer compatibility matrix.

## Operations

- [operations/verification-program.md](/Users/deepsaint/Desktop/zipml/docs/operations/verification-program.md)
  Verification program and Fozzy workflow.
- [runbooks/checkpoint-pressure.md](/Users/deepsaint/Desktop/zipml/docs/runbooks/checkpoint-pressure.md)
  Checkpoint publication and restore pressure response.
- [runbooks/provider-rejection.md](/Users/deepsaint/Desktop/zipml/docs/runbooks/provider-rejection.md)
  Provider admission and runtime-bind rejection response.
- [runbooks/recovery-churn.md](/Users/deepsaint/Desktop/zipml/docs/runbooks/recovery-churn.md)
  Recovery instability and repeated role-loss response.
- [runbooks/replay-pressure.md](/Users/deepsaint/Desktop/zipml/docs/runbooks/replay-pressure.md)
  Replay lag and learner backlog response.
- [runbooks/scheduler-stalls.md](/Users/deepsaint/Desktop/zipml/docs/runbooks/scheduler-stalls.md)
  Scheduler blockage and fairness-pressure response.
- [runbooks/transport-congestion.md](/Users/deepsaint/Desktop/zipml/docs/runbooks/transport-congestion.md)
  Dataplane congestion and throttling response.
