# Architecture Principles

This document is the concise architecture guide for `zipml` as a standalone
system.

## Source Of Truth Surfaces

The shared crate defines the cross-service contract surface for the project:

- [provider.rs](/Users/deepsaint/Desktop/zipml/crates/shared/src/provider.rs)
- [connectivity.rs](/Users/deepsaint/Desktop/zipml/crates/shared/src/connectivity.rs)
- [device.rs](/Users/deepsaint/Desktop/zipml/crates/shared/src/device.rs)
- [runtime.rs](/Users/deepsaint/Desktop/zipml/crates/shared/src/runtime.rs)

Every service crate should consume those contracts directly rather than
introducing local forks.

## Contract Priorities

### Provider Contracts

- preserve explicit provider identity and compatibility classes
- keep memory-model and maturity reporting first-class
- require hashed backend contracts for audited runtime capabilities
- extend verified capabilities only through additive shared-crate changes

### Connectivity Contracts

- preserve direct versus relayed path semantics
- keep ranked direct candidate publication explicit
- use one capacity-governance model for work scheduling
- avoid workload-specific transport policy forks

### Device Capability Contracts

- keep a stable tier model for operator-facing scheduling
- preserve execution-provider inventory and default bindings
- report capability changes through explicit contract updates

### Execution Plans

- keep one authoritative execution-plan envelope
- model work in roles, groups, and segments
- preserve topology and backend metadata on assigned workers
- avoid hidden fallback runtime modes or private planner-only states

## Naming And Modeling Rules

- runtime modes stay workload-oriented, not serving-oriented
- shards, artifacts, checkpoints, replay, and datasets use domain-native names
- role groups and work segments remain the scheduling backbone
- operator-visible states must be durable and auditable

## Follow-Ons

Use the shared crate, governance docs, and RFCs as the baseline for new work.

- keep service crates conformant with the shared contract surface
- preserve planner, scheduler, failover, and persistence separation
- add only additive shared-contract extensions unless a versioning plan exists
- map storage migrations back to canonical manifests
- extend contract tests whenever new cross-service records are introduced
