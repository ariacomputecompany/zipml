# Foundation Ownership

This document defines the authoritative ownership boundary for the copied
 foundation layer in `zipml`.

## Shared Crate Authority

The shared crate at
 [/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src](/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src)
 owns all cross-service wire contracts and record shapes.

The rule is simple:

- if a type crosses a process boundary, it belongs in `zipml-shared`
- if a type is persisted durably and referenced by multiple services, it
  belongs in `zipml-shared`
- service-local helper structs do not redefine shared records

## Module Ownership

`provider.rs`

- provider identity
- compatibility classes
- backend contract hashes
- verified runtime capability declarations

`connectivity.rs`

- network path semantics
- candidate dialing metadata
- punch-plan coordination
- work scheduling policy
- network-level transport policy publication

`transport.rs`

- traffic-class taxonomy
- bounded ingress and egress queue budgets
- peer capability-aware path selection
- bandwidth governor and fairness contracts
- drop accounting and transport dataplane status

`device.rs`

- device capability inventory
- tier classification
- default provider contract binding

`runtime.rs`

- execution plan
- role groups and auxiliary groups
- execution segments
- runtime mode, workload kind, role kind, and progress event vocabulary

`api.rs`

- registration and topology envelopes
- heartbeat envelopes
- transfer initiation/update/listing envelopes

`domain.rs`

- model, adapter, dataset, replay, checkpoint, evaluation, and job records

`status.rs`

- operator-facing status snapshots
- queue/lease/session/replica/transfer visibility
- scheduler metrics and readiness views
- transport operator status responses

`lifecycle.rs`

- submit/claim/ack/report/progress flows
- worker lease envelopes
- checkpoint/transfer payload flows

`planner.rs`

- planner request/response contracts
- dataset locality plans
- replay placement plans
- checkpoint publication plans

`security.rs`

- worker trust profiles and attestation contracts
- role permission rules and authorization decisions
- artifact, dataset, replay, and peer access policy contracts
- policy publication authorization and sensitive-action audit vocabulary

`scheduler.rs`

- claim decision contracts
- blocked-reason taxonomy
- fairness and pressure snapshots

`failover.rs`

- regroup/failover decisions
- pause/resume plans
- storage-neutral session/replica/group records used by recovery services

`persistence.rs`

- canonical durable record skeletons
- schema manifest
- artifact lineage, publication, and cache records

`verification.rs`

- deterministic scenario contracts
- trace capture and replay policy
- failure-injection expectations
- readiness gate and release policy records

## Non-Negotiable Rules

- Services may enrich shared records in memory, but they may not fork field
  names or JSON spellings.
- DB schemas must map 1:1 back to shared persistence records unless a field is
  explicitly marked service-local.
- Operator APIs must emit shared status shapes rather than private copies.
- Recovery, scheduling, and planning logic may vary, but they must return the
  shared decision/result envelopes defined here.

## Working Rule

Treat this document and the shared crate as the baseline contract set for all
 forward work.

- downstream services consume these shared records rather than redefining them
- any new cross-service type must be added here first
- any contract-breaking change requires an explicit versioning plan
