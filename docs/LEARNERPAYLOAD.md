# Learner Payload Refactor Note

This note captures a future refactor for learner-bound payload handling.

## Goal

Create one explicit learner payload pipeline that is shared across rollout,
replay, checkpoint-adjacent learner handoff, and external trainer delivery.

## Why

The current system has strong transport policy and backpressure control, but the
payload shape and movement path are still more implicit than they should be.
That makes it harder to:

- swap learner delivery backends cleanly
- reason about payload readiness and replay provenance
- test transport behavior independently from learner execution
- keep native and external learner paths aligned

## Target Shape

The refactor should introduce one standalone learner payload abstraction with:

- one canonical payload envelope for learner-bound data
- explicit payload identity, provenance, and policy sequence binding
- explicit readiness state before learner admission
- transport-independent send and receive contracts
- durable metrics for queued, inflight, rejected, and completed payloads

## Non-Goals

- no hidden fallback payload modes
- no workload-specific private payload dialects
- no transport-specific business logic inside learner runtime code

## Success Criteria

- learner payloads can move through different backends without changing
  workload logic
- replay-aware and rollout-aware learner updates use the same envelope rules
- observability surfaces show payload readiness, lag, rejection, and completion
- deterministic verification can exercise payload flow without depending on a
  specific trainer backend
