# zipml Unfinished Work

## Engineer 5

- wire tier promotion, demotion, and fallback behavior across hot / warm / cold checkpoint stores
- implement retention policy enforcement
- wire artifact cleanup and stale lineage cleanup execution against retention and lineage state
- add tests for corruption, partial upload, interrupted restore, and tier fallback

## Engineer 9

- enforce actor/learner version skew accounting in runtime admission and rollout coordination
- add end-to-end runtime tests for version skew, off-policy lag, actor loss, and restart

## Engineer 10

- add host-backed runtime tests for large fanout, vectorized throughput, and environment crash handling

## Engineer 14

- wire durable dataset shard and replay trace state through remaining runtime consumers not yet hydrated from persisted lease and index records
- persist and execute shard requeue after worker loss across control-plane and scheduler coordination
- add runtime and control-plane tests for partial consumption, duplication, and replay corruption

## Engineer 15

- wire role permission and capability verification into real runtime admission paths
- enforce artifact access policy in control plane and runtime data paths
- enforce replay and dataset access controls in control plane and runtime data paths
- enforce peer allow/block policy surfaces in live connectivity decisions
- wire audit logging for sensitive actions into real control-plane and runtime flows
- add integration tests for unauthorized role claims, artifact access, and dataset/replay access denial through live enforcement paths
