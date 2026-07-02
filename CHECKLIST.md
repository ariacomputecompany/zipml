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

## Engineer 15

- extend role permission and capability verification into runtime lease, worker, and session admission paths
- enforce artifact access policy in control plane and runtime data paths
- enforce replay and dataset access controls in control plane and runtime data paths
- enforce peer allow/block policy surfaces in live connectivity decisions
- extend sensitive action audit logging across artifact, dataset/replay, and runtime connectivity flows
- add integration tests for artifact access and dataset/replay access denial through live enforcement paths
