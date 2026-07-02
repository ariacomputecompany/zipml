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

- extend role permission and capability verification into rollout, environment, and preference runtime admission paths
- extend artifact access policy enforcement into artifact transfer, restore, and non-learner runtime artifact paths
- extend replay and dataset access controls into rollout, environment, and preference runtime execution paths
- extend peer allow/block enforcement into runtime connectivity orchestration and transport admission
- extend sensitive action audit logging across rollout, environment, preference, artifact, and connectivity flows
