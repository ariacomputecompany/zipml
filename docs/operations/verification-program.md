# zipml Verification Program

This repository carries the shared production verification contract for `zipml`.
The rules here are intentionally strict:

- deterministic scenarios run first
- every production workload captures and replays a real trace
- host-backed execution is required where the runtime touches process, file, or
  HTTP boundaries
- failure injection is a merge gate, not an aspirational extra
- mixed-provider and mixed-capacity coverage is explicit

## Canonical Scenario Matrix

The authoritative scenario matrix lives in
[`verification.rs`](/Users/deepsaint/Desktop/zipml/crates/shared/src/verification.rs).
It currently defines production scenarios for:

- environment vector fanout and worker crash recovery
- control-plane durability, publication, lineage, rejection handling, and routing-provenance persistence
- transport class governance, congestion handling, and payload rejection
- rollout throughput, paused-generation recovery, refit rollback, and partial-rollout recycling
- adapter SFT resume, checkpoint recovery, and fixed-layout checkpoint contracts
- data ingestion, corpus versioning, and dataset publication reproducibility
- artifact checkpoint promotion, custody failover, and restore validation
- worker supervisor bootstrap, heartbeat recovery, and persisted runtime-home state
- DPO determinism and stale reference rejection
- RL learner restart, stale-replay correction, changed-layout rejection, and actor-loss recovery

The RL learner scenario is exercised directly by:

- [`rl_contracts.det.fozzy.json`](/Users/deepsaint/Desktop/zipml/tests/rl_contracts.det.fozzy.json)
- [`rl_contracts.host.fozzy.json`](/Users/deepsaint/Desktop/zipml/tests/rl_contracts.host.fozzy.json)

Each scenario carries:

- workload and runtime mode
- required roles
- deterministic seed/run policy
- trace capture and replay requirements
- host backend requirements
- failure-injection expectations
- performance and soak budgets where applicable
- required readiness gates

Release-gate evaluation is computed from concrete verification run records via:

```bash
cargo run -p cli -- --format json verify release-gate --workload adapter-sft tests/fixtures/release_gate_runs.json
```

## Fozzy Commands

Project admission:

```bash
fozzy doctor project . --strict --json
```

Deterministic suite first:

```bash
fozzy doctor --deep --scenario tests/contracts.pass.fozzy.json --runs 5 --seed 18 --strict --host-backends --json
fozzy test tests/contracts.pass.fozzy.json --det --strict-verify --seed 18 --host-backends --json
fozzy doctor --deep --scenario tests/control_plane.det.fozzy.json --runs 5 --seed 20260701 --strict --json
fozzy test tests/control_plane.det.fozzy.json --det --strict-verify --json
fozzy doctor --deep --scenario tests/transport_contracts.det.fozzy.json --runs 5 --seed 12 --strict --json
fozzy test tests/transport_contracts.det.fozzy.json --det --strict-verify --json
fozzy doctor --deep --scenario fozzy/rollout.strict.fozzy.json --runs 5 --seed 31 --strict --host-backends --json
fozzy test fozzy/rollout.strict.fozzy.json --det --strict-verify --seed 31 --host-backends --json
fozzy doctor --deep --scenario tests/cli_operator.det.fozzy.json --runs 5 --seed 17 --strict --host-backends --json
fozzy test tests/cli_operator.det.fozzy.json --det --strict-verify --seed 17 --host-backends --json
fozzy doctor --deep --scenario tests/sft_runtime.pass.fozzy.json --runs 5 --seed 18 --strict --host-backends --json
fozzy test tests/sft_runtime.pass.fozzy.json --det --strict-verify --seed 18 --host-backends --json
fozzy doctor --deep --scenario tests/artifact_runtime.det.fozzy.json --runs 5 --seed 23 --strict --json
fozzy test tests/artifact_runtime.det.fozzy.json --det --strict-verify --seed 23 --json
fozzy doctor --deep --scenario tests/data_ingestion.det.fozzy.json --runs 5 --seed 41 --strict --json
fozzy test tests/data_ingestion.det.fozzy.json --det --strict-verify --seed 41 --json
fozzy doctor --deep --scenario tests/worker_runtime.det.fozzy.json --runs 5 --seed 51 --strict --json
fozzy test tests/worker_runtime.det.fozzy.json --det --strict-verify --seed 51 --json
fozzy doctor --deep --scenario tests/rl_contracts.det.fozzy.json --runs 5 --seed 9 --strict --json
fozzy test tests/rl_contracts.det.fozzy.json --det --strict-verify --seed 9 --json
```

Host-backed trace recording and replay:

```bash
mkdir -p artifacts/fozzy
cargo test -p environment remote_vectorized_runtime_scales_large_fanout_throughput -- --exact
cargo test -p environment repeated_environment_crashes_recover_without_losing_fanout_capacity -- --exact
cargo test -p rollout rollout_coordinator_scales_large_fanout_throughput -- --exact
cargo test --manifest-path crates/rollout/Cargo.toml --test e2e rollout_engine_controls_pause_resume_memory_and_continue_generation -- --exact
cargo test --manifest-path crates/rollout/Cargo.toml --test e2e parity_drift_recycles_prompts_when_policy_allows_mitigation -- --exact
cargo test --manifest-path crates/rollout/Cargo.toml --test e2e distributed_rollout_pipeline_applies_parity_probe_across_assignments -- --exact
cargo test --manifest-path crates/rollout/Cargo.toml --test e2e distributed_refit_failure_rolls_back_successful_actors_and_restores_paused_work -- --exact
fozzy run tests/control_plane.det.fozzy.json --det --record artifacts/fozzy/control-plane.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/control-plane.fozzy --strict --json
fozzy replay artifacts/fozzy/control-plane.fozzy --json
fozzy run tests/transport_contracts.det.fozzy.json --det --record .fozzy/transport-e12.fozzy --json
fozzy trace verify .fozzy/transport-e12.fozzy --strict --json
fozzy replay .fozzy/transport-e12.fozzy --json
fozzy run fozzy/environment.host.fozzy.json --det --record artifacts/fozzy/environment-vector-fanout.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/environment-vector-fanout.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/environment-vector-fanout.trace.fozzy --json
fozzy ci artifacts/fozzy/environment-vector-fanout.trace.fozzy --json
fozzy run fozzy/rollout.host.fozzy.json --det --record artifacts/fozzy/rollout-throughput.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/rollout-throughput.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/rollout-throughput.trace.fozzy --json
fozzy ci artifacts/fozzy/rollout-throughput.trace.fozzy --json
fozzy run tests/cli_operator.det.fozzy.json --det --record artifacts/fozzy/cli-operator.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/cli-operator.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/cli-operator.trace.fozzy --json
fozzy run tests/host_runtime.pass.fozzy.json --det --record artifacts/fozzy/host.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/host.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/host.trace.fozzy --json
fozzy run tests/artifact_runtime.det.fozzy.json --det --record artifacts/fozzy/artifact-runtime.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/artifact-runtime.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/artifact-runtime.trace.fozzy --json
fozzy ci artifacts/fozzy/artifact-runtime.trace.fozzy --json
fozzy run tests/data_ingestion.det.fozzy.json --det --record artifacts/fozzy/data-ingestion.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/data-ingestion.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/data-ingestion.trace.fozzy --json
fozzy ci artifacts/fozzy/data-ingestion.trace.fozzy --json
fozzy run tests/sft_runtime.pass.fozzy.json --det --record artifacts/fozzy/sft-runtime.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/sft-runtime.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/sft-runtime.trace.fozzy --json
fozzy run tests/worker_runtime.det.fozzy.json --det --record artifacts/fozzy/worker-runtime.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/worker-runtime.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/worker-runtime.trace.fozzy --json
fozzy ci artifacts/fozzy/worker-runtime.trace.fozzy --json
fozzy run tests/rl_contracts.host.fozzy.json --det --record artifacts/fozzy/rl-learner-restart.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/rl-learner-restart.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/rl-learner-restart.trace.fozzy --json
fozzy ci artifacts/fozzy/rl-learner-restart.trace.fozzy --json
```

If a recorded trace path already exists, `fozzy run --record ...` may emit a
numbered sibling such as `trace.1.fozzy` instead of overwriting the existing
artifact. Verify, replay, and CI-check the actual emitted path.

Release-gate validation:

```bash
fozzy test tests/release-gates.pass.fozzy.json --det --strict-verify --seed 18 --host-backends --json
```
- release-gate scenario validation through the CLI evaluator

If `fozzy` is missing from the runner, the workflow fails immediately. That is
 deliberate: production readiness cannot silently downgrade to a narrower test
 path.
