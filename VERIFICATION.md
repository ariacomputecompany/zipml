# zipml Verification Program

This repository carries the shared production verification contract for `zipml`.
Engineer 18 owns the verification framework and release gates, so the rules
 here are intentionally strict:

- deterministic scenarios run first
- every production workload captures and replays a real trace
- host-backed execution is required where the runtime touches process, file, or
  HTTP boundaries
- failure injection is a merge gate, not an aspirational extra
- mixed-provider and mixed-capacity coverage is explicit

## Canonical Scenario Matrix

The authoritative scenario matrix lives in
[`verification.rs`](/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/verification.rs).
It currently defines production scenarios for:

- environment vector fanout and worker crash recovery
- control-plane durability, publication, lineage, and rejection handling
- transport class governance, congestion handling, and payload rejection
- rollout throughput and verifier pressure
- adapter SFT resume and checkpoint recovery
- DPO determinism and stale reference rejection
- RL learner restart and actor-loss recovery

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
fozzy doctor --deep --scenario tests/cli_operator.det.fozzy.json --runs 5 --seed 17 --strict --host-backends --json
fozzy test tests/cli_operator.det.fozzy.json --det --strict-verify --seed 17 --host-backends --json
fozzy doctor --deep --scenario tests/sft_runtime.pass.fozzy.json --runs 5 --seed 18 --strict --host-backends --json
fozzy test tests/sft_runtime.pass.fozzy.json --det --strict-verify --seed 18 --host-backends --json
fozzy doctor --deep --scenario tests/rl_contracts.det.fozzy.json --runs 5 --seed 9 --strict --json
fozzy test tests/rl_contracts.det.fozzy.json --det --strict-verify --seed 9 --json
```

Host-backed trace recording and replay:

```bash
mkdir -p artifacts/fozzy
fozzy run tests/control_plane.det.fozzy.json --det --record artifacts/fozzy/control-plane.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/control-plane.fozzy --strict --json
fozzy replay artifacts/fozzy/control-plane.fozzy --json
fozzy ci artifacts/fozzy/control-plane.fozzy --strict --json
fozzy run tests/transport_contracts.det.fozzy.json --det --record .fozzy/transport-e12.fozzy --json
fozzy trace verify .fozzy/transport-e12.fozzy --strict --json
fozzy replay .fozzy/transport-e12.fozzy --json
fozzy ci .fozzy/transport-e12.fozzy --strict --json
fozzy run tests/cli_operator.det.fozzy.json --det --record artifacts/fozzy/cli-operator.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/cli-operator.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/cli-operator.trace.fozzy --json
fozzy ci artifacts/fozzy/cli-operator.trace.fozzy --strict --json
fozzy run tests/host-ci.pass.fozzy.json --det --record artifacts/fozzy/zipml-host.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/zipml-host.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/zipml-host.trace.fozzy --json
fozzy ci artifacts/fozzy/zipml-host.trace.fozzy --json
fozzy run tests/sft_runtime.pass.fozzy.json --det --record artifacts/fozzy/sft-runtime.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/sft-runtime.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/sft-runtime.trace.fozzy --json
fozzy ci artifacts/fozzy/sft-runtime.trace.fozzy --strict --json
fozzy run tests/rl_contracts.host.fozzy.json --det --record artifacts/fozzy/rl-learner-restart.trace.fozzy --proc-backend host --fs-backend host --http-backend host --json
fozzy trace verify artifacts/fozzy/rl-learner-restart.trace.fozzy --strict --json
fozzy replay artifacts/fozzy/rl-learner-restart.trace.fozzy --json
fozzy ci artifacts/fozzy/rl-learner-restart.trace.fozzy --strict --json
```

Release-gate validation:

```bash
fozzy test tests/release-gates.pass.fozzy.json --det --strict-verify --seed 18 --host-backends --json
```

## CI Policy

The GitHub Actions workflow at
[`verification.yml`](/Users/deepsaint/Desktop/zipml/.github/workflows/verification.yml)
enforces:

- workspace Rust tests
- Fozzy project admission
- deterministic scenario validation
- deterministic control-plane scenario validation
- deterministic transport scenario validation
- deterministic SFT scenario validation
- RL learner deterministic validation
- control-plane trace capture, verification, replay, and CI bundle checks
- transport trace capture, verification, replay, and CI bundle checks
- host-backed trace capture, verification, replay, and CI bundle checks
- SFT trace capture, verification, replay, and CI bundle checks
- RL learner host-backed trace capture, verification, replay, and CI bundle checks
- release-gate scenario validation

If `fozzy` is missing from the runner, the workflow fails immediately. That is
 deliberate: production readiness cannot silently downgrade to a narrower test
 path.
