# ZipML RLM Micro-Gym

This sidecar gym is a short-loop post-training target for ZipML's vendored
PyTorch runtime. It is intentionally outside the production crate/source tree:
the gym creates a small RLM-style world, trains a tiny decoder policy with SFT,
and reports whether the model materially improves inside that world.

## Thesis

The useful first proof is not broad general intelligence. The useful first proof
is that ZipML can activate its vendored torch runtime, run a deterministic
post-training loop, and measurably improve a small model on a production-shaped
agent contract:

- strict tool-call syntax
- bash/repl discipline
- write-code path confinement
- scratchpad usage
- compile/test-before-final rules
- concise final answers
- failure recovery signals

## Layout

- `rlm_gym/world.py` defines the task world, train/eval split, scoring rubric,
  and prompt/response pairs.
- `rlm_gym/model.py` defines a compact decoder-only policy used for the short
  SFT run.
- `rlm_gym/train.py` runs baseline evaluation, SFT, post-training evaluation,
  checkpoint export, and telemetry emission.
- `rlm_gym/perf.py` captures ROCm/GPU telemetry and optionally requests a safe
  high-performance profile when the host exposes it.
- `run.sh` is the canonical entrypoint.

## Runtime Contract

The gym imports torch only through:

```python
from torch_worker.vendored_pytorch import require_torch
```

That keeps this test honest: if ZipML's vendored torch build is not active,
the gym fails instead of silently using global Python packages.

## Quick Run

From the ZipML repo root:

```bash
gyms/rlm-micro/run.sh --steps 320 --batch-size 16 --device auto
```

Outputs are written to `gyms/rlm-micro/runs/<run-id>/`:

- `baseline.json`
- `post_sft.json`
- `summary.json`
- `telemetry.jsonl`
- `model.pt`
- `vocab.json`

## Success Signal

A useful run should show improvement in:

- exact task pass rate
- tool-shape pass rate
- required-token coverage
- forbidden-token avoidance
- eval negative log-likelihood
- successful generation latency/tokens-per-second

This is a small model and a small world, so the claim is narrow by design:
material behavioral improvement inside the RLM contract, not broad coding-agent
competence.
