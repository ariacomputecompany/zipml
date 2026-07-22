# RLM SFT Gym

This sidecar gym validates ZipML's vendored PyTorch SFT path against a compact
RLM-style coding environment. It is intentionally outside the core runtime
source: the gym supplies assets, data, and telemetry; ZipML supplies the worker
runtime, asset contract validation, optimizer path, checkpointing, and export.

The benchmark trains a tiny decoder-only adapter on closed-vocabulary
systems-programming tasks, then compares held-out responses before and after
training. This gives a fast material-improvement signal without pretending the
tiny model is a general coding model.

Run from the repository root:

```bash
PYTHONPATH=python python3 gyms/rlm_sft/bench.py --format json
```

Profiles:

- `small`: fixed-vocabulary regression profile matching the original benchmark.
- `large`: larger corpus, larger decoder-only asset, and tuned schedule for a
  stronger production-shaped signal.

```bash
PYTHONPATH=python python3 gyms/rlm_sft/bench.py --profile large --format json
```

Outputs:

- `gyms/rlm_sft/run/results/latest.json`
- `gyms/rlm_sft/run/artifacts/checkpoints/ckpt-final/training_state.pt`
- `gyms/rlm_sft/run/artifacts/exports/adapter-export-final/model.pt`
