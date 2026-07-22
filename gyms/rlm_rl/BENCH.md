# ZipML RLM RL Bench

## Current Status

The native RL gym validates reward-shaped policy movement, checkpoint writing, and policy publication through ZipML's production worker API. Results should be appended here after each meaningful run.

## Metrics

- `preference_accuracy`: fraction of prompts where the policy ranks the verifier-approved target completion above distractors.
- `mean_margin`: mean target logprob minus best distractor logprob.
- `target_logprob_mean`: mean logprob of verifier-approved completions.
- `run_update_ms`: learner update latency through the production request path.

## Runs

### 2026-07-22 - Small Smoke

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/bench.py --profile small --updates 5 --checkpoint-every 5 --work-dir gyms/rlm_rl/run-smoke
```

Results:

- Preference accuracy increased from `60.00%` to `80.00%`.
- Mean reward margin increased from `-2.5534` to `2.1080`, a `+4.6614` absolute gain.
- Target completion logprob increased by `+4.8059`.
- Wall clock was `47.04s`.
- Mean `run_rl_update` latency was `7030.50ms`.
- Checkpoint written to `gyms/rlm_rl/run-smoke/artifacts/checkpoints/rl-step-00005/training_state.pt`.

Interpretation: the native RL path successfully moved probability mass toward verifier-approved RLM completions and away from tempting distractors through the production worker API.

### 2026-07-22 - Explicit Checkpoint Resume Smoke

Base command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/bench.py --profile small --updates 3 --checkpoint-every 3 --work-dir gyms/rlm_rl/run-resume-base
```

Resume command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/bench.py --profile small --updates 1 --checkpoint-every 1 --work-dir gyms/rlm_rl/run-resume-child --resume-checkpoint-path gyms/rlm_rl/run-resume-base/artifacts/checkpoints/rl-step-00003/training_state.pt
```

Base results:

- Preference accuracy increased from `60.00%` to `70.00%`.
- Mean reward margin increased from `-2.5534` to `0.6672`.
- Target completion logprob increased by `+2.8912`.
- Mean `run_rl_update` latency was `7015.19ms`.

Resume results:

- Restored from optimizer step `9`; each replay update applies three optimizer steps for this replay batch.
- Preference accuracy increased from `70.00%` to `80.00%`.
- Mean reward margin increased from `0.6672` to `1.1703`.
- Target completion logprob increased by `+0.9690`.
- Mean `run_rl_update` latency was `7029.08ms`.

Interpretation: RL checkpoints are now portable by explicit `training_state.pt` path, validated against the portable asset manifest shape, restored into a new artifact root, and continued without losing optimizer-step continuity.
