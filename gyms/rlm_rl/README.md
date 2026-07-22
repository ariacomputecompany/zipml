# ZipML RLM RL Gym

This gym validates the native ZipML RL learner on the same kind of RLM-shaped coding-agent behaviors used by the SFT gym: strict tool-call selection, production-safety decisions, GPU/runtime choices, and bug-triage reasoning.

The benchmark trains through the real worker API:

- `start_session`
- `run_rl_update`
- `write_checkpoint`
- `publish_policy`

It intentionally measures the core RL primitive before moving to larger HF/Qwen policy work: whether verifier rewards increase policy preference for approved completions over tempting bad completions while preserving checkpoint and publication behavior.

Run:

```bash
PYTHONPATH=python python3 gyms/rlm_rl/bench.py --profile large --updates 120
```

JSON output:

```bash
PYTHONPATH=python python3 gyms/rlm_rl/bench.py --profile large --updates 120 --format json
```
