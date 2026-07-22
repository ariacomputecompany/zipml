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

GitHub corpus:

```bash
python3 gyms/rlm_sft/corpus.py \
  --owner saint0x \
  --owner ariacomputecompany \
  --max-repos-per-owner 12 \
  --max-files-per-repo 12 \
  --clone \
  --out-dir gyms/rlm_sft/corpus-out-clone
```

The corpus builder uses the public GitHub API by default and honors
`GITHUB_TOKEN` or `gh auth token` when present. Cloned repos are converted into
source-aware RLM prompts with compact excerpts, concern labels, and deterministic
repo/file identifiers. It emits train/eval JSONL plus a strict
`tool_calls.jsonl` curriculum covering `repo_index`, `read_file`,
`scratchpad`, `run_tests`, `bash`, `write_code`, `aegis_search`, `memory_save`,
`deploy_plan`, and `approval_pause`.

Run the generated corpus through the SFT gym:

```bash
PYTHONPATH=python python3 gyms/rlm_sft/bench.py \
  --profile corpus \
  --train-jsonl gyms/rlm_sft/corpus-out-clone/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-clone/eval.jsonl \
  --work-dir gyms/rlm_sft/run-corpus \
  --format json
```

Run a real Hugging Face causal-LM through the same corpus path:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --train-jsonl gyms/rlm_sft/corpus-out-clone/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-clone/eval.jsonl \
  --work-dir gyms/rlm_sft/run-hf \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --max-train-samples 16 \
  --max-eval-samples 8 \
  --epochs 1 \
  --format json
```

Outputs:

- `gyms/rlm_sft/run/results/latest.json`
- `gyms/rlm_sft/run/artifacts/checkpoints/ckpt-final/training_state.pt`
- `gyms/rlm_sft/run/artifacts/exports/adapter-export-final/model.pt`
