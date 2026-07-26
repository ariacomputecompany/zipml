# 1.5B To 5B Growth Track

## Position

The `1.5B` model is the seed model. The `5B` target is not a downloaded base
checkpoint. It is a grown student trained from the seed model plus ZipML's
curated SFT, RL, teacher, verifier, and agent-environment data.

SFT and RL alone improve behavior, but they do not increase parameter count.
The growth track therefore has two separate responsibilities:

- model growth: initialize a larger architecture from the `1.5B` seed where
  dimensions overlap, and initialize new capacity deterministically where they
  do not.
- capability transfer: use SFT, preference/RL, synthetic teacher traces,
  verifier feedback, and long-horizon agent tasks to make the larger student
  earn the behavior rather than merely inherit an adapter.

## Safe Promotion Rule

The current safe artifact remains the `1.5B` SFT40 field-structured checkpoint
until a candidate beats it without regressions. A candidate cannot be promoted
because it improves loss or one generation metric while worsening execution,
JSON hygiene, exact arguments, or prompt echo.

Minimum non-regression checks:

- strict JSON boundary rate does not fall
- JSON validity does not fall
- tool schema validity does not fall
- tool-name match does not fall
- exact argument match does not fall
- prompt echo does not rise
- production execution gate remains green

## Growth Stages

1. Freeze the safe `1.5B` baseline and use it as the comparison target.
2. Add a model-growth initializer that emits a reproducible `5B` student
   config, mapping overlapping embeddings, attention projections, MLP weights,
   layer norms, and output head tensors from the seed.
3. Fill newly introduced width/depth capacity with deterministic initialization
   and record the initialization manifest in checkpoint lineage.
4. Run distillation/SFT on the curated agent corpus before broad RL pressure.
5. Use preference/RL only after the student passes the same execution and echo
   hygiene gates as the seed.
6. Promote only when the larger student is behaviorally monotonic on the current
   gate and stronger on the bottleneck metrics: exact arguments, token-F1,
   long-horizon task completion, and false-finish resistance.

## Initial Target Shape

The first planned student keeps the Qwen2 family contract and grows the seed in
place:

- hidden size: `1536 -> 2816`
- layers: `28 -> 32`
- attention heads: `12 -> 22`
- KV heads: `2 -> 11`
- intermediate size: `8960 -> 15360`
- head dimension: remains `128`
- vocab, token IDs, RoPE, and context length: inherited from the seed

The planning tool is:

```bash
python3 gyms/rlm_sft/plan_qwen_growth.py \
  --seed-config gyms/rlm_sft/hf-cache/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b/config.json \
  --out-dir gyms/rlm_sft/growth-qwen15-to-5b-v1 \
  --format json
```

It writes `config.json` and `growth_manifest.json`. The manifest records the
target parameter estimate, layer reuse plan, overlap-copy shapes, and which
capacity must be freshly initialized. Full tensor materialization should be
implemented behind this manifest so every grown checkpoint has reproducible
lineage.

## Current Checkpoint

The live winner is still the safe `1.5B` SFT40 repaired checkpoint. The v23
argument/action continuation improved some focused teacher-forced metrics but
regressed prompt echo, so it stays diagnostic only.

The next production step is to make the training harness itself enforce this
monotonic rule before running more expensive growth work.
