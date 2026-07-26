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
target parameter estimate, layer reuse plan, overlap-copy shapes, Qwen attention
bias growth, and which capacity must be freshly initialized.

The materialization tool is:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages \
python3 gyms/rlm_sft/materialize_qwen_growth.py \
  --seed-model gyms/rlm_sft/hf-cache/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b/model.safetensors \
  --manifest gyms/rlm_sft/growth-qwen15-to-5b-v1/growth_manifest.json \
  --out-dir gyms/rlm_sft/growth-qwen15-to-5b-v1-materialized \
  --shard-size-gb 1.0 \
  --format json
```

It writes a local Hugging Face-style checkpoint directory with tokenizer
sidecars, `model.safetensors.index.json`, and sharded grown weights. The local
weight directory is intentionally ignored by git; it is reproducible from the
tracked planner, manifest, and seed snapshot.

Current materialized artifact:

- path: `gyms/rlm_sft/growth-qwen15-to-5b-v1-materialized`
- tensors: `386`
- shards: `11`
- indexed tensor bytes: `10,683,684,352`
- package size on disk: `10G`
- Transformers config load: `qwen2`, hidden `2816`, layers `32`, heads `22`,
  KV heads `11`, intermediate `15360`, vocab `151936`
- CPU `AutoModelForCausalLM.from_pretrained` load: passes
- CPU forward smoke: logits shape `(1, 2, 151936)`, dtype `bfloat16`
- CPU one-token generate smoke: generated shape `(1, 3)`
- sampled overlap-copy verification: seed slices are equal in the grown tensors
  and new capacity has nonzero deterministic initialization

## Current Checkpoint

The live winner is still the safe `1.5B` SFT40 repaired checkpoint. The v23
argument/action continuation improved some focused teacher-forced metrics but
regressed prompt echo, so it stays diagnostic only.

The next production step is to run a tiny distillation/SFT warm-start against
the materialized student. The safe `1.5B` checkpoint remains the promoted model
until the grown student passes the same monotonic gates.
