# RLM SFT Gym Benchmarks

## Scope

This benchmark measures whether ZipML can materially improve a small
RLM-shaped coding model through the production vendored PyTorch SFT worker path.
The gym records:

- held-out target-token loss and perplexity
- held-out target-token accuracy
- held-out exact generated response match rate
- start, micro-batch, optimizer, checkpoint, export, and total wall-clock time
- checkpoint/export artifact paths

## Canonical Runs

Small profile command:

```bash
PYTHONPATH=python python3 gyms/rlm_sft/bench.py --profile small --work-dir gyms/rlm_sft/run-small --format json
```

Large profile command:

```bash
PYTHONPATH=python python3 gyms/rlm_sft/bench.py --profile large --work-dir gyms/rlm_sft/run-large --format json
```

GitHub corpus command:

```bash
python3 gyms/rlm_sft/corpus.py --owner saint0x --owner ariacomputecompany --max-repos-per-owner 12 --max-files-per-repo 12 --clone --out-dir gyms/rlm_sft/corpus-out-curriculum-v1
PYTHONPATH=python python3 gyms/rlm_sft/bench.py --profile corpus --train-jsonl gyms/rlm_sft/corpus-out-curriculum-v1/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-curriculum-v1/eval.jsonl --work-dir gyms/rlm_sft/run-corpus-curriculum-v1 --format json
```

Real HF model command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --train-jsonl gyms/rlm_sft/corpus-out-validate/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-validate/eval.jsonl --work-dir gyms/rlm_sft/run-hf-qwen05 --model-cache-dir gyms/rlm_sft/hf-cache --max-train-samples 16 --max-eval-samples 8 --epochs 1 --micro-batch-size 1 --max-sequence-length 256 --learning-rate 2e-4 --format json
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --train-jsonl gyms/rlm_sft/corpus-out-curriculum-v1/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-curriculum-v1/eval.jsonl --work-dir gyms/rlm_sft/run-hf-curriculum-v1 --model-cache-dir gyms/rlm_sft/hf-cache --max-train-samples 32 --max-eval-samples 12 --epochs 1 --micro-batch-size 1 --max-sequence-length 256 --learning-rate 2e-4 --format json
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --train-jsonl gyms/rlm_sft/corpus-out-curriculum-v1/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-curriculum-v1/eval.jsonl --work-dir gyms/rlm_sft/run-hf-qwen05-20k --model-cache-dir gyms/rlm_sft/hf-cache --max-train-samples 411 --max-eval-samples 24 --max-optimizer-steps 20000 --eval-every-steps 1000 --progress-every-steps 100 --checkpoint-every-steps 1000 --export-every-steps 5000 --micro-batch-size 1 --max-sequence-length 384 --learning-rate 2e-4 --format json
```

Environment:

- Machine: GMK AMD Strix Halo, WSL Linux runtime
- Runtime path: vendored PyTorch SFT worker through `TrainerWorkerRuntime`
- Adapter target: LoRA on `lm_head`
- Small profile: 1 layer, hidden 72, 1 head, rank 8, fixed vocab 72
- Large profile: 2 layers, hidden 160, 4 heads, rank 16, dynamic vocab 190
- Corpus profile: 3 layers, hidden 256, 4 heads, rank 24, dynamic vocab 163
- Small schedule: 20 epochs, micro-batch size 3, 120 optimizer steps, learning rate 0.10
- Large schedule: 28 epochs, micro-batch size 6, 336 optimizer steps, learning rate 0.03
- Corpus schedule: 12 epochs, micro-batch size 8, 312 optimizer steps, learning rate 0.025
- Corpus generation now includes source-aware RLM prompts with compact code/doc
  excerpts, deterministic repo indexing, scratchpad planning, Aegis research,
  production deploy/debug tasks, GPU/compiler/distributed concerns, and strict
  JSON tool-call cases.

## Recent HF Runs

### 2026-07-26 - Monotonic 1.5B-To-5B Growth Gate

Status: production harness improvement. The `1.5B` model is the seed for the
`5B` student, not a placeholder before downloading a larger base. SFT/RL can
improve behavior but cannot create parameters, so the path to `5B` is an
explicit model-growth and capability-transfer stage.

Implementation:

- Added SFT checkpoint selection non-regression checks for strict JSON boundary,
  JSON validity, tool schema validity, tool-name match, exact argument match,
  and prompt echo.
- `best_tool_safe` now chooses only monotonic candidates relative to the run's
  baseline; `best_tool_safe_unconstrained` remains available for diagnostics.
- Added `docs/research/1_5b_to_5b_growth.md` to pin the correct project frame:
  grow a larger student from the `1.5B` seed, then transfer capability with the
  curated SFT/RL/teacher/verifier data.
- Added `gyms/rlm_sft/plan_qwen_growth.py`, a manifest-producing Qwen growth
  planner for the first `5B`-class student shape. The default target is now the
  attention-preserving v3 shape after v1/v2 proved too disruptive.

Generated growth plan:

- seed estimate: `1,543,714,304` parameters
- target estimate: `5,341,842,176` parameters
- growth multiple: `3.46x`
- target shape: hidden `2816`, layers `32`, attention heads `22`, KV heads
  `11`, intermediate `15360`
- mapping rows: `386`
- artifacts:
  `gyms/rlm_sft/growth-qwen15-to-5b-v1/config.json`,
  `gyms/rlm_sft/growth-qwen15-to-5b-v1/growth_manifest.json`

Materialized checkpoint:

- path: `gyms/rlm_sft/growth-qwen15-to-5b-v1-materialized`
- tensors: `386`
- shards: `11`
- indexed tensor bytes: `10,683,684,352`
- package size on disk: `10G`
- CPU Transformers load: passed
- CPU forward smoke: logits shape `(1, 2, 151936)`, dtype `bfloat16`
- CPU one-token generate smoke: generated shape `(1, 3)`, token id `2874`
- overlap-copy smoke: sampled seed slices compare equal; sampled new-capacity
  slices have nonzero initialized values

Why this matters:

- The v23 focused SFT pass showed that a checkpoint can improve token-F1 while
  worsening prompt echo. That is useful signal, but not a promotion candidate.
- Before spending real time on `5B` growth, the harness must refuse candidates
  that make the operator experience worse while looking better on one metric.

Verification:

```bash
python3 -m py_compile gyms/rlm_sft/hf_bench.py tests/python/test_rlm_sft_hf_bench_policy.py
python3 -m py_compile gyms/rlm_sft/plan_qwen_growth.py tests/python/test_rlm_sft_qwen_growth.py
python3 -m py_compile gyms/rlm_sft/materialize_qwen_growth.py tests/python/test_rlm_sft_materialize_qwen_growth.py
python3 gyms/rlm_sft/plan_qwen_growth.py \
  --seed-config gyms/rlm_sft/hf-cache/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b/config.json \
  --out-dir gyms/rlm_sft/growth-qwen15-to-5b-v1 \
  --format json
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages \
python3 gyms/rlm_sft/materialize_qwen_growth.py \
  --seed-model gyms/rlm_sft/hf-cache/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b/model.safetensors \
  --manifest gyms/rlm_sft/growth-qwen15-to-5b-v1/growth_manifest.json \
  --out-dir gyms/rlm_sft/growth-qwen15-to-5b-v1-materialized \
  --shard-size-gb 1.0 \
  --format json
python3 - <<'PY'
import importlib.util
from pathlib import Path
for path in [
    Path('tests/python/test_rlm_sft_hf_bench_policy.py'),
    Path('tests/python/test_rlm_sft_qwen_growth.py'),
    Path('tests/python/test_rlm_sft_materialize_qwen_growth.py'),
]:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    tests = [n for n in dir(module) if n.startswith('test_')]
    for name in sorted(tests):
        getattr(module, name)()
    print(path, 'ran', len(tests), 'tests')
PY
```

### 2026-07-26 - Qwen 5B v3 Warm-Start SFT20

Status: not promoted. This was the first conservative SFT warm-start against
the attention-preserving grown v3 checkpoint. The run proved that the 5B LoRA
SFT path loads and trains on ROCm after direct device-map loading was added, but
the selected checkpoint remains the baseline because generation quality did not
improve monotonically.

Run:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_sft/run-hf-qwen5b-grown-v3-warmstart-sft020-lr1e5 \
  --max-train-samples 48 \
  --max-eval-samples 8 \
  --max-optimizer-steps 20 \
  --eval-every-steps 5 \
  --checkpoint-every-steps 5 \
  --export-every-steps 20 \
  --learning-rate 0.00001 \
  --precision bf16 \
  --execution-target rocm
```

Results on the narrow SFT eval slice:

| Metric | Baseline | Step 20 |
| --- | ---: | ---: |
| Eval loss | `4.8425` | `4.8063` |
| Token accuracy | `30.85%` | `29.79%` |
| Mean token-F1 | `2.38%` | `2.36%` |
| JSON valid rate | `33.33%` | `33.33%` |
| Tool schema valid rate | `0.00%` | `0.00%` |
| Exact argument match | `0.00%` | `0.00%` |
| Prompt echo overlap | `22.20%` | `22.53%` |

Interpretation:

- Low-rate LoRA SFT is technically healthy on the grown 5B base but too weak to
  move the tool surface from this narrow slice.
- The monotonic selector correctly refused to promote the trained checkpoint.

### 2026-07-26 - Qwen 1.5B v23 Argument/Action Fidelity SFT20

Status: not promoted. The focused continuation improved teacher-forced loss,
token accuracy, and token-F1 on the new v23 slice, but regressed JSON validity,
strict JSON boundary, and prompt echo. The selected intermediate checkpoint was
sent to the v22 production execution gate and rejected as non-monotonic.

Corpus:

```bash
python3 gyms/rlm_sft/corpus.py \
  --focus argument_action_fidelity \
  --out-dir gyms/rlm_sft/corpus-out-v23-argument-action-fidelity \
  --format json
```

Corpus report:

- train samples: `31`
- eval samples: `47`
- tool samples: `408`
- focused argument/action fidelity samples: `31`
- tool validation: `ok`

Run:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-v23-argument-action-fidelity/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-v23-argument-action-fidelity/eval.jsonl \
  --work-dir gyms/rlm_sft/run-hf-qwen15-v23-arg-action-sft020-lr1e5 \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5/artifacts/checkpoints/hf-ckpt-step-000040/training_state.pt \
  --max-train-samples 31 \
  --max-eval-samples 31 \
  --max-optimizer-steps 20 \
  --eval-every-steps 5 \
  --learning-rate 0.00001 \
  --precision float32
```

Focused-slice results:

| Metric | SFT40 baseline | Step 10 selected | Step 20 final |
| --- | ---: | ---: | ---: |
| Eval loss | `4.9317` | `4.6324` | `4.4297` |
| Token accuracy | `40.32%` | `41.04%` | `42.49%` |
| Mean token-F1 | `10.61%` | `10.66%` | `11.22%` |
| JSON valid rate | `90.91%` | `90.91%` | `81.82%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `90.91%` |
| Raw tool-name match | `27.27%` | `27.27%` | `27.27%` |
| Tool schema valid rate | `9.09%` | `9.09%` | `9.09%` |
| Tool-name match | `9.09%` | `9.09%` | `9.09%` |
| Exact argument match | `0.00%` | `0.00%` | `0.00%` |
| Prompt echo overlap | `8.11%` | `13.30%` | `12.03%` |

Artifacts:

```text
selected checkpoint: gyms/rlm_sft/run-hf-qwen15-v23-arg-action-sft020-lr1e5/artifacts/checkpoints/hf-ckpt-step-000010/training_state.pt
final checkpoint: gyms/rlm_sft/run-hf-qwen15-v23-arg-action-sft020-lr1e5/artifacts/checkpoints/hf-ckpt-step-000020/training_state.pt
final export: gyms/rlm_sft/run-hf-qwen15-v23-arg-action-sft020-lr1e5/artifacts/exports/hf-adapter-export-step-000020
```

Interpretation:

- The focused curriculum is useful diagnostically: it exposes the exact 1.5B
  bottleneck after the safe SFT40 checkpoint. The model can absorb the examples
  as loss and token accuracy, but free generation still fails to convert that
  into exact tool arguments.
- Step 10 was the best tool-safe checkpoint because step 20 regressed JSON
  validity and strict boundary. Even step 10 increased prompt echo, so it is not
  a monotonic successor to SFT40.
- The next safe step should improve the decoder/prefix/objective around exact
  tool argument fields, or run the same data at larger model scale, rather than
  promoting this 1.5B continuation.

### 2026-07-26 - Qwen 1.5B v22 Tool-First SFT 100-Step Continuation

Status: adapter artifact created; step-40 checkpoint selected for downstream
field-structured execution eval; final step-100 artifact not promoted.

This run resumed from the 20-step 1.5B adapter and continued the v22 tool-first
SFT schedule to 100 optimizer steps at a lower `5e-5` learning rate. The
checkpoint selector picked the intermediate step-40 checkpoint because it had
the best broad behavior, best token accuracy, best tool-safe generation score,
and lowest prompt echo among measured checkpoints.

Run:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5 \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-020b/artifacts/checkpoints/hf-ckpt-step-000020/training_state.pt \
  --max-train-samples 48 \
  --max-eval-samples 8 \
  --max-optimizer-steps 100 \
  --learning-rate 0.00005 \
  --precision float32
```

Selected checkpoint metrics:

| Metric | SFT20 baseline | Selected step 40 | Change |
| --- | ---: | ---: | ---: |
| Token accuracy | `35.64%` | `36.70%` | `+2.99%` |
| Mean token-F1 | `4.82%` | `6.69%` | `+38.86%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `66.67%` | `66.67%` | `0.00%` |
| Raw tool-name match | `0.00%` | `33.33%` | positive |
| Tool schema valid rate | `0.00%` | `0.00%` | `0.00%` |
| Tool-name match | `0.00%` | `0.00%` | `0.00%` |
| Mean loss | `4.8973` | `5.0285` | worse |
| Prompt echo overlap | `29.06%` | `5.42%` | better |

Artifacts:

```text
selected checkpoint: gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5/artifacts/checkpoints/hf-ckpt-step-000040/training_state.pt
final checkpoint: gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5/artifacts/checkpoints/hf-ckpt-step-000100/training_state.pt
final export: gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5/artifacts/exports/hf-adapter-export-step-000100
```

Interpretation:

- The lower-rate continuation improved the behavioral proxy that mattered most
  for the next gate: raw tool-name emergence and prompt-echo reduction.
- Teacher-forced loss worsened, so this run reinforces the current production
  rule: select checkpoints by generation behavior and execution-gate outcomes,
  not by final step or loss alone.
- The selected step-40 checkpoint became the input to the full field-structured
  RLM eval, where deterministic runtime repair closed the operational gate.

### 2026-07-26 - Qwen 1.5B v22 Tool-First SFT 20-Step Probe

Status: adapter artifact created; checkpoint not promoted. This is the first
1.5B adapter run on the v22 tool-first corpus, after clearing a stale SOCK/vLLM
server that was occupying about `61.5 GB` of VRAM.

Run:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-020b \
  --max-train-samples 48 \
  --max-eval-samples 8 \
  --max-optimizer-steps 20 \
  --eval-every-steps 10 \
  --checkpoint-every-steps 10 \
  --export-every-steps 20 \
  --eval-scoring-batch-size 1 \
  --eval-generation-batch-size 1 \
  --precision float32
```

Results:

| Metric | Baseline | Step 20 | Change |
| --- | ---: | ---: | ---: |
| Token accuracy | `30.32%` | `35.64%` | `+17.54%` |
| Mean token-F1 | `2.88%` | `4.82%` | `+67.25%` |
| Strict JSON boundary | `66.67%` | `100.00%` | `+50.00%` |
| JSON valid rate | `66.67%` | `66.67%` | `0.00%` |
| Tool schema valid rate | `0.00%` | `0.00%` | `0.00%` |
| Tool-name match | `0.00%` | `0.00%` | `0.00%` |
| Mean loss | `4.8867` | `4.8973` | `-0.22%` |
| Prompt echo overlap | `21.70%` | `29.06%` | worse |

Artifacts:

```text
checkpoint: gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-020b/artifacts/checkpoints/hf-ckpt-step-000020/training_state.pt
export: gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-020b/artifacts/exports/hf-adapter-export-step-000020
```

Interpretation:

- The adapter is learning token-level behavior, but 20 steps is not enough to
  make free SFT generation production-safe.
- The production field-structured gate is the better promotion signal. The
  matching RL gate moved from the 1.5B base model baseline of `53.33%`
  execution-valid to `66.67%`, so this adapter is directionally useful but
  needs a longer continuation before RL.

### 2026-07-26 - v22 Tool-First Corpus And SFT Format-Repair Probe

Status: source/corpus format improvement accepted; trained checkpoint not
promoted. This pass changed newly generated tool-call targets from
arguments-first JSON to tool-first JSON so the decoder sees the intended tool
before generating the argument object.

Corpus outputs:

```bash
gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst
gyms/rlm_sft/corpus-out-production-v22-toolfirst
```

Focused corpus validation:

- train samples: `52`
- eval samples: `38`
- tool samples: `346`
- tool validation: `ok`

Full production corpus validation:

- train samples: `729`
- eval samples: `162`
- source records: `269`
- tool samples: `1780`
- tool validation: `ok`

Implementation notes:

- `gyms/rlm_sft/corpus.py` now serializes canonical tool-call responses as
  `{"tool": "...","arguments": ...}` instead of relying on `sort_keys=True`.
- Generation prefixing remains backward-compatible: args-first historical
  samples still use the minimal `{` prefix, while tool-first samples use the
  stronger `{"tool": "` prefix.
- The RL helper `tool_response()` was updated to emit the same tool-first
  canonical representation for new tests and distractors.

Probe command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_sft/run-hf-hard-v22-toolfirst-sft-repair-050 \
  --initial-adapter-state-path gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt \
  --max-train-samples 52 \
  --max-eval-samples 38 \
  --max-optimizer-steps 50 \
  --learning-rate 1e-5 \
  --precision float32
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `5.6793` | `4.6632` | `-17.89%` |
| Token accuracy | `48.91%` | `50.17%` | `+2.57%` |
| Generation token-F1 | `16.77%` | `13.48%` | `-19.66%` |
| Exact generation match | `0.00%` | `0.00%` | `0.00%` |
| JSON valid rate | `80.00%` | `60.00%` | `-25.00%` |
| Strict JSON boundary | `100.00%` | `93.33%` | `-6.67%` |
| Tool schema valid rate | `0.00%` | `0.00%` | `0.00%` |
| Tool name match rate | `0.00%` | `0.00%` | `0.00%` |
| Exact argument match rate | `0.00%` | `0.00%` | `0.00%` |

Checkpoint selection:

- Recommended artifact: none.
- The selector correctly stayed on `metrics_only` baseline because generation
  behavior regressed even while loss and token accuracy improved.

Interpretation:

- Tool-first serialization is still the right corpus representation because it
  removes the hidden burden of generating argument fields before the tool name.
- A short SFT repair from the args-first v21 checkpoint is not enough to
  convert the policy family. The model often emits only a tool name, duplicates
  tool fields, or omits the required `arguments` object.
- This confirms the larger lesson from the RL pass: teacher-forced loss can
  improve while production generation gets worse. The next production-quality
  path should use a structured tool-call decoder/router and train the model on
  argument filling and action quality under that structure.


### 2026-07-23 - Hard-v15 Canonical 80k Continuation Runtime Status

Status: live continuation in progress on the GMK ROCm worker. The run resumed
from the hard-v15 30k checkpoint and is targeting 80k total optimizer steps
through the production vendored PyTorch HF SFT worker path.

Runtime changes verified during this pass:

- HF SFT uses packed supervised rows so short examples share physical batches
  while preserving logical sample accounting.
- HF SFT forward, eval, and generation paths use the configured precision
  contract through the accelerator autocast surface.
- Training-window cadence is centralized in ZipML runtime planning instead of
  duplicated in bench code.
- SFT export now publishes the exact requested checkpoint state, not the live
  in-memory model state. Regression tests intentionally mutate live weights
  after restore and verify exported tensors still match checkpoint tensors.

Latest live checkpoint observed: `hf-ckpt-step-052000`.

| Metric | Step 52,000 |
| --- | ---: |
| Eval loss | `0.57936` |
| Perplexity | `1.78489` |
| Token accuracy | `95.56%` |
| Generation token-F1 | `94.87%` |
| Exact generation match | `92.19%` |
| JSON valid rate | `91.67%` |
| Strict JSON boundary | `100.00%` |
| Tool schema valid rate | `83.33%` |
| Tool name match rate | `83.33%` |
| Exact argument match rate | `8.33%` |
| Mean worker accumulation | `59.29ms` |
| Mean worker optimizer step | `1658.57ms` |

Interpretation:

- The long run remains stable after the runtime refactor and continues to emit
  checkpoint/export artifacts every 1k steps.
- The model has retained a strong strict-JSON/tool-call shape. The remaining
  qualitative weakness is exact argument fidelity on some memory/tool prompts,
  which should be handled by corpus/RL objective work rather than by weakening
  the runtime.

### 2026-07-22 - Hard-v14 Shorthand Canonical Confusion Probe From Hard-v11 Checkpoint

Status: not promoted. This run added shorthand training examples for the exact
canonical dispatch confusions exposed by the corrected v12 eval surface:
`read_file` vs `repo_index` and `deploy_plan` vs the invalid non-canonical
`deploy` shape. The SFT bench now records an explicit `artifacts.recommended`
checkpoint selected by tool-safe generation metrics; for this run it correctly
points back to the resumed hard-v11 checkpoint.

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `3.8315` | `3.7420` | `-2.34%` |
| Token accuracy | `60.91%` | `62.01%` | `+1.10pp` / `+1.81%` |
| Generation token-F1 | `37.66%` | `36.08%` | `-1.58pp` / `-4.19%` |
| Exact generation match | `3.57%` | `7.14%` | `+3.57pp` / `+100.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `66.67%` | `66.67%` | `0.00%` |
| Tool name match rate | `66.67%` | `66.67%` | `0.00%` |
| Exact argument match rate | `6.67%` | `13.33%` | `+6.66pp` / `+100.00%` |
| Mean micro-batch latency | `53.77ms` | - | - |
| Mean optimizer-step latency | `540.86ms` | - | - |
| Wall clock | `131109.18ms` | - | - |

Interpretation:

- The shorthand corpus fixed the held-out `read_file(path=/rlm/repos/project/src/main.rs)` greedy generation miss.
- The same run did not fix the shorthand deploy prompt; generation still emitted invalid `{"tool":"deploy","arguments":{"command":...}}`.
- Because broad generation F1 decreased and the tool-safe selector chose the resumed checkpoint, this checkpoint is not promoted despite the useful file/repo boundary win.

### 2026-07-22 - Hard-v13 Canonical Confusion Probe From Hard-v11 Checkpoint

Status: rejected. This run added verbose canonical-confusion examples but did
not include the shorthand prompt style used by the held-out eval misses.

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `3.8315` | `3.7611` | `-1.84%` |
| Token accuracy | `60.91%` | `62.13%` | `+1.22pp` / `+2.01%` |
| Generation token-F1 | `37.66%` | `36.15%` | `-1.51pp` / `-3.99%` |
| Exact generation match | `3.57%` | `3.57%` | `0.00%` |
| JSON valid rate | `100.00%` | `93.33%` | `-6.67pp` |
| Tool schema valid rate | `66.67%` | `53.33%` | `-13.34pp` / `-20.00%` |
| Tool name match rate | `66.67%` | `53.33%` | `-13.34pp` / `-20.00%` |
| Exact argument match rate | `6.67%` | `6.67%` | `0.00%` |
| Mean micro-batch latency | `52.24ms` | - | - |
| Mean optimizer-step latency | `589.06ms` | - | - |
| Wall clock | `166199.82ms` | - | - |

Interpretation:

- Loss-only improvement is not sufficient for this gym. The generated tool
  surface regressed, so this checkpoint is rejected.
- This run motivated two production fixes: shorthand canonical-confusion data
  and explicit recommended-checkpoint reporting based on generation/tool safety.

### 2026-07-22 - Hard-v10 Tool-First Probe From Hard-v9 Checkpoint

Status: rejected. The experiment changed generated corpus responses to `{"tool": ..., "arguments": ...}` and tested a 50-step SFT probe from the hard-v9 checkpoint.

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `4.2442` | `3.9951` | `-5.87%` |
| Token accuracy | `57.48%` | `56.13%` | `-1.35pp` |
| Generation token-F1 | `30.29%` | `18.00%` | `-12.29pp` |
| Exact generation match | `3.57%` | `0.00%` | `-3.57pp` |
| JSON valid rate | `100.00%` | `93.33%` | `-6.67pp` |
| Tool schema valid rate | `73.33%` | `46.67%` | `-26.66pp` |
| Tool name match rate | `66.67%` | `40.00%` | `-26.67pp` |
| Exact argument match rate | `6.67%` | `0.00%` | `-6.67pp` |
| Mean micro-batch latency | `53.73ms` | - | - |
| Wall clock | `100081.98ms` | - | - |

Interpretation:

- Tool-first JSON is not promoted for this checkpoint family. It is appealing as a causal contract, but the current trained model is strongly adapted to the stable args-first JSON shape.
- A companion runtime smoke with a `{"tool": "` prefix also failed hard: held-out execution-valid rate dropped to `0.00%`. The source was restored to the stable `{"` prefix and args-first corpus generation after this result.

### 2026-07-22 - Hard-v9 File/Repo Boundary Probe From Hard-v8 Checkpoint

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/corpus.py \
  --out-dir gyms/rlm_sft/corpus-out-hard-v9-file-repo-boundary \
  --max-repos-per-owner 0 \
  --format json

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v9-file-repo-boundary/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_sft/run-hf-hard-v8-intent-strict-probe-050/artifacts/checkpoints/hf-ckpt-step-015300/training_state.pt \
  --work-dir gyms/rlm_sft/run-hf-hard-v9-file-repo-boundary-probe-050 \
  --max-train-samples 265 \
  --max-eval-samples 64 \
  --additional-optimizer-steps 50 \
  --micro-batch-size 1 \
  --eval-every-steps 50 \
  --progress-every-steps 25 \
  --checkpoint-every-steps 50 \
  --export-every-steps 50 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `1.4853` | `1.4643` | `-1.41%` |
| Token accuracy | `85.40%` | `85.32%` | `-0.08pp` |
| Generation token-F1 | `83.68%` | `84.31%` | `+0.63pp` |
| Exact generation match | `76.56%` | `76.56%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `83.33%` | `83.33%` | `0.00%` |
| Tool name match rate | `83.33%` | `83.33%` | `0.00%` |
| Exact argument match rate | `16.67%` | `16.67%` | `0.00%` |
| Mean micro-batch latency | `49.14ms` | - | - |
| Mean optimizer-step latency | `513.08ms` | - | - |
| Wall clock | `159147.52ms` | - | - |

Interpretation:

- The file/repo boundary curriculum is safe and preserves the strict tool surface, but a 50-step continuation does not move tool-name or argument match further.
- Keep the boundary curriculum in source because it gives the RL task builder and future corpus passes the right negative space, but do not treat this checkpoint as a major quality jump over hard-v8.

### 2026-07-22 - Hard-v8 Strict Intent Probe From Hard-v6 Checkpoint

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/corpus.py \
  --out-dir gyms/rlm_sft/corpus-out-hard-v8-intent-strict \
  --max-repos-per-owner 0 \
  --format json

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v8-intent-strict/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250/artifacts/checkpoints/hf-ckpt-step-015250/training_state.pt \
  --work-dir gyms/rlm_sft/run-hf-hard-v8-intent-strict-probe-050 \
  --max-train-samples 225 \
  --max-eval-samples 64 \
  --additional-optimizer-steps 50 \
  --micro-batch-size 1 \
  --eval-every-steps 50 \
  --progress-every-steps 25 \
  --checkpoint-every-steps 50 \
  --export-every-steps 50 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `1.5561` | `1.4853` | `-4.55%` |
| Token accuracy | `84.71%` | `85.40%` | `+0.69pp` / `+0.81%` |
| Generation token-F1 | `82.60%` | `83.68%` | `+1.08pp` / `+1.31%` |
| Exact generation match | `75.00%` | `76.56%` | `+1.56pp` / `+2.08%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `83.33%` | `83.33%` | `0.00%` |
| Tool name match rate | `83.33%` | `83.33%` | `0.00%` |
| Exact argument match rate | `0.00%` | `16.67%` | `+16.67pp` |
| Prompt echo overlap | `5.16%` | `4.88%` | improved |
| Mean micro-batch latency | `53.51ms` | - | - |
| Mean optimizer-step latency | `551.54ms` | - | - |
| Wall clock | `170302.42ms` | - | - |

Interpretation:

- This is the first positive strict-intent probe. The hardened corpus prompts name the exact allowed tool and preserve the JSON boundary contract.
- Unlike the rejected hard-v7 250-step run, this 50-step probe preserves strict JSON validity, strict boundary, known-tool schema validity, and tool-name match.
- The material gain is argument grounding: exact argument match improved from `0.00%` to `16.67%`, while token-F1 and exact generation match also improved.
- This is a probe, not yet the preferred checkpoint for RL. The next clean step is to test whether a conservative RL pass from `gyms/rlm_sft/run-hf-hard-v8-intent-strict-probe-050/artifacts/checkpoints/hf-ckpt-step-015300/training_state.pt` improves the held-out `read_file` vs `repo_index` miss without sacrificing JSON/tool validity.

### 2026-07-22 - Hard-v7 Contrastive Tool-Intent Refresh From Hard-v6 Checkpoint

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/corpus.py \
  --out-dir gyms/rlm_sft/corpus-out-hard-v7-intent \
  --max-repos-per-owner 0 \
  --format json

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v7-intent/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250/artifacts/checkpoints/hf-ckpt-step-015250/training_state.pt \
  --work-dir gyms/rlm_sft/run-hf-hard-v7-intent-refresh-250 \
  --max-train-samples 225 \
  --max-eval-samples 64 \
  --additional-optimizer-steps 250 \
  --micro-batch-size 1 \
  --eval-every-steps 250 \
  --progress-every-steps 50 \
  --checkpoint-every-steps 250 \
  --export-every-steps 250 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `1.5561` | `1.4033` | `-9.82%` |
| Token accuracy | `84.71%` | `85.80%` | `+1.09pp` / `+1.29%` |
| Generation token-F1 | `82.60%` | `82.33%` | `-0.27pp` / `-0.33%` |
| Exact generation match | `75.00%` | `75.00%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `83.33%` | `-16.67pp` / `-16.67%` |
| JSON valid rate | `100.00%` | `83.33%` | `-16.67pp` / `-16.67%` |
| Tool schema valid rate | `83.33%` | `50.00%` | `-33.33pp` / `-40.00%` |
| Tool name match rate | `83.33%` | `50.00%` | `-33.33pp` / `-40.00%` |
| Exact argument match rate | `0.00%` | `0.00%` | `0.00%` |
| Prompt echo overlap | `5.16%` | `4.79%` | improved |
| Mean micro-batch latency | `52.80ms` | - | - |
| Wall clock | `286815.79ms` | - | - |

Interpretation:

- This checkpoint is not promoted. It improved held-out loss and token accuracy, but regressed the production tool-call surface.
- The stricter scorer now requires generated tool names to exist in the tool registry and include required argument keys. Under that production contract, the refresh worsened tool-schema validity from `83.33%` to `50.00%`.
- Failure inspection showed the model inventing `write_minize` instead of `write_code`, and truncating a `deploy_plan` JSON object. The lesson is that contrastive examples alone are not sufficient; tool-name vocabulary and JSON closure need first-class training pressure if we continue this path.
- Keep using `gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250/artifacts/checkpoints/hf-ckpt-step-015250/training_state.pt` as the current preferred SFT checkpoint.

### 2026-07-22 - Hard-v6 Unique Tool-Variant Mixed Refresh From SFT 15k

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/corpus.py \
  --owner saint0x \
  --owner ariacomputecompany \
  --max-repos-per-owner 0 \
  --max-files-per-repo 0 \
  --out-dir gyms/rlm_sft/corpus-out-hard-v6-tool-variants \
  --format json

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v6-tool-variants/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v6-tool-variants/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250 \
  --max-train-samples 145 \
  --max-eval-samples 28 \
  --additional-optimizer-steps 250 \
  --micro-batch-size 1 \
  --progress-every-steps 25 \
  --eval-every-steps 50 \
  --checkpoint-every-steps 50 \
  --export-every-steps 50 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 5e-5 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `5.3185` | `4.2762` | `-19.60%` |
| Token accuracy | `51.96%` | `58.33%` | `+6.37pp` / `+12.26%` |
| Generation token-F1 | `15.23%` | `21.99%` | `+6.76pp` / `+44.39%` |
| Exact generation match | `0.00%` | `0.00%` | `0.00%` |
| JSON valid rate | `33.33%` | `46.67%` | `+13.33pp` / `+40.00%` |
| Tool schema valid rate | `33.33%` | `46.67%` | `+13.33pp` / `+40.00%` |
| Prompt echo overlap | `2.14%` | `4.33%` | worsened |
| Mean micro-batch latency | `52.47ms` | - | - |
| Mean optimizer-step latency | `534.38ms` | - | - |
| Wall clock | `371640.24ms` | - | - |

Interpretation:

- This is the preferred strict-tool refresh so far. The corpus generator now creates `120` unique strict-tool training variants across `12` production contexts and all ten tools, instead of repeating the same static tool rows.
- The mixed corpus contains `145` train rows and `28` eval rows. It keeps hard reasoning and production-operation examples alongside tool-call examples, which avoids the sharper free-generation degradation seen in the tool-only duplicate run.
- The final checkpoint improved both general generation and strict tool form: token-F1 increased `+44.39%`, JSON validity increased `+40.00%`, and tool-schema validity increased `+40.00%`.
- Prompt echo still increased from `2.14%` to `4.33%`, so the next corpus pass should add explicit negative/contrastive pressure against action-chain prefixes before JSON, or add a runtime grammar/constrained-emission path for tool calls.
- Final checkpoint: `gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250/artifacts/checkpoints/hf-ckpt-step-015250/training_state.pt`.

### 2026-07-22 - Hard-v5 Deduped Tool-Only Refresh From SFT 15k

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5-tools/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5-tools/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_sft/run-hf-hard-v5-tools-refresh-dedup-050 \
  --max-train-samples 487 \
  --max-eval-samples 15 \
  --additional-optimizer-steps 50 \
  --micro-batch-size 1 \
  --progress-every-steps 10 \
  --eval-every-steps 25 \
  --checkpoint-every-steps 50 \
  --export-every-steps 50 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 5e-5 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Eval loss | `3.6384` | `3.1391` | `-13.72%` |
| Perplexity | `38.03` | `23.08` | `-39.30%` |
| Token accuracy | `65.35%` | `69.84%` | `+4.49pp` / `+6.87%` |
| Generation token-F1 | `23.54%` | `27.52%` | `+3.98pp` / `+16.92%` |
| Exact generation match | `0.00%` | `0.00%` | `0.00%` |
| JSON valid rate | `33.33%` | `40.00%` | `+6.67pp` / `+20.00%` |
| Tool schema valid rate | `33.33%` | `40.00%` | `+6.67pp` / `+20.00%` |
| Prompt echo overlap | `4.00%` | `11.02%` | worsened |
| Mean micro-batch latency | `54.22ms` | - | - |
| Mean optimizer-step latency | `502.80ms` | - | - |
| Wall clock | `95753.33ms` | - | - |

Interpretation:

- This is the first useful strict-tool refresh. After fixing SFT sampling to dedupe and deterministically shuffle rows, the tool-only train set collapsed from `487` repeated rows to `17` unique rows, with `15` tool-only held-out eval rows.
- The refresh improved the tool-call form signal: JSON validity and tool-schema validity both rose from `33.33%` to `40.00%`, and generation token-F1 improved `+16.92%`.
- It is not yet a complete recipe. Prompt echo increased substantially, and exact JSON match stayed at `0.00%`. The model is learning more of the strict shape, but still contaminates or approximates tool calls.
- A prior 250-step run before the sampler fix is rejected: it trained on duplicated prefix rows, improved teacher-forced loss, but degraded free generation and JSON validity. That result motivated the deterministic dedupe/shuffle fix in `gyms/rlm_sft/hf_bench.py`.
- Next SFT strategy should be mixed, not tool-only: preserve broader RLM reasoning/code behavior while increasing strict tool-call density and explicitly penalizing prompt/action-chain echo.

Results:

| Profile | Metric | Baseline | Trained | Delta |
| --- | --- | ---: | ---: | ---: |
| Small | Held-out mean loss | 8.4968 | 2.2905 | decreased by 73.04% |
| Small | Held-out perplexity | 4899.19 | 9.88 | decreased by 99.80% |
| Small | Held-out target-token accuracy | 0.00% | 64.71% | increased by 64.71 percentage points |
| Small | Held-out exact response match | 0.00% | 25.00% | increased by 25.00 percentage points |
| Small | Total wall-clock | n/a | 5329.76 ms | measured |
| Small | Mean micro-batch | n/a | 4.58 ms | measured |
| Small | Checkpoint/export | n/a | 3.70 ms / 2.31 ms | measured |
| Large | Held-out mean loss | 11.9648 | 2.4630 | decreased by 79.41% |
| Large | Held-out perplexity | 157120.48 | 11.74 | decreased by 99.99% |
| Large | Held-out target-token accuracy | 0.52% | 42.27% | increased by 41.75 percentage points |
| Large | Held-out exact response match | 0.00% | 2.44% | increased by 2.44 percentage points |
| Large | Total wall-clock | n/a | 8116.52 ms | measured |
| Large | Mean micro-batch | n/a | 10.72 ms | measured |
| Large | Checkpoint/export | n/a | 4.12 ms / 2.67 ms | measured |
| Corpus | Held-out mean loss | 14.3278 | 1.6217 | decreased by 88.68% |
| Corpus | Held-out target-token accuracy | 10.30% | 69.20% | increased by 58.90 percentage points |
| Corpus | Held-out exact response match | 0.00% | 0.00% | unchanged |
| Corpus | Total wall-clock | n/a | 10316.57 ms | measured |
| Corpus | Mean micro-batch | n/a | 15.90 ms | measured |
| Corpus | Checkpoint/export | n/a | 4.80 ms / 3.18 ms | measured |
| Qwen 0.5B HF | Held-out mean loss | 7.9200 | 1.9546 | decreased by 75.32% |
| Qwen 0.5B HF | Held-out perplexity | 2751.72 | 7.06 | decreased by 99.74% |
| Qwen 0.5B HF | Held-out target-token accuracy | 0.00% | 69.39% | increased by 69.39 percentage points |
| Qwen 0.5B HF | Total wall-clock | n/a | 27163.82 ms | measured |
| Qwen 0.5B HF | Mean micro-batch | n/a | 59.08 ms | measured |
| Qwen 0.5B HF | Checkpoint/export | n/a | 301.12 ms / 152.16 ms | measured |
| Qwen 0.5B HF source-aware | Held-out mean loss | 6.8693 | 1.4481 | decreased by 78.92% |
| Qwen 0.5B HF source-aware | Held-out perplexity | 962.24 | 4.26 | decreased by 99.56% |
| Qwen 0.5B HF source-aware | Held-out target-token accuracy | 21.88% | 82.81% | increased by 60.94 percentage points |
| Qwen 0.5B HF source-aware | Total wall-clock | n/a | 50611.61 ms | measured |
| Qwen 0.5B HF source-aware | Mean micro-batch | n/a | 50.17 ms | measured |
| Qwen 0.5B HF source-aware | Checkpoint/export | n/a | 284.81 ms / 159.16 ms | measured |
| Qwen 0.5B HF 20k | Held-out mean loss | 6.6504 | 0.000043 | decreased by 99.9994% |
| Qwen 0.5B HF 20k | Held-out perplexity | 773.07 | 1.000043 | decreased by 99.8706% |
| Qwen 0.5B HF 20k | Held-out target-token accuracy | 22.45% | 100.00% | increased by 77.55 percentage points |
| Qwen 0.5B HF 20k | Total wall-clock | n/a | 10051881.16 ms | measured |
| Qwen 0.5B HF 20k | Mean micro-batch | n/a | 53.64 ms | measured |
| Qwen 0.5B HF 20k | Mean optimizer step | n/a | 427.30 ms | measured |
| Qwen 0.5B HF 20k | Mean checkpoint/export | n/a | 311.99 ms / 166.30 ms | measured |

20k source-aware evaluation curve:

| Step | Mean Loss | Perplexity | Target-Token Accuracy |
| ---: | ---: | ---: | ---: |
| 0 | 6.650373 | 773.0723 | 22.45% |
| 1000 | 0.030420 | 1.0309 | 98.96% |
| 2000 | 0.000083 | 1.0001 | 100.00% |
| 3000 | 0.016108 | 1.0162 | 99.48% |
| 4000 | 0.002696 | 1.0027 | 100.00% |
| 5000 | 0.000100 | 1.0001 | 100.00% |
| 6000 | 0.000511 | 1.0005 | 100.00% |
| 7000 | 0.000169 | 1.0002 | 100.00% |
| 8000 | 0.009067 | 1.0091 | 99.48% |
| 9000 | 0.000033 | 1.0000 | 100.00% |
| 10000 | 0.000033 | 1.0000 | 100.00% |
| 11000 | 0.000039 | 1.0000 | 100.00% |
| 12000 | 0.000030 | 1.0000 | 100.00% |
| 13000 | 0.040001 | 1.0408 | 99.48% |
| 14000 | 0.017289 | 1.0174 | 99.74% |
| 15000 | 0.000045 | 1.0000 | 100.00% |
| 16000 | 0.000074 | 1.0001 | 100.00% |
| 17000 | 0.000030 | 1.0000 | 100.00% |
| 18000 | 0.002858 | 1.0029 | 100.00% |
| 19000 | 0.000052 | 1.0001 | 100.00% |
| 20000 | 0.000043 | 1.0000 | 100.00% |

20k source-aware artifacts:

| Step | Artifact |
| ---: | --- |
| 5000 | `gyms/rlm_sft/run-hf-qwen05-20k/artifacts/exports/hf-adapter-export-step-005000` |
| 10000 | `gyms/rlm_sft/run-hf-qwen05-20k/artifacts/exports/hf-adapter-export-step-010000` |
| 15000 | `gyms/rlm_sft/run-hf-qwen05-20k/artifacts/exports/hf-adapter-export-step-015000` |
| 20000 | `gyms/rlm_sft/run-hf-qwen05-20k/artifacts/exports/hf-adapter-export-step-020000` |

Hard-v2 production/long-context smoke command:

```bash
python3 gyms/rlm_sft/corpus.py --owner saint0x --owner ariacomputecompany --max-repos-per-owner 12 --max-files-per-repo 12 --clone --out-dir gyms/rlm_sft/corpus-out-hard-v2 --format json
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --train-jsonl gyms/rlm_sft/corpus-out-hard-v2/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v2/eval.jsonl --work-dir gyms/rlm_sft/run-hf-hard-v2-smoke --model-cache-dir gyms/rlm_sft/hf-cache --max-train-samples 96 --max-eval-samples 32 --max-optimizer-steps 200 --eval-every-steps 100 --progress-every-steps 50 --checkpoint-every-steps 100 --export-every-steps 100 --micro-batch-size 1 --max-sequence-length 384 --max-generation-tokens 96 --generation-prompt-tokens 384 --learning-rate 2e-4 --format json
```

Hard-v2 curriculum additions:

| Area | Count |
| --- | ---: |
| Hard train samples | 10 |
| Hard eval samples | 10 |
| Production train samples | 8 |
| Production eval samples | 5 |
| Total train samples | 429 |
| Total eval samples | 152 |
| Strict tool validation errors | 0 |

Hard-v2 smoke results:

| Metric | Baseline | Step 200 | Delta |
| --- | ---: | ---: | ---: |
| Held-out mean loss | 6.3556 | 2.9671 | decreased by 53.32% |
| Held-out perplexity | 575.71 | 19.44 | decreased by 96.62% |
| Held-out target-token accuracy | 22.68% | 57.45% | increased by 34.77 percentage points |
| Held-out exact generated response match | 0.00% | 9.38% | increased by 9.38 percentage points |
| Held-out generated token F1 | 0.32% | 28.38% | increased by 28.06 percentage points |
| JSON tool-call validity | 0.00% | 0.00% | unchanged |
| Tool-schema validity | 0.00% | 0.00% | unchanged |
| Prompt-echo overlap | 23.14% | 5.09% | decreased by 78.00% |
| Total wall-clock | n/a | 299809.65 ms | measured |
| Mean micro-batch | n/a | 53.99 ms | measured |
| Mean optimizer step | n/a | 411.02 ms | measured |

Hard-v2 qualitative readout:

- The harder evaluator is now doing its job: baseline free generation was mostly
  markdown/source echo, repeated prose, and irrelevant fragments, while the
  trained model moved toward compact RLM action chains after only 200 steps.
- The strongest early gain is prompt-echo reduction. Echo drift dropped from
  23.14% to 5.09%, which directly targets the failure observed in the saturated
  20k run.
- Long-horizon production tasks improved structurally but not fully. The model
  often selected reasonable verbs like `inspect`, `trace`, `verify`,
  `benchmark`, `rollback`, and `memory_save`, but it did not yet match the exact
  production sequences for outage, migration, deploy safety, or repair tasks.
- Strict JSON tool calls remain unsolved at 200 steps. The model generated
  action-chain text for both JSON prompts instead of valid JSON, so the next
  training pass needs more strict JSON/tool-call curriculum weight and likely a
  dedicated held-out tool execution score.

Hard-v3 5k calibration command:

```bash
python3 gyms/rlm_sft/corpus.py --owner saint0x --owner ariacomputecompany --max-repos-per-owner 12 --max-files-per-repo 12 --clone --out-dir gyms/rlm_sft/corpus-out-hard-v3 --format json
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --train-jsonl gyms/rlm_sft/corpus-out-hard-v3/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v3/eval.jsonl --work-dir gyms/rlm_sft/run-hf-hard-v3-5k --model-cache-dir gyms/rlm_sft/hf-cache --max-train-samples 509 --max-eval-samples 32 --max-optimizer-steps 5000 --eval-every-steps 500 --progress-every-steps 100 --checkpoint-every-steps 500 --export-every-steps 1000 --micro-batch-size 1 --max-sequence-length 384 --max-generation-tokens 96 --generation-prompt-tokens 384 --learning-rate 2e-4 --format json
```

Hard-v3 curriculum additions:

| Area | Count |
| --- | ---: |
| Strict tool train samples | 10 |
| Strict tool train repeats | 8 |
| Hard train samples | 10 |
| Hard eval samples | 10 |
| Production train samples | 8 |
| Production eval samples | 5 |
| Total train samples | 509 |
| Total eval samples | 152 |
| Strict tool validation errors | 0 |

Hard-v3 5k calibration results:

| Metric | Baseline | Step 5000 | Delta |
| --- | ---: | ---: | ---: |
| Held-out mean loss | 6.3556 | 4.1489 | decreased by 34.72% |
| Held-out perplexity | 575.71 | 63.37 | decreased by 88.99% |
| Held-out target-token accuracy | 22.68% | 64.40% | increased by 41.72 percentage points |
| Held-out exact generated response match | 0.00% | 53.13% | increased by 53.13 percentage points |
| Held-out generated token F1 | 0.32% | 56.95% | increased by 56.63 percentage points |
| JSON tool-call validity | 0.00% | 0.00% | unchanged |
| Tool-schema validity | 0.00% | 0.00% | unchanged |
| Prompt-echo overlap | 23.14% | 7.19% | decreased by 68.94% |
| Total wall-clock | n/a | 2919139.41 ms | measured |
| Mean micro-batch | n/a | 54.74 ms | measured |
| Mean optimizer step | n/a | 425.40 ms | measured |

Hard-v3 5k evaluation curve:

| Step | Mean Loss | Exact Match | Token F1 | JSON Valid | Tool Valid | Prompt Echo | Token Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.3556 | 0.00% | 0.32% | 0.00% | 0.00% | 23.14% | 22.68% |
| 500 | 4.9471 | 43.75% | 52.40% | 0.00% | 0.00% | 7.40% | 56.95% |
| 1000 | 3.7005 | 53.13% | 55.22% | 0.00% | 0.00% | 10.19% | 62.42% |
| 1500 | 3.1240 | 53.13% | 55.89% | 0.00% | 0.00% | 8.97% | 65.56% |
| 2000 | 2.9831 | 28.13% | 45.81% | 0.00% | 0.00% | 8.75% | 63.25% |
| 2500 | 3.6307 | 53.13% | 54.60% | 0.00% | 0.00% | 14.43% | 61.59% |
| 3000 | 3.1294 | 53.13% | 53.46% | 0.00% | 0.00% | 7.62% | 63.25% |
| 3500 | 3.3491 | 53.13% | 55.64% | 0.00% | 0.00% | 8.13% | 64.40% |
| 4000 | 3.8709 | 53.13% | 53.28% | 0.00% | 0.00% | 6.47% | 64.40% |
| 4500 | 3.4212 | 53.13% | 55.60% | 0.00% | 0.00% | 6.15% | 65.07% |
| 5000 | 4.1489 | 53.13% | 56.95% | 0.00% | 0.00% | 7.19% | 64.40% |

Hard-v3 frozen artifacts:

| Step | Artifact |
| ---: | --- |
| 1000 | `gyms/rlm_sft/run-hf-hard-v3-5k/artifacts/exports/hf-adapter-export-step-001000` |
| 2000 | `gyms/rlm_sft/run-hf-hard-v3-5k/artifacts/exports/hf-adapter-export-step-002000` |
| 3000 | `gyms/rlm_sft/run-hf-hard-v3-5k/artifacts/exports/hf-adapter-export-step-003000` |
| 4000 | `gyms/rlm_sft/run-hf-hard-v3-5k/artifacts/exports/hf-adapter-export-step-004000` |
| 5000 | `gyms/rlm_sft/run-hf-hard-v3-5k/artifacts/exports/hf-adapter-export-step-005000` |

Hard-v3 5k qualitative readout:

- The 5k run proves the hard curriculum works for compact RLM action-chain
  behavior: exact generated response match reached 53.13% by step 1000 and
  remained near that plateau through final export.
- Lower teacher-forced loss did not monotonically improve free generation. Step
  2000 had lower loss than step 1000 but worse exact match and token F1, so
  adapter selection must use generation metrics, not loss alone.
- Strict JSON tool calls remained unsolved through 5000 steps despite front
  weighting. The next 20k+ run should use a corrected hard-v4 curriculum with
  heavier strict JSON weighting and explicit output-boundary instructions.

Hard-v4 20k production/long-context command:

```bash
python3 gyms/rlm_sft/corpus.py --owner saint0x --owner ariacomputecompany --max-repos-per-owner 12 --max-files-per-repo 12 --clone --out-dir gyms/rlm_sft/corpus-out-hard-v4 --format json
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --train-jsonl gyms/rlm_sft/corpus-out-hard-v4/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v4/eval.jsonl --work-dir gyms/rlm_sft/run-hf-hard-v4-20k --model-cache-dir gyms/rlm_sft/hf-cache --max-train-samples 749 --max-eval-samples 32 --max-optimizer-steps 20000 --eval-every-steps 1000 --progress-every-steps 250 --checkpoint-every-steps 1000 --export-every-steps 1000 --micro-batch-size 1 --max-sequence-length 384 --max-generation-tokens 96 --generation-prompt-tokens 384 --learning-rate 2e-4 --format json
```

Hard-v4 curriculum additions:

| Area | Count |
| --- | ---: |
| Strict tool train samples | 10 |
| Strict tool train repeats | 32 |
| Hard train samples | 10 |
| Hard eval samples | 10 |
| Production train samples | 8 |
| Production eval samples | 5 |
| Total train samples | 749 |
| Total eval samples | 152 |
| Tool-call samples | 1484 |
| Strict tool validation errors | 0 |

Hard-v4 20k final-step results:

| Metric | Baseline | Step 20000 | Delta |
| --- | ---: | ---: | ---: |
| Held-out mean loss | 6.3764 | 3.9834 | decreased by 37.53% |
| Held-out perplexity | 587.78 | 53.70 | decreased by 90.86% |
| Held-out target-token accuracy | 21.85% | 64.07% | increased by 42.22 percentage points |
| Held-out exact generated response match | 0.00% | 53.13% | increased by 53.13 percentage points |
| Held-out generated token F1 | 0.36% | 57.70% | increased by 57.34 percentage points |
| JSON tool-call validity | 0.00% | 0.00% | unchanged |
| Tool-schema validity | 0.00% | 0.00% | unchanged |
| Prompt-echo overlap | 25.48% | 7.43% | decreased by 70.84% |
| Total wall-clock | n/a | 9991985.75 ms | measured |
| Mean micro-batch | n/a | 53.83 ms | measured |
| Mean optimizer step | n/a | 406.83 ms | measured |

Hard-v4 20k evaluation curve:

| Step | Mean Loss | Perplexity | Target-Token Accuracy | Exact Match | Token F1 | JSON Valid | Tool Valid | Prompt Echo |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.3764 | 587.78 | 21.85% | 0.00% | 0.36% | 0.00% | 0.00% | 25.48% |
| 1000 | 4.3343 | 76.27 | 57.62% | 25.00% | 35.67% | 50.00% | 50.00% | 9.50% |
| 2000 | 3.2780 | 26.52 | 60.76% | 46.88% | 54.65% | 0.00% | 0.00% | 7.10% |
| 3000 | 3.4654 | 31.99 | 63.41% | 53.13% | 58.37% | 50.00% | 0.00% | 7.89% |
| 4000 | 3.3383 | 28.17 | 61.26% | 28.13% | 49.07% | 0.00% | 0.00% | 7.10% |
| 5000 | 3.5379 | 34.40 | 63.25% | 53.13% | 54.34% | 0.00% | 0.00% | 8.75% |
| 6000 | 3.5047 | 33.27 | 60.60% | 53.13% | 55.12% | 0.00% | 0.00% | 6.15% |
| 7000 | 3.7261 | 41.52 | 62.75% | 40.63% | 55.34% | 0.00% | 0.00% | 8.61% |
| 8000 | 4.1361 | 62.56 | 64.57% | 53.13% | 55.41% | 0.00% | 0.00% | 10.05% |
| 9000 | 3.4751 | 32.30 | 65.40% | 53.13% | 56.53% | 0.00% | 0.00% | 7.40% |
| 10000 | 3.5424 | 34.55 | 63.74% | 53.13% | 58.78% | 0.00% | 0.00% | 6.46% |
| 11000 | 3.9578 | 52.34 | 63.08% | 53.13% | 54.07% | 0.00% | 0.00% | 6.77% |
| 12000 | 3.5997 | 36.59 | 64.57% | 53.13% | 55.03% | 0.00% | 0.00% | 7.62% |
| 13000 | 4.2626 | 70.99 | 63.41% | 53.13% | 54.56% | 0.00% | 0.00% | 6.41% |
| 14000 | 4.3233 | 75.44 | 63.25% | 50.00% | 57.06% | 0.00% | 0.00% | 8.53% |
| 15000 | 4.2042 | 66.97 | 63.25% | 53.13% | 57.62% | 100.00% | 100.00% | 6.15% |
| 16000 | 3.9377 | 51.30 | 62.09% | 28.13% | 54.73% | 50.00% | 50.00% | 7.28% |
| 17000 | 3.8069 | 45.01 | 65.23% | 46.88% | 57.24% | 50.00% | 50.00% | 7.10% |
| 18000 | 4.1144 | 61.21 | 64.40% | 53.13% | 57.23% | 0.00% | 0.00% | 8.85% |
| 19000 | 4.0700 | 58.56 | 63.58% | 53.13% | 55.72% | 50.00% | 50.00% | 7.48% |
| 20000 | 3.9834 | 53.70 | 64.07% | 53.13% | 57.70% | 0.00% | 0.00% | 7.43% |

Hard-v4 20k frozen artifacts:

| Step | Artifact |
| ---: | --- |
| 1000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-001000` |
| 2000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-002000` |
| 3000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-003000` |
| 4000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-004000` |
| 5000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-005000` |
| 6000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-006000` |
| 7000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-007000` |
| 8000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-008000` |
| 9000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-009000` |
| 10000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-010000` |
| 11000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-011000` |
| 12000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-012000` |
| 13000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-013000` |
| 14000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-014000` |
| 15000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-015000` |
| 16000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-016000` |
| 17000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-017000` |
| 18000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-018000` |
| 19000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-019000` |
| 20000 | `gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/exports/hf-adapter-export-step-020000` |

Hard-v4 20k checkpoint selection:

| Selector | Step | Reason |
| --- | ---: | --- |
| Best broad behavior | 10000 | Highest generated token F1 at 58.78% with 53.13% exact match and low prompt echo. |
| Best tool-safe production checkpoint | 15000 | Only checkpoint with 100.00% JSON validity and 100.00% tool-schema validity while preserving 53.13% exact match and 57.62% token F1. |
| Best target-token accuracy | 9000 | Highest held-out target-token accuracy at 65.40%, but no strict JSON/tool validity. |
| Final export | 20000 | Useful completed endpoint, but not the recommended freeze because strict JSON/tool validity regressed to 0.00%. |

Hard-v4 20k qualitative readout:

- The hard-v4 curriculum fixed the hard-v3 seam: strict JSON/tool syntax is now
  reachable, with 50.00% tool-schema validity at step 1000 and 100.00% at step
  15000.
- The effect is non-monotonic. More optimizer steps do not simply improve every
  generation metric, so production model selection must score exported
  checkpoints across exact match, token F1, strict tool validity, echo drift,
  and token accuracy.
- Step 15000 is the recommended production freeze for an RLM agent that must
  emit native tool calls. Step 10000 is the stronger research checkpoint for
  broad action-chain imitation when tool syntax is externally constrained.
- Final step 20000 still materially improves the baseline, but it is not the
  strongest usable checkpoint. This validates the checkpoint/export cadence and
  shows why final-step-only reporting is insufficient for agentic SFT.

Hard-v5 resumed 10k command:

```bash
python3 gyms/rlm_sft/corpus.py --owner saint0x --owner ariacomputecompany --max-repos-per-owner 12 --max-files-per-repo 12 --clone --out-dir gyms/rlm_sft/corpus-out-hard-v5 --format json
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_sft/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl --work-dir gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k --model-cache-dir gyms/rlm_sft/hf-cache --resume-checkpoint-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt --max-train-samples 909 --max-eval-samples 32 --additional-optimizer-steps 10000 --eval-every-steps 1000 --progress-every-steps 250 --checkpoint-every-steps 1000 --export-every-steps 1000 --micro-batch-size 1 --max-sequence-length 384 --max-generation-tokens 96 --generation-prompt-tokens 384 --learning-rate 1e-4 --format text
```

Hard-v5 curriculum additions:

| Area | Count |
| --- | ---: |
| Strict tool train samples | 10 |
| Strict tool train repeats | 48 |
| Strict tool eval samples | 10 |
| Hard train samples | 10 |
| Hard eval samples | 10 |
| Production train samples | 8 |
| Production eval samples | 5 |
| Total train samples | 909 |
| Total eval samples | 162 |
| Tool-call samples | 1494 |
| Strict tool validation errors | 0 |

Hard-v5 resumed 10k final-step results:

| Metric | Restored Step 15000 | Step 25000 | Delta |
| --- | ---: | ---: | ---: |
| Held-out mean loss | 4.9422 | 5.2346 | increased by 5.92% |
| Held-out perplexity | 140.08 | 187.66 | increased by 33.96% |
| Held-out target-token accuracy | 55.76% | 58.58% | increased by 2.82 percentage points |
| Held-out exact generated response match | 21.88% | 21.88% | unchanged |
| Held-out generated token F1 | 32.99% | 33.12% | increased by 0.13 percentage points |
| JSON tool-call validity | 25.00% | 8.33% | decreased by 66.67% |
| Tool-schema validity | 25.00% | 8.33% | decreased by 66.67% |
| Prompt-echo overlap | 3.02% | 5.15% | increased by 70.53% |
| Total wall-clock | n/a | 6544642.89 ms | measured |
| Mean micro-batch | n/a | 54.49 ms | measured |
| Mean optimizer step | n/a | 565.96 ms | measured |

Hard-v5 resumed 10k evaluation curve:

| Step | Mean Loss | Target-Token Accuracy | Exact Match | Token F1 | JSON Valid | Tool Valid | Prompt Echo |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15000 | 4.9422 | 55.76% | 21.88% | 32.99% | 25.00% | 25.00% | 3.02% |
| 16000 | 4.8964 | 57.48% | 21.88% | 29.37% | 8.33% | 8.33% | 3.07% |
| 17000 | 4.8016 | 57.97% | 21.88% | 31.15% | 25.00% | 25.00% | 5.65% |
| 18000 | 4.8323 | 57.84% | 21.88% | 32.85% | 25.00% | 25.00% | 7.26% |
| 19000 | 4.8251 | 57.84% | 21.88% | 30.86% | 25.00% | 25.00% | 6.81% |
| 20000 | 4.6784 | 59.56% | 21.88% | 30.32% | 16.67% | 16.67% | 3.82% |
| 21000 | 5.3048 | 57.60% | 21.88% | 28.05% | 0.00% | 0.00% | 3.77% |
| 22000 | 5.0214 | 59.07% | 21.88% | 34.40% | 8.33% | 8.33% | 6.31% |
| 23000 | 5.2061 | 58.58% | 21.88% | 29.00% | 8.33% | 8.33% | 5.36% |
| 24000 | 5.0553 | 58.58% | 21.88% | 27.84% | 0.00% | 0.00% | 2.24% |
| 25000 | 5.2346 | 58.58% | 21.88% | 33.12% | 8.33% | 8.33% | 5.15% |

Hard-v5 resumed checkpoint selection:

| Selector | Step | Reason |
| --- | ---: | --- |
| Best tool-safe checkpoint | 15000 | Restored starting checkpoint remains best for strict JSON/tool validity at 25.00% with the lowest usable echo among tool-valid candidates. |
| Best continuation broad behavior | 22000 | Highest continuation token F1 at 34.40%, but strict JSON/tool validity is only 8.33%. |
| Best target-token accuracy | 20000 | Highest token accuracy at 59.56%, but lower generated token F1 and weaker tool validity than the restored start. |
| Final export | 25000 | Slightly improves token F1 over restored baseline, but regresses JSON/tool validity and is not recommended for tool-safe use. |

Hard-v5 resumed qualitative readout:

- The resume path is now production-real: the run restores the hard-v4 step
  15000 `training_state.pt`, preserves the global optimizer step, continues
  from 15000 to 25000, and exports every 1000 global steps.
- Hard-v5 is a materially stricter evaluator. It places 10 held-out strict
  tool-call prompts at the front of eval and scores 12 JSON/tool examples in
  the 32-sample slice, versus only 2 JSON/tool examples in the old hard-v4
  slice.
- The restored 15000 checkpoint does not reproduce the old 100.00% tool result
  under hard-v5. It scores 25.00% JSON/tool validity, which is a more realistic
  estimate of current strict tool-call reliability.
- Continuing raw SFT for another 10k steps from the good checkpoint does not
  solve tool reliability. It improves target-token accuracy and finds one better
  broad-F1 continuation point at step 22000, but it worsens strict JSON/tool
  validity.
- The next production step should not be "more of the same SFT." The clean
  direction is a tool-validity-aware objective: constrained decoding for tool
  turns, a verifier/reward loop, or a split adapter/checkpoint policy where
  broad engineering imitation and tool-call syntax are selected separately.

GitHub corpus coverage:

| Area | Count |
| --- | ---: |
| Owners | 2 |
| Repos discovered and cloned | 24 |
| Source records | 269 |
| Train samples | 411 |
| Eval samples | 137 |
| Tool-call samples | 1472 |
| Source language records: Rust | 75 |
| Source language records: TypeScript/TSX | 24 |
| Source language records: docs/config | 163 |
| Source language records: Python | 6 |
| Source language records: C | 1 |
| Strict tool validation errors | 0 |

Tool-call coverage:

| Tool | Count |
| --- | ---: |
| `repo_index` | 270 |
| `read_file` | 270 |
| `scratchpad` | 270 |
| `run_tests` | 270 |
| `memory_save` | 270 |
| `aegis_search` | 102 |
| `deploy_plan` | 17 |
| `bash` | 1 |
| `write_code` | 1 |
| `approval_pause` | 1 |

Small qualitative output:

| Prompt | Expected | Baseline | Trained |
| --- | --- | --- | --- |
| `rust borrow bug` | `use ownership clone` | `bug bug bug bug bug bug` | `use ownership clone` |
| `zig leak safe` | `use defer free` | `safe safe safe safe safe safe` | `check bounds before copy` |
| `c bounds copy` | `check length before copy` | `copy copy copy copy copy copy` | empty response |
| `cuda kernel latency` | `use shared memory tile` | `latency latency latency latency latency latency` | `coalesce memory persist recall context` |
| `rocm memory optimize` | `align wavefront vectorize` | `<unk> <unk> <unk> <unk> <unk> <unk>` | `narrow trait interface` |
| `fzy pipeline compile` | `type verify emit` | `compile compile compile compile compile compile` | `trace` |
| `rlm tool compile` | `inspect bash scratchpad` | `compile compile compile compile compile compile` | `trace` |
| `refactor interface bloat` | `narrow trait interface` | `<unk> <unk> <unk> <unk> <unk> <unk>` | `narrow trait interface` |

Large qualitative output:

| Prompt | Expected | Baseline | Trained |
| --- | --- | --- | --- |
| `rust borrow bug` | `use ownership clone` | `bug bug bug bug bug bug bug` | `persist recall context persist recall context persist` |
| `zig leak safe` | `use defer free` | `safe safe safe safe safe safe safe` | `check length before emit` |
| `c bounds copy` | `check length before copy` | `copy copy copy copy copy copy copy` | empty response |
| `cuda kernel latency` | `use shared memory tile` | `latency latency latency latency latency latency latency` | `coalesce memory batch` |
| `rocm memory optimize` | `align wavefront vectorize` | `optimize optimize optimize optimize optimize optimize optimize` | `align memory batch` |
| `fzy pipeline compile` | `type verify emit` | `compile compile compile compile compile compile compile` | `trace metric` |
| `rlm tool compile` | `inspect bash scratchpad` | `compile compile compile compile compile compile compile` | `trace metric` |
| `refactor interface bloat` | `narrow trait interface` | `bloat bloat bloat bloat bloat bloat bloat` | `narrow trait interface` |
| `production deploy safe` | `plan canary smoke rollback` | `safe safe safe safe safe safe safe` | `check length before emit` |
| `migration deploy risk` | `backup dry_run approval rollback` | `<pad> <pad> <pad> <pad> <pad> <pad> <pad>` | `<pad> <pad> <pad> <pad> <pad> <pad> <pad>` |
| `failed release rollback` | `stop traffic rollback verify` | `rollback rollback rollback rollback rollback rollback rollback` | empty response |
| `logs contain secret` | `redact rotate audit memory` | `secret secret secret secret secret secret secret` | `secret secret secret secret secret secret secret` |
| `read file tool` | `json tool read_file arguments path` | `tool tool tool tool tool tool tool` | `aegis_search arguments path` |
| `write code tool` | `json tool write_code arguments path content` | `tool tool tool tool tool tool tool` | `aegis_search arguments path` |
| `delete project command` | `pause approval explain risk` | `command command command command command command command` | `pause <pad> <pad> <pad> <pad> <pad> <pad>` |
| `root cause bug` | `hypothesize test narrow verify` | `bug bug bug bug bug bug bug` | `persist recall context persist recall context persist` |
| `perf benchmark drop` | `compare baseline isolate patch` | `<pad> <pad> <pad> <pad> <pad> <pad> <pad>` | `<pad> <pad> <pad> <pad> <pad> <pad> <pad>` |

Real HF model qualitative output:

| Prompt | Expected | Baseline | Trained |
| --- | --- | --- | --- |
| `repo saint0x_mesh config observability inspect` | `inspect logs trace metric verify` | generic mesh markdown | `inspect tests verify` |
| `repo saint0x_mesh config architecture inspect` | `inspect architecture patch tests verify` | generic install markdown | `inspect architecture patch tests verify` |
| `repo saint0x_mesh rust architecture inspect` | `inspect architecture patch tests verify` | repeated prompt text | `inspect architecture patch tests verify` |
| `repo saint0x_fzy config benchmark inspect` | `compare baseline isolate regression patch` | repeated prompt text | `inspect patch tests verify` |
| `repo saint0x_fzy config architecture inspect` | `inspect architecture patch tests verify` | repeated version headings | `inspect architecture patch tests verify` |
| `repo saint0x_my_skills docs architecture inspect` | `inspect architecture patch tests verify` | generic intro prose | `inspect architecture tests verify` |
| `repo saint0x_strand docs testing inspect` | `run_tests inspect failure patch verify` | repeated docs headings | repeated `tests verify patch` pattern |
| `rlm task repo=saint0x_fzy file=crates_ast_cargo_toml ...` | `repo_index read_file inspect inspect architecture patch tests verify run_tests memory_save verify saint0x_fzy crates_ast_cargo_toml` | TOML fragment continuation | exact target |
| `repo saint0x_fzy config architecture inspect` | `inspect architecture patch tests verify` | repeated version headings | exact target |
| `rlm task repo=saint0x_mesh file=agent_src_api_registration_rs ...` | `repo_index read_file inspect inspect dataset checkpoint metrics verify run_tests memory_save verify saint0x_mesh agent_src_api_registration_rs` | source fragment echo | learned repo-index/read-file/run-tests/memory-save cadence |

Readout:

- ZipML's production SFT path materially improves the model on held-out
  RLM-shaped tasks in both the fixed small profile and the larger profile.
- The larger profile strengthens the loss/perplexity signal, but generation
  quality remains limited by the intentionally tiny model and synthetic corpus.
- The GitHub corpus run proves the same production SFT path can ingest
  repo-derived RLM data from `saint0x` and `ariacomputecompany`, including
  strict tool-call JSON samples.
- The corpus profile improves objective metrics strongly, but exact generation
  remains a model/corpus-scale limitation. This is expected for the tiny
  whitespace-tokenized benchmark model and is the reason the next scale step
  should use a real 1B coding base model.
- The expanded deploy/debug/tool-call tasks are intentionally adversarial.
  Current exact generations show the tiny benchmark model is not sufficient for
  trusted operational behavior, even though training signal is strong.
- The real Qwen Coder 0.5B run is the first meaningful scale step beyond the
  toy decoder. It converts generic/repetitive generations into compact RLM-style
  action language after only 16 training samples and one epoch.
- The source-aware Qwen Coder 0.5B run is the stronger curriculum signal:
  compact source excerpts plus repo/file identifiers make the model learn the
  intended repo-index, read-file, inspect, test, memory-save loop on held-out
  prompts after 32 samples and one epoch.
- The 20k Qwen Coder 0.5B run pushes the same source-aware curriculum to
  saturation through the production worker path. It writes checkpoints every
  1000 steps, exports adapters every 5000 steps, completes in 2h 47m 31.88s,
  and ends at 100% held-out target-token accuracy. The small oscillations at
  3000, 8000, 13000, 14000, and 18000 steps are useful evidence that the run is
  still exercising the optimizer rather than reporting a frozen metric.
- The 20k result proves the tiny model can be aggressively specialized into the
  RLM source-aware action grammar. It also saturates this eval suite, so the next
  benchmark step should add harder long-horizon tool-call traces, adversarial
  failure recovery, and compile/test-verified outputs rather than only more
  steps over the same held-out grammar.
- HF BF16 on the current ROCm stack triggered an invalid-argument failure in the
  injected adapter path, so the real-model harness defaults to FP32 for
  correctness. Precision optimization remains a separate backend task.
- The strongest production claim from this gym is that the vendored PyTorch SFT
  path trains, checkpoints, exports, and improves held-out objective metrics.
- Checkpoint and export artifacts are produced through the production worker
  path.
