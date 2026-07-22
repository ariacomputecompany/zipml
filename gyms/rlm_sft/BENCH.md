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

## Latest Run

Command:

```bash
PYTHONPATH=python python3 gyms/rlm_sft/bench.py --format json
```

Environment:

- Machine: GMK AMD Strix Halo, WSL Linux runtime
- Runtime path: vendored PyTorch SFT worker through `TrainerWorkerRuntime`
- Model shape: tiny decoder-only transformer, LoRA adapter on `lm_head`
- Corpus: 18 RLM/systems/GPU/FZY training pairs, 8 held-out eval pairs
- Schedule: 20 epochs, micro-batch size 3, 120 optimizer steps, learning rate 0.10

Results:

| Metric | Baseline | Trained | Delta |
| --- | ---: | ---: | ---: |
| Held-out mean loss | 8.4968 | 2.2905 | decreased by 73.04% |
| Held-out perplexity | 4899.19 | 9.88 | decreased by 99.80% |
| Held-out target-token accuracy | 0.00% | 64.71% | increased by 64.71 percentage points |
| Held-out exact response match | 0.00% | 25.00% | increased by 25.00 percentage points |
| Total wall-clock | n/a | 5852.38 ms | measured |
| Start session | n/a | 4156.77 ms | measured |
| Mean micro-batch | n/a | 5.14 ms | measured |
| p95 micro-batch | n/a | 6.55 ms | measured |
| Mean optimizer step | n/a | 4.61 ms | measured |
| p95 optimizer step | n/a | 3.24 ms | measured |
| Checkpoint write | n/a | 3.77 ms | measured |
| Export publish | n/a | 2.64 ms | measured |

Qualitative output:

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

Readout:

- ZipML's production SFT path materially improves the model on held-out
  RLM-shaped tasks in a sub-6-second run.
- The strongest signal is loss/perplexity collapse plus target-token accuracy.
- Exact generation is improved but still limited by the intentionally tiny model
  and closed-vocabulary benchmark shape.
- Checkpoint and export artifacts are produced through the production worker
  path.
