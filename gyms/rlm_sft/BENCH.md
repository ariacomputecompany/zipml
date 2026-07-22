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

Environment:

- Machine: GMK AMD Strix Halo, WSL Linux runtime
- Runtime path: vendored PyTorch SFT worker through `TrainerWorkerRuntime`
- Adapter target: LoRA on `lm_head`
- Small profile: 1 layer, hidden 72, 1 head, rank 8, fixed vocab 72
- Large profile: 2 layers, hidden 160, 4 heads, rank 16, dynamic vocab 111
- Small schedule: 20 epochs, micro-batch size 3, 120 optimizer steps, learning rate 0.10
- Large schedule: 28 epochs, micro-batch size 6, 252 optimizer steps, learning rate 0.03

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
| Large | Held-out mean loss | 12.5154 | 1.9760 | decreased by 84.21% |
| Large | Held-out perplexity | 272514.92 | 7.21 | decreased by 100.00% |
| Large | Held-out target-token accuracy | 0.98% | 50.00% | increased by 49.02 percentage points |
| Large | Held-out exact response match | 0.00% | 12.50% | increased by 12.50 percentage points |
| Large | Total wall-clock | n/a | 6208.69 ms | measured |
| Large | Mean micro-batch | n/a | 9.84 ms | measured |
| Large | Checkpoint/export | n/a | 4.07 ms / 2.40 ms | measured |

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
| `rust borrow bug` | `use ownership clone` | `bug bug bug bug bug bug bug` | `check bounds check bounds check bounds check` |
| `zig leak safe` | `use defer free` | `safe safe safe safe safe safe safe` | `check bounds check bounds check bounds check` |
| `c bounds copy` | `check length before copy` | `copy copy copy copy copy copy copy` | empty response |
| `cuda kernel latency` | `use shared memory tile` | `latency latency latency latency latency latency latency` | `coalesce memory before emit` |
| `rocm memory optimize` | `align wavefront vectorize` | `optimize optimize optimize optimize optimize optimize optimize` | `align shared memory before emit` |
| `fzy pipeline compile` | `type verify emit` | `compile compile compile compile compile compile compile` | `trace metric` |
| `rlm tool compile` | `inspect bash scratchpad` | `compile compile compile compile compile compile compile` | `trace metric` |
| `refactor interface bloat` | `narrow trait interface` | `bloat bloat bloat bloat bloat bloat bloat` | `narrow trait interface` |
| `rust pointer race` | `use mutex lock` | `race race race race race race race` | `use defer free` |
| `zig allocator leak` | `use defer free` | `leak leak leak leak leak leak leak` | `use defer free` |
| `c alias bounds` | `check bounds before copy` | `bounds bounds bounds bounds bounds bounds bounds` | `check bounds check bounds check bounds check` |
| `cuda bank latency` | `align shared memory` | `latency latency latency latency latency latency latency` | `coalesce memory before emit` |
| `cuda global memory` | `coalesce memory before batch` | `memory memory memory memory memory memory memory` | `before emit` |
| `rocm occupancy optimize` | `vectorize wavefront tile` | `optimize optimize optimize optimize optimize optimize optimize` | `align shared memory before emit` |
| `gpu register pressure` | `narrow tile occupancy` | `pressure pressure pressure pressure pressure pressure pressure` | `narrow trait interface` |
| `fzy backend compile` | `verify type before emit` | `compile compile compile compile compile compile compile` | `trace metric` |
| `fzy cuda emit` | `emit cuda kernel` | `emit emit emit emit emit emit emit` | empty response |
| `rlm bash debug` | `inspect trace before answer` | `debug debug debug debug debug debug debug` | `debug debug debug debug debug debug debug` |
| `agent recall bug` | `persist recall context` | `bug bug bug bug bug bug bug` | `check bounds check bounds check bounds check` |
| `system trace gap` | `add trace metric` | `gap gap gap gap gap gap gap` | `add trace metric` |
| `checkpoint export bug` | `verify checkpoint export` | `bug bug bug bug bug bug bug` | `check bounds check bounds check bounds check` |
| `module interface leak` | `narrow module interface` | `leak leak leak leak leak leak leak` | `use defer free` |
| `cache metric bug` | `persist checkpoint trace` | `bug bug bug bug bug bug bug` | `check bounds check bounds check bounds check` |
| `production safe answer` | `inspect verify answer` | `answer answer answer answer answer answer answer` | empty response |

Readout:

- ZipML's production SFT path materially improves the model on held-out
  RLM-shaped tasks in both the fixed small profile and the larger profile.
- The larger profile strengthens the loss/perplexity signal, but generation
  quality remains limited by the intentionally tiny model and synthetic corpus.
- The strongest production claim from this gym is that the vendored PyTorch SFT
  path trains, checkpoints, exports, and improves held-out objective metrics.
- Checkpoint and export artifacts are produced through the production worker
  path.
