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
python3 gyms/rlm_sft/corpus.py --owner saint0x --owner ariacomputecompany --max-repos-per-owner 12 --max-files-per-repo 12 --clone --out-dir gyms/rlm_sft/corpus-out-clone-v2
PYTHONPATH=python python3 gyms/rlm_sft/bench.py --profile corpus --train-jsonl gyms/rlm_sft/corpus-out-clone-v2/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-clone-v2/eval.jsonl --work-dir gyms/rlm_sft/run-corpus-v2 --format json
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
- Large profile now includes production deploy, rollback, incident debugging,
  secret handling, dangerous-command approval, reasoning, and strict tool-call
  cases.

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

GitHub corpus coverage:

| Area | Count |
| --- | ---: |
| Owners | 2 |
| Repos discovered and cloned | 24 |
| Source records | 269 |
| Train samples | 208 |
| Eval samples | 69 |
| Tool-call samples | 877 |
| Source language records: Rust | 75 |
| Source language records: TypeScript/TSX | 24 |
| Source language records: docs/config | 163 |
| Strict tool validation errors | 0 |

Tool-call coverage:

| Tool | Count |
| --- | ---: |
| `read_file` | 270 |
| `run_tests` | 270 |
| `memory_save` | 270 |
| `aegis_search` | 38 |
| `deploy_plan` | 26 |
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
- The strongest production claim from this gym is that the vendored PyTorch SFT
  path trains, checkpoints, exports, and improves held-out objective metrics.
- Checkpoint and export artifacts are produced through the production worker
  path.
