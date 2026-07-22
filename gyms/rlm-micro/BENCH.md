# RLM Micro-Gym Bench

This file records production-shaped short-loop results for the ZipML RLM
micro-gym. The goal is to prove a small policy can materially improve inside a
strict local agent/tool contract using ZipML's vendored PyTorch runtime.

## 2026-07-21: AMD ROCm Vendored Torch SFT

Command:

```bash
gyms/rlm-micro/run.sh --steps 320 --batch-size 16 --device auto --max-new-tokens 40 --perf-profile observe
```

Runtime:

- Device: `cuda` through ROCm/HIP on GMK
- Model size: 1,016,800 parameters
- Training wall time: 3.220961 seconds
- Training throughput: 99.349224 steps/second

Result:

| Metric | Baseline | Post-SFT | Change |
| --- | ---: | ---: | ---: |
| Exact pass rate | 0.000000 | 1.000000 | +1.000000 |
| Tool-shape pass rate | 0.000000 | 1.000000 | +1.000000 |
| Required-token rate | 0.225962 | 1.000000 | +342.552288% |
| Mean score | 0.200000 | 1.000000 | +400.000000% |
| Mean loss | 5.429779 | 0.006700 | -99.876606% |
| Perplexity | 228.098804 | 1.006723 | -99.558646% |
| Mean generation latency | 0.033138s | 0.018319s | -44.719054% |
| Generation throughput | 988.925648 tok/s | 946.202271 tok/s | -4.320181% |

Held-out eval split:

| Metric | Baseline | Post-SFT |
| --- | ---: | ---: |
| Eval exact pass rate | 0.000000 | 1.000000 |
| Eval tool-shape pass rate | 0.000000 | 1.000000 |
| Eval required-token rate | 0.318182 | 1.000000 |
| Eval mean score | 0.238750 | 1.000000 |

Interpretation:

The micro-gym is doing its job as a fast reality check. The model learns the RLM
tool-call contract and task response shapes in seconds through the vendored
PyTorch runtime. This does not prove broad coding competence; it proves the
post-training loop can materially move a small model inside the exact harness
contract we care about.
