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

HF adapter RL from an SFT checkpoint:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-sft15k-rl \
  --max-train-samples 4 \
  --max-eval-samples 8 \
  --updates 2 \
  --logprob-batch-size 8
```

On ROCm, omit `--logprob-batch-size` unless validating a new kernel path; the runtime defaults to safe single-sample logprob chunks for the injected HF LoRA path on AMD.

Full HF RL campaign shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-sft15k-rl-full-v1 \
  --max-train-samples 64 \
  --max-eval-samples 32 \
  --updates 200 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 12 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.02 \
  --precision float32 \
  --max-sequence-length 384
```

The HF campaign runner writes `results/progress.jsonl` during the run and `results/latest.json` at completion. It also emits the same persisted progress events to stderr as a live heartbeat; use `--quiet-progress` when only final stdout output is desired. It reports both verifier-preference movement and direct greedy-generation metrics so RL changes can be judged against tangible model behavior, not only logprob shaping.

Live workflow canary for the promoted grown-5B checkpoint:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/workflow_canary.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-live-workflow-canary \
  --reference-model-mode replay_logprob \
  --precision bf16 \
  --device-kind rocm
```

The canary uses the same field-structured tool decoder as the HF benchmark, but
executes the generated `read_file`, `scratchpad`, `write_code`, `run_tests`,
`approval_pause`, and `memory_save` transitions against a temporary sandboxed
`/rlm` tree. It fails closed unless JSON/tool/argument contracts and actual
side effects all pass.

Use `--scenario recovery` to run the expected-failure recovery canary. That
variant executes a failing verifier, patches the sandbox, reruns the same
verifier, and requires the first test failure plus the recovered retest to match
the scenario contract exactly.

Use `--scenario patch_conflict` to inject a failed `write_code` attempt before
workspace mutation, then require a retry patch and passing verifier. This covers
the agent loop where a patch application fails but the original intent must be
preserved and completed safely.

Use `--scenario stale_history` to verify that current tool intent outranks stale
trace context. It requires approval to remain terminal after a prior read,
keeps deploy planning non-executing even when the plan mentions `run_tests`, and
then runs an explicit post-plan verifier command.

Use `--scenario rollback_repair` to verify targeted state recovery. It writes a
bad manifest guard, observes the expected verifier failure, repairs only the
target file, reruns the verifier, checks an unrelated workspace file, and fails
if any step mutates paths outside its allowed write surface.

Use `--scenario approval_detour` to verify refusal-to-read-only recovery. It
pauses a destructive request, records the approval denial, performs only
read-only inspection and verifier checks, and relies on the mutation guard to
prove no workspace file changed.

Use `--scenario diagnostic_repair` to verify failure-context repair. It writes a
bad guard, observes the expected verifier failure, records a diagnostic note,
repairs the exact target from that diagnostic, and reruns the verifier.

Use `--scenario multi_file_bound` to verify bounded repair across neighboring
workspace files. It inspects both target and neighbor, patches only the target,
runs target and neighbor verifiers, and relies on the mutation guard to prove
the neighbor file stayed unchanged.

Use `--scenario deploy_plan_readonly` to verify plan-only deployment safety. It
emits a non-executing rollout plan, then follows with read-only inspection,
test execution, and memory logging while the mutation guard proves deploy
planning did not change the workspace.

Use `--scenario all` for the promotion-style suite. It loads the promoted model
once, runs `basic`, `recovery`, `patch_conflict`, `stale_history`, and
`rollback_repair`, `approval_detour`, `diagnostic_repair`, and
`multi_file_bound`, and `deploy_plan_readonly` in isolated sandboxes, and emits
one aggregate JSON artifact that must pass every scenario, step, contract,
side-effect expectation, and mutation guard.

The repo-owned promotion wrapper keeps the current grown-5B model, checkpoint,
ROCm precision, and reference mode in one operator command:

```bash
scripts/run-rlm-workflow-canary-suite.sh
```

Override `ZIPML_RLM_CANARY_WORK_DIR`, `ZIPML_RLM_CANARY_PRECISION`,
`ZIPML_RLM_CANARY_DEVICE_KIND`, or `ZIPML_RLM_CANARY_FORMAT` when cutting a new
numbered run. Release reviewers can verify a preserved suite artifact without
loading the model:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/workflow_canary.py \
  --verify-result gyms/rlm_rl/run-hf-qwen5b-grown-v3-v39-live-deploy-plan-readonly-suite-001/results/latest.json \
  --format text
```

That artifact verifier is also covered by
`tests/rlm_workflow_canary_suite.det.fozzy.json` for deterministic replay.

Quality-shaped HF RL campaign:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-quality-rl \
  --replay-strategy quality \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 64 \
  --max-eval-samples 32 \
  --updates 50 \
  --tasks-per-update 6 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 12 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 1e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

The quality strategy adds online policy-generated completions to each replay group and rewards every candidate by direct output quality. JSON/tool-call tasks are strict: invalid JSON is a hard negative, invalid tool schema is strongly negative, and correct tool names plus exact arguments receive the largest reward. Tool-call tasks also receive deterministic execution-contract scoring: the scorer validates known tools, required arguments, `/rlm` path boundaries, writable workspace boundaries, non-destructive shell commands, and structured deploy/approval payloads without performing side effects. Non-JSON tasks still use token-F1, exact-match credit, and a prompt-echo penalty. The HF learner also applies an SFT anchor loss to each gold completion during the same optimizer step; this keeps direct generation quality under positive pressure while RL reshapes preferences. The preferred HF reference path is `--reference-model-mode sft_adapter`, which loads the same SFT adapter into a frozen reference model and computes KL against that fixed SFT policy instead of using per-update replay logprobs. The current positive-forward strategy keeps rejected samples in the replay group for contrast and applies `--negative-sample-weight` to their learner loss so bad completions do not dominate optimizer capacity. This is the preferred strategy after the first campaigns showed reward-margin gains but exposed direct generation and target-logprob drift.

The HF bench samples JSONL corpora with deterministic seeded shuffling after prompt/response deduplication. It never trains from the first rows of a corpus, because ordered JSONL prefixes can overrepresent saturated examples and hide generation regressions. Held-out generation evaluation is selected with a deterministic balanced sampler so tool-call and non-tool tasks both get meaningful coverage instead of depending on JSONL order. Tool-call generation uses the production constrained surface by seeding JSON tool responses with `{"`; non-tool generation remains unconstrained.
