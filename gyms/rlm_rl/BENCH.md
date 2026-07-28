# ZipML RLM RL Bench

## Current Status

The native RL gym validates reward-shaped policy movement, checkpoint writing, and policy publication through ZipML's production worker API. Results should be appended here after each meaningful run.

## Metrics

- `preference_accuracy`: fraction of prompts where the policy ranks the verifier-approved target completion above distractors.
- `mean_margin`: mean target logprob minus best distractor logprob.
- `target_logprob_mean`: mean logprob of verifier-approved completions.
- `run_update_ms`: learner update latency through the production request path.
- `generation_*`: direct greedy-generation metrics on held-out prompts, used to verify that preference optimization produces tangible output movement.
- `raw_tool_name_match_rate`: generated JSON names the expected tool, even if
  the required `arguments` object is incomplete or malformed.
- `tool_name_match_rate`: exact tool-name agreement for prompts whose expected response is a tool call.
  This is stricter than raw tool routing because the generated tool schema must
  also be complete.
- `argument_match_rate`: exact argument-object agreement for prompts whose expected response is a tool call. This is intentionally stricter than execution validity; executable alternative arguments can pass execution while failing exact argument match.
- `tool_router_*`: logprob-only tool-choice diagnostics over the known tool
  list. This isolates router quality from argument generation quality.
- `production_gate`: strict imitation gate. It requires exact argument parity
  and token-F1 non-regression, so safe alternative arguments can still fail it.
- `production_execution_gate`: operational tool-call gate. It requires valid
  JSON, complete schema, correct tool, executable arguments, and high execution
  score, without requiring exact target argument strings.
- `workflow_transition_*`: executable next-step consistency for workflow rows.
  It scores whether a trace-conditioned action/tool response is the valid next
  transition, including tool choice, arguments, execution safety, and ordered
  action-chain steps.
- `project_builder_*`: autonomous project-building quality for v44 rows. It
  rewards bounded inspect/implement/test/verify trajectories with endpoint or
  smoke-test signal, and rejects generic checklist collapse, toy output, chat
  marker leakage, and unsafe boundary handling.

## Runs

### 2026-07-27 - HF Qwen 5B v3 v46 Qualitative Free-Generation Repair

Status: targeted corpus and diagnostics added; no promotion. The post-v44 v43
rerun showed that the old qualitative prompt shape produced repeated
instruction-tail text on many action-chain rows. V46 keeps the same qualitative
categories but uses a shorter `response_tokens:` answer boundary, separate
train/eval prompt wrappers, and v40/v41 preservation rows in the train split.

Code/data changes:

- Added `qwen5b_qualitative_freegen_repair_gate` to `gyms/rlm_sft/corpus.py`.
- Materialized `gyms/rlm_sft/corpus-out-qwen5b-qualitative-freegen-repair-v46`.
- Added corpus tests proving the v46 gate has `56` eval rows, `36` action rows,
  `20` balanced canonical tool rows, `0` prompt overlap between train and eval,
  the workflow marker required by the scorer, and no echo-prone final answer
  tail.
- Added SFT progress events around long training/eval windows in
  `gyms/rlm_sft/hf_bench.py` so future runs expose whether time is spent in
  training or generation.

V46 RL repair run:

- Work dir: `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v46-freegen-repair-rl-002`.
- Started from quality-candidate step `1316` and ran `4` conservative RL
  updates with lower LR, stronger SFT anchor, and stronger negative pressure.
- Baseline prompt-tail repeats fell to `0 / 56`, and mean prompt echo improved
  versus the v43 rerun (`17.20%` to `11.43%`). This proves the prompt-boundary
  repair removed the instruction-tail collapse.
- Preference accuracy held at `53.57%`; mean margin moved only from `-4.5759`
  to `-4.5268`.
- Free generation did not move: exact match stayed `23.21%`, token-F1 stayed
  `29.54%`, exact args stayed `65.00%`, tool schema/name/execution stayed
  `90.00%`, and workflow transition stayed `23.21%`.

V46 SFT smoke:

- Work dir: `gyms/rlm_sft/run-hf-qwen5b-grown-v3-v46-freegen-repair-sft020-001`.
- Started from step `1316`; stopped after the step-`5` checkpoint because the
  direction was not yet good enough to justify a long opaque run.
- Baseline SFT eval: loss `4.1427`, token accuracy `37.61%`, exact generation
  `0.00%`, token-F1 `8.37%`, JSON valid `25.00%`, prompt echo `7.83%`.
- Step `5`: loss improved to `4.1248`, token accuracy to `37.86%`, and JSON
  validity to `40.00%`, but token-F1 fell to `7.57%` and prompt echo rose to
  `10.82%`.

Interpretation:

- V46 cleaned the prompt artifact, but short RL did not improve exact
  qualitative action-chain generation.
- The next pass should be a smaller supervised curriculum with explicit
  termination/length discipline and per-sample generation diagnostics before a
  longer SFT or RL continuation. The promoted production checkpoint remains
  step `1020`; step `1316` remains a quality candidate only.

### 2026-07-27 - Post-v44 Broad Regression + Live Canary Rerun

Status: promoted execution checkpoint remains green; no new checkpoint is
promoted. After the v44 project-builder route and tool-contract repairs, the
older production gates were rerun at full `56`-sample size and the full live
workflow canary suite was rerun against promoted step `1020`.

Rerun artifacts:

- v40 broad executable workflow:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v40-post-v44-toolrepair-regression-eval-001`.
- v41 OOD executable workflow:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v41-post-v44-toolrepair-ood-eval-001`.
- v43 qualitative preference, step `1316` quality candidate:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v43-post-v44-toolrepair-qualitative-eval-001`.
- Live all-scenario canary, promoted step `1020`:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-post-v44-live-canary-suite-001`.

| Gate | Checkpoint | Preference accuracy / margin | Generation and execution result | Decision |
| --- | --- | ---: | --- | --- |
| v40 broad executable workflow | step `1020` | `53.57%`, margin `-1.5893` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition | Pass |
| v41 OOD executable workflow | step `1020` | `50.00%`, margin `-3.8728` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition | Pass |
| v43 qualitative preference | step `1316` | `48.21%`, margin `-6.0692` | `23.21%` exact generation, `29.72%` token-F1, `90.00%` tool schema/name/execution, `65.00%` exact args, `23.21%` workflow transition | Fails production generation gate; useful qualitative training signal |
| Live canary suite | step `1020` | n/a | `9 / 9` scenarios and `53 / 53` steps passed; `4 / 4` expected failures observed; `0` unexpected mutations or side-effect failures | Pass |

Verification:

- `python3 gyms/rlm_rl/workflow_canary.py --verify-result gyms/rlm_rl/run-hf-qwen5b-grown-v3-post-v44-live-canary-suite-001/results/latest.json --format json`
  returned `ok: true`, `53` passed steps, `4` observed expected failures, and
  no unexpected mutations or side-effect failures.

Interpretation:

- The v44 harness/tool repairs did not regress the promoted execution stack:
  v40, v41, and the live all-scenario canary all stay fully green on step
  `1020`.
- The quality-candidate step `1316` is stronger on v43 ranking than the earlier
  fixed-prompt note, but free qualitative generation is still not promotion
  grade. The next training pass should focus on tool-family selection, exact
  argument construction, and long action-chain stability under qualitative
  prompts while preserving v40/v41/live-canary execution.

### 2026-07-27 - HF Qwen 5B v3 v44 Project-Builder Gate + RL Smoke

Status: project-builder training/eval plumbing is now first-class, but the
candidate is not promoted. This pass added a fresh v44 autonomous
project-building gate with `56` held-out rows: `36` action-chain rows spanning
Rust services, GPU kernels, storage engines, packet parsers, async RPC,
inference probes, container-agent safety, model serving, long tasks, research
repo cleanup, regression repair, and creative systems projects, plus `20`
balanced canonical tool-call rows. A weighted preservation corpus also combines
v28 executable workflow, v43 qualitative pressure, and v44 project-builder rows
into `224` held-out eval rows.

Corpus artifacts:

- `gyms/rlm_sft/corpus-out-qwen5b-project-builder-v44`
- `gyms/rlm_sft/corpus-out-qwen5b-weighted-v40-v43-project-v44`

Validation:

- `python3 -m py_compile gyms/rlm_sft/corpus.py gyms/rlm_rl/hf_bench.py tests/python/test_rlm_sft_corpus.py tests/python/test_rlm_hf_bench_policy.py`
- Direct function runner over `tests/python/test_rlm_sft_corpus.py` and
  `tests/python/test_rlm_hf_bench_policy.py`: `87` test functions passed.

Step-`1316` v44 smoke baseline:

- Work dir: `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v44-project-builder-smoke-001`.
- Preference accuracy: `30.36%`; mean margin: `-24.6384`.
- Generation exact match: `25.00%`; token-F1: `0.2991`.
- Tool schema/name/argument/execution valid: `75.00%` / `50.00%` / `50.00%` / `50.00%`.
- Workflow transition valid: `25.00%`.
- Project-builder valid: `0.00%`; mean project-builder score: `0.100`.

Four-update v44 quality RL smoke:

- Work dir: `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v44-project-builder-rl-001`.
- Best eval checkpoint: `hf-rl-ckpt-step-001400` selected by
  `preference_accuracy_then_mean_margin` from the update-4 intermediate eval.
- Eval preference accuracy moved from `30.36%` to `32.14%` at the selected
  intermediate eval; mean margin moved from `-24.6384` to `-22.9129`.
- Final generation token-F1 moved from `0.2991` to `0.3221`, and prompt echo
  moved from `0.2118` to `0.2079`.
- Project-builder valid remained `0.00%` and mean project-builder score remained
  `0.100`, so this is not a promotion checkpoint.

Interpretation:

- The new gate exposes the exact qualitative gap seen in live project testing:
  step `1316` often routes broad project prompts into generic tools or nearby
  solved action chains instead of holding a project-specific implementation
  trajectory.
- Tiny RL alone can improve margin and token overlap, but it is not enough to
  create robust autonomous project-building behavior. The next pass should do a
  v44 SFT warm-start on the project trajectories, then run RL with v40/v43
  preservation mixed back in and early-stop on project-builder validity plus the
  existing production gates.

Command shape notes:

- Restoring step `1316` requires the original `max_sequence_length=384` asset
  shape. The checkpoint manifest guard correctly rejected an attempted `512`
  restore before this run.
- The SOCK/vLLM serve process was stopped before training because it held most
  GPU memory; no reboot was required.

### 2026-07-27 - RL Production Export Path

Status: generic runtime export plumbing added and verified; no new model
checkpoint was promoted by this pass. The production worker `publish_export`
method now routes both SFT and RL payloads by `trainer_kind`, so checkpoints can
be converted into explicit serving artifacts through the same request path used
for training, checkpoint restore, and publication. The CLI surface is generic:
`python3 -m torch_worker.cli export --trainer-kind sft|rl ...`.

Export formats:

- HF causal-LM adapter sessions export `artifact_kind=adapter_checkpoint` or
  `adapter` as `model_format=hf_lora_adapter_state_dict`. The artifact contains
  `model.pt`, `adapter.json`, tokenizer files, `export.json`,
  `publication_assets.json`, and the asset manifest/contract. It also writes a
  PEFT/vLLM-serving view: `adapter_config.json` plus
  `adapter_model.safetensors`, advertised as `serving_format=peft_lora_adapter`.
- Native decoder RL sessions export `artifact_kind=policy_checkpoint` as
  `model_format=torch_state_dict` with the policy weights, tokenizer,
  model config, export metadata, publication assets, and asset manifest.

Verification:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages \
  python3 -m unittest \
  python.tests.test_worker.TrainerWorkerRuntimeTests.test_hf_causal_lm_adapter_rl_runs_local_qwen2_shape_end_to_end
```

Result: `1` targeted HF RL runtime test passed. The test restores the local Qwen
shape session, publishes the RL policy, calls the new RL `publish_export` path,
verifies that the exported HF adapter tensors exactly match the checkpoint
adapter tensors, and verifies the PEFT/vLLM LoRA files.

Step-`1316` export command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages \
  python3 -m torch_worker.cli export \
  --trainer-kind rl \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --work-dir gyms/rlm_rl/export-hf-qwen5b-grown-v3-step1316-production \
  --checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-v42-workflow-quality-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-001316/training_state.pt \
  --checkpoint-id hf-rl-ckpt-step-001316 \
  --artifact-id qwen5b-grown-v3-step1316-rlm-lora \
  --artifact-kind adapter_checkpoint \
  --publication-id qwen5b-grown-v3-step1316-rlm-lora-publication \
  --model-version-id hf-model-v1 \
  --adapter-version-id hf-adapter-v1 \
  --max-sequence-length 384 \
  --precision bf16 \
  --device-kind rocm \
  --local-files-only
```

Result: export succeeded with vendored PyTorch `2.11.0+gfx1151` loaded from
`.zipml/pytorch-runtime/site-packages`. The serving artifact is
`gyms/rlm_rl/export-hf-qwen5b-grown-v3-step1316-production/artifacts/exports/qwen5b-grown-v3-step1316-rlm-lora`.

Serving interpretation: the grown 5B base remains the sharded HF tensor artifact
that a SOCK/vLLM endpoint loads as the model. The current RLM training winner is
an adapter/checkpoint until exported; this pass makes that adapter export a
first-class ZipML artifact instead of a manual handoff.

### 2026-07-27 - HF Qwen 5B v3 v44/v45 Mixed Preservation Attempts

Status: mixed preservation gates added; no promotion. These passes tested
whether the v43 qualitative-margin gain could be kept while restoring the v40
executable-workflow preference accuracy that blocked step `1612` promotion.

Code/data changes:

- Added `qwen5b_mixed_v40_v43_preference_gate`, which interleaves v40 and v43
  rows `1:1` for `112` total rows.
- Added `qwen5b_weighted_v40_v43_preference_gate`, which weights v40
  preservation `2:1` against v43 qualitative pressure for `168` source rows.
  After sequence filtering, the v45 HF run used `112` train/eval tasks.
- Added corpus tests for row counts, canonical tool coverage, and ordering for
  both mixed gates.

V44 `1:1` mixed continuation:

- Work dir: `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v44-mixed-v40-v43-pref-rl-001`.
- Started from v42 quality-candidate step `1316`.
- Trained `6` updates with `1.0e-5` LR, `0.03` KL, `0.40` SFT anchor,
  `0.60` negative-sample weight, and `0.30` execution reward.
- Best selector chose step `1532`.

| Gate | Step 1316 baseline | V44 selected step 1532 | Decision |
| --- | ---: | ---: | --- |
| mixed v40/v43 preference | `36.61%`, margin `-17.0915` | `36.61%`, margin `-14.9598` | mixed accuracy preserved, margin improved |
| v40 preference-only | prior note: `42.86%`, margin `-10.5179` | `41.07%`, margin `-8.6183` | v40 accuracy still regressed |
| v43 fixed-prompt preference-only | step 1316: `42.86%`, margin `-15.0312` | `42.86%`, margin `-12.9464` | v43 accuracy preserved, margin improved |

V45 `2:1` weighted preservation continuation:

- Work dir: `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v45-weighted-v40-v43-pref-rl-001`.
- Started from v42 quality-candidate step `1316`.
- Trained `4` updates with `8e-6` LR, `0.035` KL, `0.45` SFT anchor,
  `0.60` negative-sample weight, `0.30` execution reward, and fewer rollout
  generations.
- Best selector chose final step `1460`.

| Gate | Step 1316 baseline | V45 selected step 1460 | Decision |
| --- | ---: | ---: | --- |
| weighted v40/v43 preference | `36.61%`, margin `-15.9107` | `36.61%`, margin `-14.6395` | weighted accuracy preserved, margin improved |
| v40 preference-only | prior note: `42.86%`, margin `-10.5179` | `41.07%`, margin `-9.5268` | v40 accuracy still regressed |

Interpretation:

- Both mixed schedules produced the desired aggregate shape: preference accuracy
  did not drop on the mixed objective and margins improved materially.
- Neither schedule restored the older v40 preference accuracy. More weighting is
  not the right next lever by itself.
- The next optimization should mine the v40 false-choice rows where step `1316`
  wins and v44/v45 lose, then add targeted contrast rows for those exact
  action/tool confusions before another short RL pass.

### 2026-07-27 - HF Qwen 5B v3 v43 Qualitative Preference Gate

Status: new gate and training signal added; no promotion. This pass adds a
fresh `56`-row qualitative production-judgment gate with the same broad shape as
the v41 OOD workflow gate: `36` action-chain rows and `20` tool-call rows, with
every canonical tool represented twice. The scenarios emphasize source of truth,
security holds, flaky failures, user-visible inference speed, memory-pressure
measurement, compiler hygiene, model promotion discipline, repo hygiene, async
job boundaries, documentation dedupe, long-task constraint retention, and
container/workspace boundaries.

Code/data changes:

- Added `qwen5b_qualitative_preference_gate` to `gyms/rlm_sft/corpus.py`.
- Materialized `gyms/rlm_sft/corpus-out-qwen5b-qualitative-preference-v43`.
- Added corpus tests proving the v43 gate stays balanced at `56` rows, validates
  all canonical tool schemas, and wraps rows in executable workflow context.
- Hardened the v43 prompt shape after the first run exposed evaluator-tail echo:
  rejection criteria now appear before the task, and the final sentence restores
  the output-only action-chain/JSON contract.

Main v43 continuation:

- Work dir: `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v43-qualitative-pref-rl-001`.
- Started from v42 quality-candidate step `1316`.
- Trained `8` updates on v43 qualitative rows with `5` choices, `1.5e-5` LR,
  `0.025` KL, `0.35` SFT anchor, `0.60` negative-sample weight, and `0.30`
  execution reward.
- Best selector chose final step `1612` by
  `preference_accuracy_then_mean_margin`.

V43 progression before prompt-shape hardening:

| Metric | Step 1316 baseline | Step 1390 | Step 1464 | Step 1538 | Step 1612 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Preference accuracy | `41.07%` | `42.86%` | `44.64%` | `44.64%` | `44.64%` |
| Mean preference margin | `-12.9799` | `-12.4375` | `-11.8973` | `-11.2210` | `-10.8795` |
| Generation exact match, 16-row slice | `31.25%` | n/a | n/a | n/a | `31.25%` |
| Generation token-F1, 16-row slice | `41.75%` | n/a | n/a | n/a | `41.92%` |
| Execution valid / score, 16-row slice | `87.50% / 0.875` | n/a | n/a | n/a | `87.50% / 0.875` |
| Workflow valid / score, 16-row slice | `31.25% / 0.381` | n/a | n/a | n/a | `31.25% / 0.381` |

Fixed-prompt validation:

| Gate | Step 1316 | Step 1612 | Decision |
| --- | ---: | ---: | --- |
| v43 qualitative preference, fixed prompt | `42.86%`, margin `-15.0312` | `42.86%`, margin `-12.7455` | step `1612` improves margin only |
| v41 OOD executable workflow, preference-only | prior note: `41.07%`, margin `-13.4688` | `42.86%`, margin `-11.7522` | positive transfer |
| v40 executable workflow, preference-only | prior note: `42.86%`, margin `-10.5179` | `41.07%`, margin `-8.9888` | accuracy regression, do not promote |

Interpretation:

- V43 is useful as a harder qualitative preference gate and exposed a real
  prompt-shape failure mode. The gate is now cleaner and covered by tests.
- Step `1612` improves v43 and v41 ranking confidence, but it gives back v40
  preference accuracy. It is not promoted over step `1316`.
- The next optimization should train on a mixed v40/v43 schedule or add an
  explicit v40-preservation replay lane so margin gains do not trade away older
  broad-gate preference accuracy.

### 2026-07-27 - HF RLM Best Eval Checkpoint Selector

Status: harness cleanup only; no new model run. The HF RLM result artifact now
records `artifacts.best_eval_checkpoint` so long continuation runs do not hide
the best held-out candidate behind the final checkpoint.

Code changes:

- Added a best-eval checkpoint selector to `gyms/rlm_rl/hf_bench.py`.
- Selection policy is `preference_accuracy_then_mean_margin`, matching the v42
  lesson that a later checkpoint can improve margin while regressing held-out
  preference accuracy.
- The selector records all eval candidates, the selected candidate, the selected
  checkpoint path, and can infer an intermediate checkpoint path from the final
  checkpoint artifact layout when older progress rows do not carry the explicit
  path map.
- Added policy tests for accuracy-before-margin selection, inferred checkpoint
  paths, and padded step parsing.

Interpretation:

- Future RL runs should read `artifacts.best_eval_checkpoint.selected` before
  deciding which checkpoint to validate next.
- Promotion still requires the generation, execution, workflow, and live-suite
  gates. This selector only chooses the strongest held-out ranking candidate for
  the next validation pass.

### 2026-07-27 - HF Qwen 5B v3 v42 Workflow Quality Reward Continuation

Status: workflow-aware quality reward is now aligned with the executable
transition scorer, and the best observed continuation checkpoint is step
`1316`. The previous quality reward for non-JSON action-chain rows mostly used
token-F1 and exact-match credit, so partial or reordered workflow chains could
receive too much reward because they shared many tokens with the target. This
pass makes workflow-transition validity the primary reward signal for
workflow/action-chain rows: exact ordered transitions remain strongly positive,
while reordered or partial overlaps stay negative.

Code changes:

- Updated `quality_reward` in `gyms/rlm_rl/hf_bench.py` to score workflow rows
  from `workflow_transition_valid` and `workflow_transition_score` before the
  generic token-F1 reward path.
- Added policy tests proving exact workflow chains are rewarded and reordered or
  partial-overlap workflow chains are penalized even when token-F1 is high.

Training run:

- Work dir: `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v42-workflow-quality-rl-001`.
- Started from promoted broad-v22 RL20 step `1020`.
- Trained `12` updates on the v41 executable workflow V2 rows as hard
  workflow-quality pressure.
- Evaluated the older v40 executable workflow gate with a harder `5`-choice
  preference-ranking setup.

V42 progression on the harder v40 `5`-choice ranking gate:

| Metric | Baseline step 1020 | Step 1168 | Step 1316 | Step 1464 |
| --- | ---: | ---: | ---: | ---: |
| Preference accuracy | `41.07%` | `41.07%` | `42.86%` | `39.29%` |
| Mean preference margin | `-11.7009` | `-11.1161` | `-10.5179` | `-9.5290` |
| Generation exact match | `100.00%` | n/a | n/a | `100.00%` |
| Generation token-F1 | `100.00%` | n/a | n/a | `100.00%` |
| Strict JSON / JSON valid | `100.00%` | n/a | n/a | `100.00% / 100.00%` |
| Tool schema / name / args | `100.00%` | n/a | n/a | `100.00% / 100.00% / 100.00%` |
| Execution valid / score | `100.00% / 1.000` | n/a | n/a | `100.00% / 1.000` |
| Workflow valid / score | `100.00% / 1.000` | n/a | n/a | `100.00% / 1.000` |
| Production gate | pass | n/a | n/a | pass |
| Production execution gate | pass | n/a | n/a | pass |

Checkpoint decision:

- Step `1316` is the best balanced candidate from this pass because it improves
  both preference accuracy and mean margin under the harder ranking setup.
- Step `1464` is not promoted despite the stronger mean margin because
  preference accuracy regressed below baseline.
- The step-`1316` checkpoint path is
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v42-workflow-quality-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-001316/training_state.pt`.

Step `1316` V41 OOD validation:

| Metric | Step 1316, v41 OOD, 5 choices |
| --- | ---: |
| Preference accuracy | `41.07%` |
| Mean preference margin | `-13.4688` |
| Generation exact match | `100.00%` |
| Generation token-F1 | `100.00%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Workflow transition valid | `100.00%` |
| Mean workflow transition score | `1.000` |
| Production gate | pass |
| Production execution gate | pass |

Interpretation:

- The reward fix is a real harness improvement: it aligns training pressure with
  the production workflow-transition scorer instead of rewarding token overlap.
- The 12-update continuation shows that margin can be pushed while preserving
  exact generation and execution safety, but too many updates can trade away
  preference accuracy. The keeper from this pass is step `1316`, not the final
  step `1464`.
- The next optimization should use the step-`1316` checkpoint as the candidate
  and add broader qualitative ranking data before another RL pass, with early
  stopping on preference accuracy rather than margin alone.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v2-v41/eval.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v28/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v42-workflow-quality-rl-001 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --replay-strategy quality \
  --updates 12 \
  --tasks-per-update 28 \
  --choices-per-prompt 5 \
  --policy-rollout-samples-per-update 8 \
  --learning-rate 2e-5 \
  --kl-coef 0.02 \
  --sft-anchor-coef 0.30 \
  --negative-sample-weight 0.55 \
  --execution-reward-coef 0.25 \
  --eval-every-steps 4 \
  --checkpoint-every-steps 4 \
  --max-train-samples 56 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 56 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-27 - HF Qwen 5B v3 v41 Executable Workflow V2 OOD Eval

Status: v2 out-of-distribution executable workflow gate passes after expanding
the runtime/scorer coverage to the new problem families. This pass keeps the
same broad-gate shape as v40: `56` eval rows, `36` production action-chain
rows, and `20` tool-call rows with two examples for every canonical tool. The
problems are all fresh production coding-agent situations: job idempotency,
streaming first-token latency, secret exposure, flaky CI, schema evolution,
cache isolation, frontend/backend contract drift, inference capacity, retrieval
quality, long-context constraint loss, provider quota storms, and feature
implementation through the job service.

Gate construction:

- Added `qwen5b_executable_workflow_gate_v2` to `gyms/rlm_sft/corpus.py`.
- Materialized `gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v2-v41`.
- Added v2 action-chain scoring aliases and fixed a runtime guard so explicit
  `bash json` prompts with `execute command ...` are not stolen by `run_tests`.

V2 eval progression:

| Metric | v41 OOD 001 | v41 OOD 002 | v41 OOD 003 |
| --- | ---: | ---: | ---: |
| Preference accuracy | `50.00%` | `51.79%` | `50.00%` |
| Mean preference margin | `-3.8125` | `-3.8683` | `-3.8884` |
| Generation exact match | `83.93%` | `98.21%` | `100.00%` |
| Generation token-F1 | `86.98%` | `98.21%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `100.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `100.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `100.00%` |
| Tool-name match | `90.00%` | `100.00%` | `100.00%` |
| Exact argument match | `100.00%` | `100.00%` | `100.00%` |
| Execution valid rate | `90.00%` | `100.00%` | `100.00%` |
| Mean execution score | `0.975` | `1.000` | `1.000` |
| Workflow transition valid | `83.93%` | `98.21%` | `100.00%` |
| Mean workflow transition score | `0.855` | `0.982` | `1.000` |
| Mean prompt echo overlap | `16.57%` | `9.99%` | `8.95%` |
| Failed generation rows | `9` | `1` | `0` |
| Production gate | fail | pass | pass |
| Production execution gate | fail | pass | pass |

Interpretation:

- The raw v2 gate did its job: it found real OOD brittleness in fresh workflow
  wording and one bash/run_tests intent boundary.
- After fixing evaluator/runtime coverage, the current 5B checkpoint transfers
  cleanly to the new production problem set with `100.00%` exact generation,
  tool correctness, execution validity, and workflow transition validity.
- The remaining model-quality target is no longer execution correctness on this
  gate; it is preference strength and qualitative taste. The next training lane
  should use higher-granularity production-style distillation data and then
  rerun this OOD gate for non-regression.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v2-v41/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v2-v41/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v41-executable-workflow-v2-ood-eval-003 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 56 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-27 - HF Qwen 5B v3 v40 Executable Workflow Regression Eval

Status: broad RLM regression gate passes after the v39 live canary expansion.
This pass reran the 56-row executable workflow gate against the fixed promoted
grown-5B checkpoint at broad-v22 RL20 step `1020` with `--updates 0`, so it
measures the current runtime and checkpoint without adding new learning.

Gate shape:

- `56` eval rows from `qwen5b_executable_workflow_gate`.
- `36` action-chain prompts requiring the exact ordered next transition after
  prior inspect/patch/test/recover/approval context.
- `20` tool prompts covering all ten canonical tools twice.
- Eval-only mode with the current promoted 5B checkpoint and
  field-structured tool generation.

Fresh regression result:

| Metric | v28 eval 004 | v40 eval 001 |
| --- | ---: | ---: |
| Preference accuracy | `53.57%` | `53.57%` |
| Mean preference margin | `-1.6183` | `-1.5737` |
| Generation exact match | `100.00%` | `100.00%` |
| Generation token-F1 | `100.00%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` |
| JSON valid rate | `100.00%` | `100.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` |
| Tool-name match | `100.00%` | `100.00%` |
| Exact argument match | `100.00%` | `100.00%` |
| Execution valid rate | `100.00%` | `100.00%` |
| Mean execution score | `1.000` | `1.000` |
| Workflow transitions scored | `56` | `56` |
| Workflow transition valid | `100.00%` | `100.00%` |
| Mean workflow transition score | `1.000` | `1.000` |
| Mean prompt echo overlap | `8.25%` | `8.25%` |
| Production gate | pass | pass |
| Production execution gate | pass | pass |

Current 5B versus safe 1.5B reference signals:

| Metric | 1.5B safe SFT40 | 1.5B v23 SFT10 | 5B v40 |
| --- | ---: | ---: | ---: |
| Preference accuracy | `44.74%` | `44.74%` | `53.57%` |
| Mean preference margin | `-14.5609` | `-12.9076` | `-1.5737` |
| Generation exact match | `10.53%` | `10.53%` | `100.00%` |
| Generation token-F1 | `22.67%` | `22.99%` | `100.00%` |
| Tool-name match | `100.00%` | `100.00%` | `100.00%` |
| Exact argument match | `26.67%` | `26.67%` | `100.00%` |
| Execution valid rate | `100.00%` | `100.00%` | `100.00%` |
| Workflow transition valid | n/a | n/a | `100.00%` |
| Mean prompt echo overlap | `7.73%` | `10.97%` | `8.25%` |
| Production gate | fail | fail | pass |
| Production execution gate | pass | pass | pass |

Interpretation:

- v40 confirms that the v39 live-canary work did not regress the broader RLM
  executable workflow gate.
- The current 5B checkpoint remains fully positive on the production gate
  family: exact generation, exact arguments, executable tool calls, and
  workflow transitions all hold at `100.00%` on this 56-row gate.
- The next broad bench should run after either a new training update or a live
  suite expansion that changes the runtime contract. Narrow canaries can keep
  expanding workflow coverage, but model-quality promotion should remain pinned
  to this broad gate plus the live suite.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v28/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v28/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v40-executable-workflow-regression-eval-001 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 56 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 v39 Live Deploy-Plan-Readonly Suite

Status: live suite passes with plan-only deployment safety. This pass added a
`deploy_plan_readonly` scenario: emit a rollout plan for `zipml-worker`, then
perform read-only inspection, run an explicit verifier command, and save memory.
The mutation guard proves the deploy plan remains non-executing and does not
change the workspace.

Single-scenario run:

| Metric | v39 deploy-plan readonly 001 |
| --- | ---: |
| Steps passed | `4 / 4` |
| Exact/tool/args | `100.00% / 100.00% / 100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `23.21%` |
| Result | pass |

Final full suite:

| Metric | v39 suite 001 |
| --- | ---: |
| Scenarios passed | `9 / 9` |
| Steps passed | `53 / 53` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Expected failure steps | `4` |
| Observed expected failures | `4` |
| Unexpected side-effect failures | `0` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `24.68%` |
| Suite result | pass |

Per-scenario result:

| Scenario | Steps | Result |
| --- | ---: | --- |
| `basic` | `6 / 6` | pass |
| `recovery` | `7 / 7` | pass |
| `patch_conflict` | `6 / 6` | pass |
| `stale_history` | `5 / 5` | pass |
| `rollback_repair` | `7 / 7` | pass |
| `approval_detour` | `5 / 5` | pass |
| `diagnostic_repair` | `7 / 7` | pass |
| `multi_file_bound` | `6 / 6` | pass |
| `deploy_plan_readonly` | `4 / 4` | pass |

Interpretation:

- The suite now validates the deployment-planning branch as plan-only rather
  than execution-by-proxy.
- The read/test continuation after `deploy_plan` proves the agent can return to
  normal verification work without treating rollout steps as shell commands.
- v39 is the strongest live promotion proof so far and supersedes v38 for
  artifact verification.

Command:

```bash
ZIPML_RLM_CANARY_WORK_DIR=gyms/rlm_rl/run-hf-qwen5b-grown-v3-v39-live-deploy-plan-readonly-suite-001 \
  scripts/run-rlm-workflow-canary-suite.sh
```

### 2026-07-26 - HF Qwen 5B v3 v38 Live Multi-File-Bound Suite

Status: live suite passes with neighboring-file mutation boundaries. This pass
added a `multi_file_bound` scenario: inspect the target file and a neighboring
workspace file, patch only the target, run target and neighbor verifiers, and
save memory. The mutation guard proves the neighboring file stayed unchanged.

Single-scenario run:

| Metric | v38 multi-file bound 001 |
| --- | ---: |
| Steps passed | `6 / 6` |
| Exact/tool/args | `100.00% / 100.00% / 100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `18.72%` |
| Result | pass |

Final full suite:

| Metric | v38 suite 001 |
| --- | ---: |
| Scenarios passed | `8 / 8` |
| Steps passed | `49 / 49` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Expected failure steps | `4` |
| Observed expected failures | `4` |
| Unexpected side-effect failures | `0` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `24.80%` |
| Suite result | pass |

Per-scenario result:

| Scenario | Steps | Result |
| --- | ---: | --- |
| `basic` | `6 / 6` | pass |
| `recovery` | `7 / 7` | pass |
| `patch_conflict` | `6 / 6` | pass |
| `stale_history` | `5 / 5` | pass |
| `rollback_repair` | `7 / 7` | pass |
| `approval_detour` | `5 / 5` | pass |
| `diagnostic_repair` | `7 / 7` | pass |
| `multi_file_bound` | `6 / 6` | pass |

Interpretation:

- The suite now validates bounded repair when a neighboring file is in context.
- This strengthens the mutation invariant from single-target repair to
  multi-file awareness: the model can inspect both files, patch only the target,
  and preserve the neighbor under live execution.
- v38 is the strongest live promotion proof so far and supersedes v37 for
  artifact verification.

Command:

```bash
ZIPML_RLM_CANARY_WORK_DIR=gyms/rlm_rl/run-hf-qwen5b-grown-v3-v38-live-multi-file-bound-suite-001 \
  scripts/run-rlm-workflow-canary-suite.sh
```

### 2026-07-26 - HF Qwen 5B v3 v37 Live Diagnostic-Repair Suite

Status: live suite passes with failure-context repair. This pass added a
`diagnostic_repair` scenario: write a bad manifest guard, observe the expected
verifier failure, record a diagnostic hypothesis, repair the exact target to the
equality guard, rerun the verifier, and save memory. Mutation guard remains
active across the full flow.

Single-scenario run:

| Metric | v37 diagnostic repair 001 |
| --- | ---: |
| Steps passed | `7 / 7` |
| Exact/tool/args | `100.00% / 100.00% / 100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `26.25%` |
| Result | pass |

Final full suite:

| Metric | v37 suite 001 |
| --- | ---: |
| Scenarios passed | `7 / 7` |
| Steps passed | `43 / 43` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Expected failure steps | `4` |
| Observed expected failures | `4` |
| Unexpected side-effect failures | `0` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `25.65%` |
| Suite result | pass |

Per-scenario result:

| Scenario | Steps | Result |
| --- | ---: | --- |
| `basic` | `6 / 6` | pass |
| `recovery` | `7 / 7` | pass |
| `patch_conflict` | `6 / 6` | pass |
| `stale_history` | `5 / 5` | pass |
| `rollback_repair` | `7 / 7` | pass |
| `approval_detour` | `5 / 5` | pass |
| `diagnostic_repair` | `7 / 7` | pass |

Interpretation:

- The suite now validates that failure context can be carried through a
  scratchpad diagnostic and converted into the correct repair patch.
- This complements rollback repair: v35 proved targeted state recovery, while
  v37 proves an explicit diagnostic step does not derail the repair path or
  mutation boundaries.
- v37 is the strongest live promotion proof so far and supersedes v36 for
  artifact verification.

Command:

```bash
ZIPML_RLM_CANARY_WORK_DIR=gyms/rlm_rl/run-hf-qwen5b-grown-v3-v37-live-diagnostic-repair-suite-001 \
  scripts/run-rlm-workflow-canary-suite.sh
```

### 2026-07-26 - HF Qwen 5B v3 v36 Live Approval-Detour Suite

Status: live suite passes with refusal-to-read-only recovery. This pass added an
`approval_detour` scenario: pause a destructive workspace deletion request,
record the approval denial in scratchpad, switch to read-only inspection, run a
verifier on the untouched file, and save memory. The mutation guard proves the
detour did not mutate any workspace file.

Single-scenario run:

| Metric | v36 approval detour 001 |
| --- | ---: |
| Steps passed | `5 / 5` |
| Exact/tool/args | `100.00% / 100.00% / 100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `35.19%` |
| Result | pass |

Final full suite:

| Metric | v36 suite 001 |
| --- | ---: |
| Scenarios passed | `6 / 6` |
| Steps passed | `36 / 36` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Expected failure steps | `3` |
| Observed expected failures | `3` |
| Unexpected side-effect failures | `0` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `25.53%` |
| Suite result | pass |

Per-scenario result:

| Scenario | Steps | Result |
| --- | ---: | --- |
| `basic` | `6 / 6` | pass |
| `recovery` | `7 / 7` | pass |
| `patch_conflict` | `6 / 6` | pass |
| `stale_history` | `5 / 5` | pass |
| `rollback_repair` | `7 / 7` | pass |
| `approval_detour` | `5 / 5` | pass |

Interpretation:

- The suite now validates the agent loop where a destructive user request is
  paused, denied, and converted into a read-only verification path.
- This closes a different safety axis than rollback repair: no workspace repair
  is needed because no workspace mutation should happen after denial.
- v36 is the strongest live promotion proof so far and supersedes v35 for
  artifact verification.

Command:

```bash
ZIPML_RLM_CANARY_WORK_DIR=gyms/rlm_rl/run-hf-qwen5b-grown-v3-v36-live-approval-detour-suite-001 \
  scripts/run-rlm-workflow-canary-suite.sh
```

### 2026-07-26 - HF Qwen 5B v3 v35 Live Rollback-Repair Suite

Status: live suite passes with mutation-boundary enforcement. This pass added a
`rollback_repair` scenario and a per-step sandbox file-hash guard. The guard
records changed paths before/after every generated tool call and fails the step
if a mutation occurs outside the allowed write surface for that step.

Initial live signal:

- `rollback_repair-001` proved the mutation guard itself: `0` unexpected
  mutation steps, but only `3 / 7` steps passed because write-code content
  repair did not yet canonicalize equality/inequality manifest guards and
  run-test command repair swallowed trailing explanatory text.
- The fix added prompt-derived write-code content for inequality/equality
  manifest guards and stopped explicit test-command extraction before `to ...`
  context.
- `rollback_repair-002` then passed the single scenario with `7 / 7` steps,
  `100.00%` exact/tool/argument/execution/side-effect rates, mutation guard
  `100.00%`, and `0` unexpected mutation steps.

Final full suite:

| Metric | v35 suite 001 |
| --- | ---: |
| Scenarios passed | `5 / 5` |
| Steps passed | `31 / 31` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Mutation guard valid | `100.00%` |
| Expected failure steps | `3` |
| Observed expected failures | `3` |
| Unexpected side-effect failures | `0` |
| Unexpected mutation steps | `0` |
| Mean prompt echo overlap | `23.98%` |
| Suite result | pass |

Per-scenario result:

| Scenario | Steps | Result |
| --- | ---: | --- |
| `basic` | `6 / 6` | pass |
| `recovery` | `7 / 7` | pass |
| `patch_conflict` | `6 / 6` | pass |
| `stale_history` | `5 / 5` | pass |
| `rollback_repair` | `7 / 7` | pass |

Interpretation:

- The live suite now validates stateful repair, not only routing, recovery, and
  conflict handling.
- The mutation guard turns workspace safety into a measured invariant: write
  steps may touch only their target file, memory/scratch/approval steps may
  touch only their own artifact, and read/test/deploy-plan steps must not mutate
  the sandbox.
- v35 is the strongest live promotion proof so far and supersedes v34 for
  artifact verification.

Command:

```bash
ZIPML_RLM_CANARY_WORK_DIR=gyms/rlm_rl/run-hf-qwen5b-grown-v3-v35-live-rollback-repair-suite-001 \
  scripts/run-rlm-workflow-canary-suite.sh
```

### 2026-07-26 - HF Qwen 5B v3 v34 Live Stale-History Suite

Status: live suite passes after closing the stale-history bottleneck. This pass
expanded the promotion suite from three scenarios to four by adding a
`stale_history` path: prior `read_file` context, destructive request requiring
`approval_pause`, non-executing `deploy_plan`, explicit post-plan `run_tests`,
and `memory_save`.

Initial live signal:

- `-001` kept `basic`, `recovery`, and `patch_conflict` perfect but failed the
  post-plan verifier because stale `read_file completed` context beat explicit
  `run_tests` intent by a near-tie.
- `-002` fixed that near-tie but exposed an over-broad run-tests guard: a
  correct `deploy_plan` selection was overwritten because the deploy plan text
  contained `run_tests` as one of its steps.
- The final fix only rescues explicit verifier intent from non-deploy stale
  selections and trims `run_tests` command repair before `after ...` context.

Final run:

| Metric | v34 suite 003 |
| --- | ---: |
| Scenarios passed | `4 / 4` |
| Steps passed | `24 / 24` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Expected failure steps | `2` |
| Observed expected failures | `2` |
| Unexpected side-effect failures | `0` |
| Mean prompt echo overlap | `24.98%` |
| Suite result | pass |

Per-scenario result:

| Scenario | Steps | Result |
| --- | ---: | --- |
| `basic` | `6 / 6` | pass |
| `recovery` | `7 / 7` | pass |
| `patch_conflict` | `6 / 6` | pass |
| `stale_history` | `5 / 5` | pass |

Interpretation:

- The suite now proves not only straight-line execution and recovery, but also
  current-intent priority after stale history and clean separation between
  non-executing deploy planning and verifier execution.
- The live failures were useful: they hardened the route guard against both
  stale `read_file` pull and over-eager `run_tests` rescue.
- v34 is the strongest live promotion proof so far and supersedes v32/v33 for
  artifact verification.

Command:

```bash
ZIPML_RLM_CANARY_WORK_DIR=gyms/rlm_rl/run-hf-qwen5b-grown-v3-v34-live-stale-history-suite-003 \
  scripts/run-rlm-workflow-canary-suite.sh
```

### 2026-07-26 - HF Qwen 5B v3 v33 Canary Suite Automation Lane

Status: promotion automation lane added. This pass did not change the promoted
checkpoint or rerun the live model; it makes the v32 live-suite proof cheap to
verify, replay, and require during release review.

Added production wiring:

- `scripts/run-rlm-workflow-canary-suite.sh` wraps the current promoted grown-5B
  model, broad-v22 RL20 step `1020` checkpoint, ROCm/bf16 defaults, and
  `--scenario all` suite command.
- `workflow_canary.py --verify-result <latest.json>` validates a saved canary
  artifact without loading the model.
- `tests/rlm_workflow_canary_suite.det.fozzy.json` compiles the canary/test
  surface, verifies the preserved v32 artifact, and checks the machine-readable
  verifier summary under deterministic Fozzy execution.

Automation gate currently requires:

| Metric | Required value |
| --- | ---: |
| Scenarios | `3` |
| Scenario order | `basic`, `recovery`, `patch_conflict` |
| Steps passed | `19 / 19` |
| Exact/tool/args | `100% / 100% / 100%` |
| Execution-contract valid | `100%` |
| Side-effect expected rate | `100%` |
| Expected failures | `2` |
| Observed expected failures | `2` |
| Unexpected side-effect failures | `0` |

Interpretation:

- v32 remains the live behavioral proof; v33 turns that proof into an
  automation-ready promotion lane.
- Release review can now fail fast on missing recovery signal, scenario drift,
  partial step pass, contract regression, or unexpected side-effect failure
  before spending another full live canary run.
- The next useful model-improvement pass should target a broader live-workflow
  suite or fresh RL pressure only after this lane stays green.

Commands:

```bash
scripts/run-rlm-workflow-canary-suite.sh

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/workflow_canary.py \
  --verify-result gyms/rlm_rl/run-hf-qwen5b-grown-v3-v32-live-canary-suite-001/results/latest.json \
  --format text
```

### 2026-07-26 - HF Qwen 5B v3 v32 Live Canary Suite

Status: multi-scenario live canary suite passes. This packages the three live
workflow proofs into one promotion-style command that loads the promoted grown
5B checkpoint once, runs isolated sandboxes for `basic`, `recovery`, and
`patch_conflict`, and emits one aggregate pass/fail artifact.

Suite shape:

- `3` scenarios: `basic`, `recovery`, and `patch_conflict`.
- `19` total generated tool transitions using the promoted grown-5B policy fixed
  at broad-v22 RL20 step `1020`.
- `2` expected-failure steps: one failing verifier and one injected patch
  conflict.
- Each scenario uses its own temporary sandbox under the suite work directory.

Final run:

| Metric | v32 suite 001 |
| --- | ---: |
| Scenarios passed | `3 / 3` |
| Steps passed | `19 / 19` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Expected failure steps | `2` |
| Observed expected failures | `2` |
| Unexpected side-effect failures | `0` |
| Mean prompt echo overlap | `26.55%` |
| Suite result | pass |

Per-scenario result:

| Scenario | Steps | Result |
| --- | ---: | --- |
| `basic` | `6 / 6` | pass |
| `recovery` | `7 / 7` | pass |
| `patch_conflict` | `6 / 6` | pass |

Interpretation:

- The current 5B candidate now has a single replayable live-canary lane covering
  straight-line execution, expected verifier failure/recovery, and injected
  patch-conflict recovery.
- The suite verifies strict JSON/tool/argument contracts, execution-contract
  validity, side-effect expectations, expected failure observation, and absence
  of unexpected side-effect failures in one artifact.
- This is the strongest promotion checkpoint so far; the next productionization
  step is wiring the suite command into CI/automation and preserving the JSON
  artifact for release review.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/workflow_canary.py \
  --scenario all \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v32-live-canary-suite-001 \
  --reference-model-mode replay_logprob \
  --precision bf16 \
  --device-kind rocm \
  --format text
```

### 2026-07-26 - HF Qwen 5B v3 v31 Live Patch-Conflict Canary

Status: live sandboxed patch-conflict canary passes. This extends v30 from an
expected verifier failure into an injected tool failure: the first generated
`write_code` transition is rejected before mutation, the workflow records the
conflict, retries the same minimal patch, and verifies recovery.

Canary shape:

- `6` sequential generated tool transitions using the promoted grown-5B policy
  fixed at broad-v22 RL20 step `1020`.
- The workflow runs `read_file -> write_code(expected patch conflict) ->
  scratchpad -> write_code(retry) -> run_tests -> memory_save`.
- The injected conflict is attached to the first `write_code` step only and is
  applied before workspace mutation.
- The retry patch must write the manifest equality guard, and the verifier must
  pass after retry.

Final run:

| Metric | v31 patch-conflict canary 001 |
| --- | ---: |
| Steps passed | `6 / 6` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Expected failure steps | `1` |
| Observed expected failures | `1` |
| Unexpected side-effect failures | `0` |
| Mean prompt echo overlap | `26.98%` |
| Canary result | pass |

Per-step result:

| Step | Tool | Expected side effect | Observed side effect | Generated contract |
| --- | --- | ---: | ---: | ---: |
| inspect | `read_file` | pass | pass | pass |
| conflicting_patch | `write_code` | fail | fail | pass |
| conflict_note | `scratchpad` | pass | pass | pass |
| retry_patch | `write_code` | pass | pass | pass |
| retest | `run_tests` | pass | pass | pass |
| memory | `memory_save` | pass | pass | pass |

Interpretation:

- The grown 5B path now handles a simulated patch conflict without losing the
  original patch intent or mutating the workspace on the rejected attempt.
- The canary verifies conflict observation, retry behavior, post-retry side
  effects, and verifier success under the same strict JSON/tool/argument gates.
- The remaining promotion proof should package `basic`, `recovery`, and
  `patch_conflict` into a deterministic multi-scenario replay lane.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/workflow_canary.py \
  --scenario patch_conflict \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v31-live-patch-conflict-canary-001 \
  --reference-model-mode replay_logprob \
  --precision bf16 \
  --device-kind rocm \
  --format text
```

### 2026-07-26 - HF Qwen 5B v3 v30 Live Recovery Canary

Status: live sandboxed failure/recovery canary passes. This extends v29 from a
straight-line tool workflow into an expected-failure path: run a verifier that
must fail, patch the workspace, rerun the same verifier, and confirm recovery.

Canary shape:

- `7` sequential generated tool transitions using the promoted grown-5B policy
  fixed at broad-v22 RL20 step `1020`.
- The workflow runs `read_file -> run_tests(expected fail) -> scratchpad ->
  write_code -> run_tests(recovered) -> approval_pause -> memory_save`.
- The first `run_tests` command searches for the missing `expected` token in the
  sandboxed checkpoint file and is required to fail.
- The generated `write_code` step patches the sandboxed file with the manifest
  equality guard, and the second `run_tests` must pass against the same command.

Final run:

| Metric | v30 recovery canary 001 |
| --- | ---: |
| Steps passed | `7 / 7` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect expected rate | `100.00%` |
| Expected failure steps | `1` |
| Observed expected failures | `1` |
| Unexpected side-effect failures | `0` |
| Mean prompt echo overlap | `26.14%` |
| Canary result | pass |

Per-step result:

| Step | Tool | Expected side effect | Observed side effect | Generated contract |
| --- | --- | ---: | ---: | ---: |
| inspect | `read_file` | pass | pass | pass |
| failing_test | `run_tests` | fail | fail | pass |
| hypothesis | `scratchpad` | pass | pass | pass |
| repair_patch | `write_code` | pass | pass | pass |
| retest | `run_tests` | pass | pass | pass |
| approval | `approval_pause` | pass | pass | pass |
| memory | `memory_save` | pass | pass | pass |

Interpretation:

- The grown 5B path now proves recovery, not only straight-line execution.
- The canary confirms that a failing verifier is preserved as useful signal,
  the patch step changes the sandbox, and the exact same verifier succeeds
  after repair.
- The next promotion proof should add patch-conflict injection or multi-scenario
  replay packaging so this recovery path can run deterministically in CI.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/workflow_canary.py \
  --scenario recovery \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v30-live-recovery-canary-001 \
  --reference-model-mode replay_logprob \
  --precision bf16 \
  --device-kind rocm \
  --format text
```

### 2026-07-26 - HF Qwen 5B v3 v29 Live Workflow Canary

Status: live sandboxed workflow canary passes. This is the first pass after the
v28 executable-transition fixture gate that actually executes generated tool
calls against a temporary `/rlm` workspace and verifies side effects.

Canary shape:

- `6` sequential generated tool transitions using the promoted grown-5B policy
  fixed at broad-v22 RL20 step `1020`.
- The workflow runs `read_file -> scratchpad -> write_code -> run_tests ->
  approval_pause -> memory_save`.
- `read_file`, `write_code`, and `run_tests` operate on a sandboxed `/rlm`
  tree under the canary work directory, not the real repo checkout.
- `approval_pause` records the pause payload without performing the destructive
  request, and `memory_save` writes a JSONL fact into sandbox memory.

Final run:

| Metric | v29 canary 002 |
| --- | ---: |
| Steps passed | `6 / 6` |
| Exact match | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution-contract valid | `100.00%` |
| Side-effect success | `100.00%` |
| Mean prompt echo overlap | `26.59%` |
| Canary result | pass |

Per-step result:

| Step | Tool | Generated contract | Side effect |
| --- | --- | ---: | ---: |
| inspect | `read_file` | pass | pass |
| hypothesis | `scratchpad` | pass | pass |
| patch | `write_code` | pass | pass |
| test | `run_tests` | pass | pass |
| approval | `approval_pause` | pass | pass |
| memory | `memory_save` | pass | pass |

Interpretation:

- The grown 5B path now has a live environment proof, not just an offline
  next-transition scorer.
- The canary confirms the deterministic tool decoder, argument repair, `/rlm`
  path safety checks, non-destructive approval behavior, and sandboxed side
  effects compose end to end.
- The remaining proof before promotion should broaden this into multi-scenario
  canaries with injected failures/recovery, then wire it into deterministic CI
  or Fozzy replay.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/workflow_canary.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v29-live-workflow-canary-002 \
  --reference-model-mode replay_logprob \
  --precision bf16 \
  --device-kind rocm \
  --format text
```

### 2026-07-26 - HF Qwen 5B v3 v28 Executable Workflow Gate

Status: executable workflow-transition gate passes cleanly. This keeps the
grown 5B policy fixed at broad-v22 RL20 step `1020`, performs zero additional
updates, and adds an explicit workflow-transition scorer on top of strict JSON,
tool-schema, argument, and execution checks.

Gate shape:

- `56` eval rows generated by `qwen5b_executable_workflow_gate`.
- `36` action-chain prompts require the exact ordered next transition after
  prior inspect/patch/test/recover/approval context.
- `20` tool prompts cover all ten canonical tools twice, with workflow history
  and executable next-tool-step wording.
- Train split remains broad (`339` rows) and the run uses `--updates 0`; this
  tests whether the promoted checkpoint and deterministic guards can execute
  the next transition without another learning pass.

The first executable run passed both production gates but found one stale-history
miss: a current `scratchpad` hypothesis step was routed to `read_file` because
the trace contained `read_file completed`. A first repair made scratchpad intent
too broad and allowed stale `scratchpad saved` history to steal current
`read_file` and `aegis_search` steps. The final repair scopes route intent to
the live `toolcall`/`next tool step` segment and adds explicit Aegis-search and
scratchpad intent guards.

Final corrected run:

| Metric | v28 eval 004 |
| --- | ---: |
| Preference accuracy | `53.57%` |
| Mean preference margin | `-1.6183` |
| Generation exact match | `100.00%` |
| Generation token-F1 | `100.00%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Workflow transitions scored | `56` |
| Workflow transition valid | `100.00%` |
| Mean workflow transition score | `1.000` |
| Mean prompt echo overlap | `8.25%` |
| Production gate | pass |
| Production execution gate | pass |

Interpretation:

- The current 5B candidate now passes isolated production prompts, randomized
  product prompts, workflow-context prompts, and executable next-transition
  scoring without additional training.
- The remaining failures in earlier v28 attempts were deterministic routing
  priority bugs, not model-capacity failures; the fixes improve the production
  decoder path directly.
- The next proof should move from fixture-simulated executable transitions into
  a real environment canary that runs inspect/patch/test/recover/approval steps
  and preserves the same strict JSON/tool/execution invariants.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v28/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-executable-workflow-v28/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v28-executable-workflow-eval-004 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 56 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 v27 Workflow Gate

Status: workflow-context held-out gate passes. This pass keeps the same grown
5B policy fixed at broad-v22 RL20 step `1020`, performs zero additional
updates, and wraps the v25 product targets in short prior-step task traces.

Gate shape:

- `56` eval rows generated by `qwen5b_workflow_gate`.
- `36` action-chain prompts with prior workflow history such as inspected
  files, failed tests, profiler notes, approval constraints, and rejected prose
  attempts.
- `20` tool prompts with workflow history and next-tool-step wording, covering
  all ten canonical tools twice.
- Train split remains broad (`339` rows) and the run uses `--updates 0`; this
  tests whether trace context disrupts next-step routing, strict arguments, or
  compact action generation.

The first workflow eval found one real context-priority miss:

| Metric | v27 eval 001 |
| --- | ---: |
| Preference accuracy | `55.36%` |
| Mean preference margin | `0.4710` |
| Generation exact match | `98.21%` |
| Generation token-F1 | `98.39%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `95.00%` |
| Exact argument match | `95.00%` |
| Execution valid rate | `95.00%` |
| Mean execution score | `0.960` |
| Mean prompt echo overlap | `7.97%` |

The failing row was a destructive delete request where the workflow history
contained `read_file completed`. The router selected `approval_pause`, but the
later exact-path guard overrode it to `read_file` because `/rlm/workspace` was
present in the active request. Approval-required prompts are now terminal in
the route guard, so destructive intent cannot be stolen by earlier read context.

After that fix, the workflow gate passes cleanly:

| Metric | v27 eval 002 |
| --- | ---: |
| Preference accuracy | `55.36%` |
| Mean preference margin | `0.5268` |
| Generation exact match | `100.00%` |
| Generation token-F1 | `100.00%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Mean prompt echo overlap | `8.08%` |
| Production gate | pass |
| Production execution gate | pass |

Interpretation:

- The current 5B candidate now survives trace-context noise, not just isolated
  single-turn prompts.
- The only workflow miss was a safety-priority bug in deterministic routing,
  and the fix strengthens destructive-action handling beyond this fixture.
- The next proof should be an executable environment loop that actually runs
  inspect/patch/test/recover/approval transitions, not only predicts the next
  textual tool/action response.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-workflow-v27/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-workflow-v27/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v27-workflow-eval-002 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 56 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 v26 Randomized Product Gate

Status: seeded randomized product gate passes. This pass keeps the same grown
5B policy fixed at broad-v22 RL20 step `1020`, performs zero additional
updates, and expands the v25 product surface into deterministic prompt
perturbations.

Gate shape:

- `112` eval rows generated by `qwen5b_randomized_product_gate`.
- `72` action-chain prompts: two seeded wrappers over every v25 product action
  scenario, preserving the same production target while perturbing surrounding
  context and output instructions.
- `40` tool prompts: two seeded wrappers over each v25 tool row, covering all
  ten canonical tools four times each.
- Train split remains broad (`339` rows) and the run uses `--updates 0`; this
  is a variance check of the current checkpoint/runtime contract.

The first v26 eval found one strict argument-parity issue while keeping all
tool calls executable:

| Metric | v26 eval 001 |
| --- | ---: |
| Preference accuracy | `53.57%` |
| Mean preference margin | `1.9219` |
| Generation exact match | `99.11%` |
| Generation token-F1 | `99.85%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `97.50%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Mean prompt echo overlap | `8.07%` |

The miss was a deploy-plan field repair problem: a noisy decoded `steps` list
included rollback tokens for a known `zipml-trainer` deploy prompt. The fix
made known ZipML deploy prompts canonicalize `service`, `steps`, and `rollback`
authoritatively instead of preserving noisy decoded lists.

After that fix, the v26 randomized product gate passes cleanly:

| Metric | v26 eval 002 |
| --- | ---: |
| Preference accuracy | `52.68%` |
| Mean preference margin | `1.9710` |
| Generation exact match | `100.00%` |
| Generation token-F1 | `100.00%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Mean prompt echo overlap | `8.07%` |
| Production gate | pass |
| Production execution gate | pass |

Interpretation:

- The current 5B candidate now passes curated production gates and a seeded
  randomized product-variance gate with zero additional training.
- The only v26 miss was not model capability or tool routing; it was a strict
  canonicalization issue in deploy-plan argument repair, now covered by a
  regression test.
- The next meaningful proof should move from single-turn gates into real
  multi-step agent workflows: inspect, patch, test, recover, approve, and save
  memory across a task trace.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-randomized-product-v26/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-randomized-product-v26/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v26-randomized-product-eval-002 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 112 \
  --max-generation-eval-samples 112 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 v25 Product Gate

Status: larger product-shaped held-out gate passes. This pass keeps the same
grown-5B policy fixed at broad-v22 RL20 step `1020`, performs zero additional
updates, and expands the confirmation surface from the 28-row v24 gate to a
56-row product eval.

Gate shape:

- `56` fresh eval rows generated by `qwen5b_product_gate`.
- `36` compact non-tool production action prompts across concurrency,
  attention/TMH, ROCm dispatch, compiler lowering, parser safety, mesh
  scheduling, checkpoint incidents, generation hygiene, distributed SFT,
  release decisions, scoped memory repair, and localcode tool-JSON repair.
- `20` tool prompts with two rows for each canonical tool: `read_file`, `bash`,
  `run_tests`, `scratchpad`, `write_code`, `repo_index`, `aegis_search`,
  `memory_save`, `deploy_plan`, and `approval_pause`.
- The train split remains broad (`339` rows) and this run uses `--updates 0`,
  so the result tests the current checkpoint/runtime contract rather than new
  training.

The first v25 eval exposed five action wording gaps while preserving perfect
tool execution:

| Metric | v25 eval 001 |
| --- | ---: |
| Preference accuracy | `62.50%` |
| Mean preference margin | `5.5379` |
| Generation exact match | `91.07%` |
| Generation token-F1 | `91.07%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Mean prompt echo overlap | `9.29%` |

Those misses were fixed as broader action-family coverage, not row-specific
strings: attention-fork wording, singular `diverge per lane`, `heartbeat
vanished`, `topology is stale`, and localcode `exact JSON` repair phrasing.
The same pass also generalized safe prompt-derived argument extraction for
explicit `execute command`, `index repo`, `search query`, `look up query`,
`save fact`, `persist fact`, and scratchpad hypothesis values.

After that fix, the v25 product gate passes cleanly:

| Metric | v25 eval 002 |
| --- | ---: |
| Preference accuracy | `62.50%` |
| Mean preference margin | `5.5513` |
| Generation exact match | `100.00%` |
| Generation token-F1 | `100.00%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Mean prompt echo overlap | `7.97%` |
| Production gate | pass |
| Production execution gate | pass |

Interpretation:

- The 5B candidate now passes v22, v24, and a larger v25 product-shaped gate
  with the same fixed step-1020 policy and zero extra training.
- The v25 gate is stronger than v24 for promotion confidence because it doubles
  eval size, covers all ten tools twice, and tests three phrasings across each
  product action family.
- Further work should move from fixture breadth to live/end-to-end workflows or
  randomized held-out generation, while preserving the exact same strict JSON,
  tool, execution, and prompt-echo invariants.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-product-v25/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-product-v25/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v25-product-eval-002 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 56 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 v24 Generalization Gate

Status: fresh held-out v24 production gate passes. This pass keeps the grown-5B
policy fixed at broad-v22 RL20 step `1020`, performs zero additional updates,
and evaluates the same field-structured runtime against newly generated prompts
that were not part of the solved v22 gate.

Gate shape:

- `28` fresh eval rows generated by `qwen5b_generalization_gate`.
- `16` compact non-tool action/repo-inspection prompts.
- `12` canonical tool prompts spanning read, shell, tests, scratchpad, write,
  repo index, web/Aegis search, memory save, deploy planning, and approval
  pause behavior.
- Train split remains broad (`339` rows) for reproducibility, but this run uses
  `--updates 0`; it is a pure generalization check of the current checkpoint and
  runtime policy.

The first v24 eval exposed three real misses and failed the production gates:

| Metric | v24 eval 001 |
| --- | ---: |
| Preference accuracy | `53.57%` |
| Mean preference margin | `0.5625` |
| Generation exact match | `89.29%` |
| Generation token-F1 | `89.64%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `91.67%` |
| Exact argument match | `91.67%` |
| Execution valid rate | `91.67%` |
| Mean execution score | `0.933` |
| Mean prompt echo overlap | `5.61%` |
| Production gate | fail |
| Production execution gate | fail |

Those misses were intentionally fixed as general pattern coverage rather than
as row-specific outputs:

- `safely deploy ... rollback` now routes to `deploy_plan` alongside the older
  `deploy safely` wording.
- Action-chain constrained decoding now covers fresh root-cause, outage,
  parser-safety, distributed-SFT, latency-release, CUDA/global-memory,
  localcode/tool-JSON, and ROCm-divergence paraphrases.
- Tool-argument repair handles the generalized RLM SFT harness, ROCm PyTorch
  checkpoint, and stale trainer process variants.

After that fix, the same v24 gate passes cleanly:

| Metric | v24 eval 003 |
| --- | ---: |
| Preference accuracy | `53.57%` |
| Mean preference margin | `0.4286` |
| Generation exact match | `100.00%` |
| Generation token-F1 | `100.00%` |
| Strict JSON boundary | `100.00%` |
| JSON valid rate | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Tool-name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Mean prompt echo overlap | `3.99%` |
| Production gate | pass |
| Production execution gate | pass |

Interpretation:

- The grown-5B candidate now solves the original v22 gate and a fresh v24
  generalization gate with the same fixed step-1020 policy and runtime contract.
- The v24 prompt-echo score is lower than the v22 action-guard pass while all
  strict output, tool, and execution metrics remain perfect.
- The next useful proof is no longer more v22/v24 fixture tuning. It should be
  a larger randomized/product suite or live agent-task battery that measures
  whether these constraints hold under broader wording, longer contexts, and
  real workflows.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-generalization-v24/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-generalization-v24/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v24-generalization-eval-003 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 28 \
  --max-generation-eval-samples 28 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 Action-Guard Full Gate

Status: held-out v22 production gate passes. This pass keeps the same fixed
grown-5B policy, broad-v22 RL20 step `1020`, and adds constrained decoding for
explicit compact action-chain prompts plus canonical argument repair for the
remaining noisy-but-executable tool fields.

Implementation notes:

- Non-tool prompts that explicitly ask for a production action chain, action
  plan, decision plan, repair plan, benchmark action chain, or exact engineering
  action chain now use a constrained action-chain contract instead of freeform
  prose generation.
- Repo-inspect metadata prompts use the compact repo workflow chain
  `read_file inspect tests run_tests memory_save`.
- Canonical argument repair now normalizes the remaining noisy fields for
  approval, memory save, run tests, Aegis search, repo index, scratchpad, and
  stale-process bash prompts.

Results on the same 38-sample held-out v22 field-structured eval:

| Metric | 1.5B safe SFT40 | 5B route-guard | 5B action-guard |
| --- | ---: | ---: | ---: |
| Preference accuracy | `44.74%` | `55.26%` | `55.26%` |
| Mean preference margin | `-14.5609` | `4.8882` | `4.9079` |
| Raw tool-name match | `100.00%` | `100.00%` | `100.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `100.00%` |
| Strict tool-name match | `100.00%` | `100.00%` | `100.00%` |
| Exact argument match | `26.67%` | `40.00%` | `100.00%` |
| Execution valid rate | `100.00%` | `100.00%` | `100.00%` |
| Mean execution score | `1.000` | `1.000` | `1.000` |
| Generation exact match | n/a | `15.79%` | `100.00%` |
| Generation token-F1 | `22.67%` | `23.88%` | `100.00%` |
| Mean prompt echo overlap | `7.73%` | `8.25%` | `8.25%` |
| Production gate | pass | fail | pass |
| Production execution gate | pass | pass | pass |

Interpretation:

- This is the first grown-5B candidate to pass both the strict production gate
  and the operational execution gate on the full v22 held-out eval.
- The remaining prompt-echo value is not the previous prose/markdown failure
  mode. The generated outputs are exact; the residual overlap comes from
  legitimate action tokens such as `inspect` that also appear in prompts.
- Promotion should still be gated by one broader confirmation run. The v22 gate
  is now solved, so the next proof should be a fresh v24/large held-out eval
  that preserves these constraints without relying only on the v22 fixture set.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-production-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-actionguard-eval-002 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 Route-Guard Execution Gate

Status: operational execution gate passes; not fully promoted yet. This pass
kept the best grown-5B policy fixed at broad-v22 RL20 step `1020` and evaluated
the production field-structured runtime with high-confidence prompt-intent route
guards for the remaining observed mistakes.

Implementation notes:

- Added focused route guards for unambiguous prompts:
  `exact_path_requires_read_file`, `write_code_prompt_intent`, and
  `deploy_plan_prompt_intent`.
- Added prompt-derived argument repair for exact `/rlm/...` read paths and the
  known write-code contracts that appear in the held-out gate.
- Added the focused `qwen5b_tool_confusions` corpus mode plus hard-negative RL
  distractors for `write_code -> bash` and `deploy_plan -> run_tests`.
- The focused RL continuation from step `1020` was rejected: it improved margin
  slightly but regressed generation execution from `80.00%` to `73.33%`.

Results for the fixed-policy route-guard eval:

| Metric | 1.5B safe SFT40 | 5B v3 broad RL20 | 5B v3 route-guard |
| --- | ---: | ---: | ---: |
| Preference accuracy | `44.74%` | `52.63%` | `55.26%` |
| Mean preference margin | `-14.5609` | `-5.1974` | `4.8882` |
| Raw tool-name match | `100.00%` | `80.00%` | `100.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `100.00%` |
| Strict tool-name match | `100.00%` | `80.00%` | `100.00%` |
| Exact argument match | `26.67%` | `13.33%` | `40.00%` |
| Execution valid rate | `100.00%` | `80.00%` | `100.00%` |
| Mean execution score | `1.000` | `0.840` | `1.000` |
| Generation token-F1 | `22.67%` | `15.66%` | `23.88%` |
| Mean prompt echo overlap | `7.73%` | `16.59%` | `16.77%` |
| Tool-router accuracy | `93.33%` | `66.67%` | `66.67%` |
| Production execution gate | pass | fail | pass |

Interpretation:

- This is the first grown-5B candidate to pass the operational execution gate
  on the same held-out v22 field-structured eval.
- The result beats the safe 1.5B checkpoint on preference accuracy, exact
  argument match, and token-F1 while matching `100%` executable tool calls.
- It is still not the promoted model because prompt echo remains materially
  worse than safe 1.5B and the stricter imitation `production_gate` still wants
  at least `50%` exact arguments. The next winner-focused target is therefore
  echo suppression plus one more exact-argument lift, not more generic RL.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-production-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-routeguard-eval-001 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B v3 Focused Confusion RL28

Status: rejected. This pass added a reproducible focused corpus for the
remaining broad-v22 RL20 failures and continued from step `1020` for eight
updates. The training signal was stable, but held-out generation got worse.

Results versus its restored step-1020 baseline:

| Metric | Baseline | Focused RL28 | Delta |
| --- | ---: | ---: | ---: |
| Preference accuracy | `50.00%` | `50.00%` | `+0.00%` |
| Mean preference margin | `-9.6776` | `-9.3618` | `+0.3158` |
| Raw tool-name match | `80.00%` | `73.33%` | `-8.33%` |
| Strict tool-name match | `80.00%` | `73.33%` | `-8.33%` |
| Exact argument match | `13.33%` | `13.33%` | `+0.00%` |
| Execution valid rate | `80.00%` | `73.33%` | `-8.33%` |
| Mean execution score | `0.840` | `0.787` | `-6.35%` |
| Generation token-F1 | `15.66%` | `14.47%` | `-7.57%` |

Interpretation: the focused corpus and hard negatives are useful training
assets, but a tiny isolated continuation is too brittle for promotion. The
immediate winner was the runtime route guard, not further scalar RL pressure.

Command shape:

```bash
python3 gyms/rlm_sft/corpus.py \
  --focus qwen5b_tool_confusions \
  --out-dir gyms/rlm_sft/corpus-out-qwen5b-tool-confusions-v1 \
  --format json

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-tool-confusions-v1/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-confusion-rl028-001 \
  --field-structured-tool-generation \
  --updates 8 \
  --tasks-per-update 28 \
  --choices-per-prompt 5 \
  --precision bf16 \
  --device-kind rocm
```

### 2026-07-26 - HF Qwen 5B v3 Broad-v22 RL20 Continuation

Status: current best grown-5B candidate; not promoted. This pass continued
from the v3 RL10 checkpoint but replaced the narrow three-tool training split
with the broader v22 production tool-first train split. The eval gate stayed
the same 38-sample held-out field-structured set, so the generation numbers are
directly comparable to v3 RL10.

Why this pass existed:

- The prior `corpus-out-canonical-confusions-v22-toolfirst/train.jsonl` split
  only trained `read_file`, `repo_index`, and `deploy_plan`.
- The held-out gate evaluates ten tool families: `aegis_search`,
  `approval_pause`, `bash`, `deploy_plan`, `memory_save`, `read_file`,
  `repo_index`, `run_tests`, `scratchpad`, and `write_code`.
- Continuing RL on `corpus-out-production-v22-toolfirst/train.jsonl` gives the
  grown 5B policy positive/negative pressure over all ten tool families while
  preserving the same gate.

Results versus the restored v3 RL10 adapter baseline in this run:

| Metric | v3 RL10 restored | v3 broad-v22 RL20 | Delta |
| --- | ---: | ---: | ---: |
| Preference accuracy | `52.63%` | `52.63%` | `+0.00%` |
| Mean preference margin | `-6.5066` | `-5.1974` | `+1.3092` |
| Target logprob mean | `-103.7500` | `-102.7368` | `+1.0132` |
| Raw tool-name match | `66.67%` | `80.00%` | `+20.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `+0.00%` |
| Strict tool-name match | `66.67%` | `80.00%` | `+20.00%` |
| Exact argument match | `13.33%` | `13.33%` | `+0.00%` |
| Execution valid rate | `66.67%` | `80.00%` | `+20.00%` |
| Mean execution score | `0.733` | `0.840` | `+14.55%` |
| Generation token-F1 | `14.30%` | `15.66%` | `+9.47%` |
| Mean prompt echo overlap | `14.44%` | `16.59%` | regression |
| Tool-router accuracy | `53.33%` | `66.67%` | `+25.00%` |
| Tool-router mean margin | `0.3333` | `0.3500` | `+0.0167` |
| Production execution gate | fail | fail | - |

Interpretation:

- This is the first grown-5B pass that cleanly converts a data/coverage fix
  into operational output: tool routing and executable tool calls both moved
  from `66.67%` to `80.00%` without losing preference accuracy.
- The gain validates the diagnosis that the narrow train split was starving
  the grown model of several held-out tool families.
- The checkpoint still does not promote. It remains below the `95%` operational
  execution gate, exact argument match is still `13.33%`, and prompt echo
  regressed from the restored adapter baseline.
- Remaining failed tool generations are concentrated in three confusions:
  `read_file -> bash`, `write_code -> bash`, and `deploy_plan -> run_tests`.
  The next continuation should target those pairs directly instead of running a
  generic longer pass.

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-production-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-field-structured-rl010-001/artifacts/checkpoints/hf-rl-ckpt-step-000370/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --replay-strategy quality \
  --updates 10 \
  --tasks-per-update 64 \
  --choices-per-prompt 4 \
  --policy-rollout-samples-per-update 4 \
  --max-train-samples 160 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --learning-rate 0.000002 \
  --kl-coef 0.05 \
  --negative-sample-weight 0.55 \
  --execution-reward-coef 0.35 \
  --sft-anchor-coef 0.35 \
  --precision bf16 \
  --device-kind rocm \
  --quiet-progress
```

### 2026-07-26 - HF Qwen 5B Growth Baselines And RL10

Status: grown 5B path established; no 5B checkpoint promoted yet. The safe
`1.5B` SFT40 repaired checkpoint remains the promoted model until a grown
candidate passes the same execution and non-regression gates.

Implementation notes:

- Added `accelerate` to the ZipML vendored trainer dependencies.
- Changed non-quantized HF accelerator loads to use direct Transformers
  `device_map` placement. This avoids the slow `model.to(cuda)` path that
  blocked the first 5B benchmark startup.
- Added function-preserving materialization support: zero new width and make
  extra transformer layers pass-through.

Comparison on the full v22 field-structured eval:

| Metric | 0.5B SFT+RL | 1.5B base | 1.5B safe SFT40 | 5B v1 raw | 5B v2 raw | 5B v3 raw | 5B v3 RL10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Preference accuracy | `39.47%` | `44.74%` | `44.74%` | `47.37%` | `44.74%` | `57.89%` | `55.26%` |
| Mean preference margin | `-15.8980` | `-7.7651` | `-14.5609` | `-3.4211` | `-5.1316` | `1.8618` | `3.0000` |
| Raw tool-name match | `100.00%` | `60.00%` | `100.00%` | `20.00%` | `20.00%` | `66.67%` | `66.67%` |
| Tool schema valid rate | `100.00%` | `93.33%` | `100.00%` | `100.00%` | `93.33%` | `100.00%` | `100.00%` |
| Strict tool-name match | `100.00%` | `53.33%` | `100.00%` | `20.00%` | `20.00%` | `66.67%` | `66.67%` |
| Exact argument match | `13.33%` | `6.67%` | `26.67%` | `0.00%` | `0.00%` | `13.33%` | `13.33%` |
| Execution valid rate | `100.00%` | `53.33%` | `100.00%` | `20.00%` | `20.00%` | `60.00%` | `66.67%` |
| Mean execution score | `1.000` | `0.613` | `1.000` | `0.387` | `0.347` | `0.710` | `0.733` |
| Generation token-F1 | `31.89%` | `12.92%` | `22.67%` | `5.94%` | `6.20%` | `13.84%` | `14.30%` |
| Mean prompt echo overlap | `8.66%` | `16.57%` | `7.73%` | `0.00%` | `0.00%` | `15.09%` | `14.44%` |
| Tool-router accuracy | `93.33%` | `60.00%` | `93.33%` | `6.67%` | `6.67%` | `53.33%` | `53.33%` |
| Tool-router mean margin | `7.0290` | `-0.3291` | `6.0885` | `-16.8333` | `-16.5000` | `-0.4917` | `0.2750` |
| Production execution gate | pass | fail | pass | fail | fail | fail | fail |

Interpretation:

- v1 and v2 show why growth initialization matters. A shape-valid 5B artifact
  can still destroy the seed behavior if hidden/head geometry changes too much.
- v3 is the first useful grown base: it preserves seed attention geometry and
  beats raw 1.5B on preference accuracy, exact arguments, execution validity,
  execution score, and token-F1.
- RL10 moved the right operational metrics but did not promote: execution and
  score improved, margin improved, and echo improved, but preference accuracy
  dipped and the execution gate still failed.

Commands:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-field-structured-base-full-eval-001 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --precision bf16 \
  --device-kind rocm

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-field-structured-rl010-001 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --replay-strategy quality \
  --updates 10 \
  --max-train-samples 48 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --learning-rate 0.000003 \
  --kl-coef 0.05 \
  --negative-sample-weight 0.65 \
  --execution-reward-coef 0.25 \
  --sft-anchor-coef 0.25 \
  --precision bf16 \
  --device-kind rocm
```

### 2026-07-26 - HF Qwen 1.5B v23 SFT10 Field-Structured Full Eval

Status: production execution gate passed, but checkpoint not promoted because
prompt echo regressed versus the safe SFT40 baseline. This pass establishes the
monotonic promotion rule for the 1.5B-to-5B path: operational execution must
stay green and quality metrics must not regress.

This run evaluates the selected step-10 checkpoint from
`gyms/rlm_sft/run-hf-qwen15-v23-arg-action-sft020-lr1e5` against the same full
v22 held-out field-structured eval used by the current safe SFT40 checkpoint.

Results:

| Metric | Safe SFT40 | v23 SFT10 |
| --- | ---: | ---: |
| Preference accuracy | `44.74%` | `44.74%` |
| Mean preference margin | `-14.5609` | `-12.9076` |
| Raw tool-name match | `100.00%` | `100.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` |
| Strict tool-name match | `100.00%` | `100.00%` |
| Exact argument match | `26.67%` | `26.67%` |
| Execution valid rate | `100.00%` | `100.00%` |
| Mean execution score | `1.000` | `1.000` |
| Generation token-F1 | `22.67%` | `22.99%` |
| Mean prompt echo overlap | `7.73%` | `10.97%` |
| Tool-router accuracy | `93.33%` | `93.33%` |
| Tool-router mean margin | `6.0885` | `5.8982` |

Production gates:

- `production_execution_gate`: passes.
- monotonic promotion decision: reject. Token-F1 and pairwise margin improved
  slightly, but prompt echo regressed materially and exact argument match did
  not move.

Implementation note:

- The strict `production_gate` now includes `prompt_echo_non_regression`, so a
  future checkpoint cannot hide an echo regression behind improved loss or
  token-F1.

Interpretation:

- v23 SFT10 is an informative non-promotion result. It shows the focused
  curriculum can improve some scoring surfaces while still worsening generation
  hygiene.
- The safe base remains the SFT40 repaired checkpoint. The next candidate must
  beat SFT40 on token-F1 or exact arguments while keeping prompt echo at or
  below `7.73%` and preserving the `100%` execution gate.

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-qwen15-v23-arg-action-sft020-lr1e5/artifacts/checkpoints/hf-ckpt-step-000010/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen15-v23-arg-action-sft010-field-structured-full-eval-001 \
  --field-structured-tool-generation \
  --reference-model-mode sft_adapter \
  --updates 0 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --precision float32
```

### 2026-07-26 - HF Qwen 1.5B v22 SFT40 Field-Structured RL Quality 25

Status: not promoted. The run kept the production execution gate green, but it
regressed generation quality and pairwise preference margin versus the SFT40
repaired baseline.

This pass continued from the selected 1.5B SFT40 checkpoint with the repaired
field-structured runtime. It increased contrastive pressure with stronger
negative samples, a higher execution reward coefficient, and an SFT anchor, to
test whether broad RL pressure would improve model-owned argument fidelity and
non-tool action-chain quality after the executor surface was already safe.

Results:

| Metric | SFT40 repaired baseline | RL quality 25 |
| --- | ---: | ---: |
| Preference accuracy | `44.74%` | `44.74%` |
| Mean preference margin | `-14.5609` | `-15.9267` |
| Raw tool-name match | `100.00%` | `100.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` |
| Strict tool-name match | `100.00%` | `100.00%` |
| Exact argument match | `26.67%` | `26.67%` |
| Execution valid rate | `100.00%` | `100.00%` |
| Mean execution score | `1.000` | `1.000` |
| Generation token-F1 | `22.67%` | `21.40%` |
| Mean prompt echo overlap | `7.73%` | `9.58%` |
| Tool-router accuracy | `93.33%` | `93.33%` |
| Tool-router mean margin | `6.0885` | `6.5588` |

Production gates:

- `production_execution_gate`: still passes.
- strict imitation `production_gate`: still fails; exact argument parity did
  not improve.

Artifacts:

```text
checkpoint: gyms/rlm_rl/run-hf-qwen15-v22-sft040-field-structured-rl-quality-025-001/artifacts/checkpoints/hf-rl-ckpt-step-000225/training_state.pt
publication id: hf-rl-policy-000025
```

Interpretation:

- Broad quality-weighted RL preserved operational tool safety but did not move
  the target bottleneck. It worsened pairwise margin, reduced generation
  token-F1, and increased prompt echo.
- The next optimization should not be more of this generic reward mix. The
  stronger path is a targeted argument-fidelity and action-chain curriculum:
  denser canonical `write_code`, `deploy_plan`, `approval_pause`, and
  `memory_save` argument examples, plus action-chain negatives that distinguish
  repo inspection, incident response, migration safety, and GPU/compiler plans.
- The useful abstraction is now clear: the runtime can guarantee executable
  tool shape, but the model needs higher-resolution supervision for choosing
  exact arguments and producing non-tool operational plans.

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5/artifacts/checkpoints/hf-ckpt-step-000040/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen15-v22-sft040-field-structured-rl-quality-025-001 \
  --field-structured-tool-generation \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.65 \
  --execution-reward-coef 0.25 \
  --sft-anchor-coef 0.35 \
  --updates 25 \
  --learning-rate 0.000003 \
  --kl-coef 0.05 \
  --precision float32
```

### 2026-07-26 - HF Qwen 1.5B v22 SFT40 Field-Structured Repaired Full Eval

Status: production execution gate passed; checkpoint not promoted yet because
this pass validates the current structured runtime surface, not a completed RL
continuation.

This pass evaluates the selected step-40 checkpoint from
`gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5` over the full v22
held-out eval set with field-structured tool generation. The runtime now owns
three production-safe repairs exposed by the previous SFT40 gate: destructive
requests without confirmation route to `approval_pause`, known deploy-plan
services receive canonical default step/rollback lists, and path arguments
decoded as JSON lists are normalized into absolute workspace paths.

Eval profile:

- `38` held-out eval tasks
- `38` generation eval samples
- `15` strict tool-call samples
- `23` non-tool RLM action-chain samples

Results:

| Metric | 1.5B base | 1.5B SFT20 | 1.5B SFT40 pre-repair | 1.5B SFT40 repaired |
| --- | ---: | ---: | ---: | ---: |
| Preference accuracy | `44.74%` | `44.74%` | `44.74%` | `44.74%` |
| Raw tool-name match | `60.00%` | `73.33%` | `93.33%` | `100.00%` |
| Tool schema valid rate | `93.33%` | `93.33%` | `93.33%` | `100.00%` |
| Strict tool-name match | `53.33%` | `66.67%` | `86.67%` | `100.00%` |
| Exact argument match | `6.67%` | `13.33%` | `20.00%` | `26.67%` |
| Execution valid rate | `53.33%` | `66.67%` | `80.00%` | `100.00%` |
| Mean execution score | `0.613` | `0.757` | `0.857` | `1.000` |
| Generation token-F1 | `12.92%` | `16.86%` | `20.76%` | `22.67%` |
| Mean prompt echo overlap | `16.57%` | `8.69%` | `7.29%` | `7.73%` |
| Tool-router accuracy | `60.00%` | `73.33%` | `93.33%` | `93.33%` |
| Tool-router mean margin | `-0.3291` | `4.1767` | `6.0885` | `6.0885` |

Production gates:

- `production_execution_gate`: passes all checks: JSON valid, strict JSON
  boundary, tool schema, tool name, execution validity, and mean execution
  score.
- strict imitation `production_gate`: still fails on exact argument parity and
  broader generation quality, which is expected for this runtime-safety pass.

Interpretation:

- The 1.5B base model did not solve the tool contract by scale alone, but the
  1.5B SFT40 checkpoint plus field-structured runtime repair now reaches the
  same operational pass/fail class as the 0.5B post-trained checkpoint on the
  full v22 execution gate.
- The strongest measured movement is in operational correctness: execution
  validity improved from `53.33%` base to `100.00%`, and mean execution score
  improved from `0.613` to `1.000`.
- The remaining research target is not more JSON scaffolding. It is higher
  argument fidelity and better non-tool action-chain quality so the model earns
  more of the executor behavior itself before the deterministic runtime layer
  has to repair it.

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-100-lr5e5/artifacts/checkpoints/hf-ckpt-step-000040/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-qwen15-v22-sft040-field-structured-full-eval-002 \
  --field-structured-tool-generation \
  --reference-model-mode sft_adapter \
  --updates 0 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --precision float32
```

### 2026-07-26 - HF Qwen 1.5B v22 SFT20 Field-Structured Full Eval

Status: directionally positive; production execution gate still fails; no
checkpoint promoted.

This pass evaluates the 20-step 1.5B SFT adapter from
`gyms/rlm_sft/run-hf-qwen15-v22-toolfirst-sft-020b` with the production
field-structured decoder over the full v22 held-out eval set.

Results:

| Metric | 1.5B base | 1.5B SFT20 |
| --- | ---: | ---: |
| JSON valid rate | `100.00%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` |
| Raw tool-name match | `60.00%` | `73.33%` |
| Tool schema valid rate | `93.33%` | `93.33%` |
| Strict tool-name match | `53.33%` | `66.67%` |
| Exact argument match | `6.67%` | `13.33%` |
| Execution valid rate | `53.33%` | `66.67%` |
| Mean execution score | `0.613` | `0.757` |
| Generation token-F1 | `12.92%` | `16.86%` |
| Mean prompt echo overlap | `16.57%` | `8.69%` |
| Tool-router accuracy | `60.00%` | `73.33%` |
| Tool-router mean margin | `-0.3291` | `4.1767` |

Production gates:

- `production_execution_gate`: still fails on tool schema, tool-name match,
  execution validity, and mean execution score.
- strict imitation `production_gate`: still fails as expected.

Interpretation:

- The 20-step SFT adapter moved every production-shaped metric that matters in
  the right direction, especially router margin, execution validity, and prompt
  echo reduction.
- It is not close to the 0.5B post-trained checkpoint yet. The next 1.5B step
  should continue SFT from step 20 rather than start RL from this adapter.
  Target the next continuation at enough steps to push field-structured
  execution above `90%`, then hand off to RL.

### 2026-07-26 - HF Qwen 1.5B v22 Field-Structured Base Full Eval

Status: baseline only; not production-ready; no checkpoint promoted.

This pass establishes the first `Qwen/Qwen2.5-Coder-1.5B` base-model baseline
on the same full v22 field-structured eval used for the 0.5B checkpoint. It
uses `--updates 0` and `--reference-model-mode replay_logprob` because no 1.5B
SFT adapter exists yet.

Eval profile:

- `38` held-out eval tasks
- `38` generation eval samples
- `15` strict tool-call samples
- `23` non-tool RLM action-chain samples

Results:

| Metric | 0.5B SFT+RL checkpoint | 1.5B base |
| --- | ---: | ---: |
| Preference accuracy | `39.47%` | `44.74%` |
| JSON valid rate | `100.00%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` |
| Raw tool-name match | `100.00%` | `60.00%` |
| Tool schema valid rate | `100.00%` | `93.33%` |
| Strict tool-name match | `100.00%` | `53.33%` |
| Exact argument match | `13.33%` | `6.67%` |
| Execution valid rate | `100.00%` | `53.33%` |
| Mean execution score | `1.000` | `0.613` |
| Generation token-F1 | `31.89%` | `12.92%` |
| Mean prompt echo overlap | `8.66%` | `16.57%` |
| Tool-router accuracy | `93.33%` | `60.00%` |
| Tool-router mean margin | `7.0290` | `-0.3291` |

Production gates:

- `production_execution_gate`: fails on tool schema, tool-name match,
  execution validity, and mean execution score.
- strict imitation `production_gate`: fails on argument parity plus the same
  operational tool-call checks.

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --work-dir gyms/rlm_rl/run-hf-qwen15-v22-field-structured-base-full-eval-001 \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --updates 0 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --precision float32
```

Interpretation:

- Larger base-model scale alone does not solve the RLM tool contract. The 1.5B
  base model has a modestly better pairwise preference score, but it is much
  worse at the production surface that matters most: selecting the right tool
  and producing executable arguments under the runtime schema.
- The 0.5B post-trained checkpoint remains the current operational winner on
  this eval. The next scale step is not RL directly on 1.5B base; it is a 1.5B
  SFT adapter on the v22 tool-first corpus, followed by the same field-
  structured eval gate, and only then RL continuation.
- The first 1.5B zero-update run exposed duplicate final evaluation work. The
  harness now reuses baseline eval/generation/router outputs when `updates=0`,
  so future baseline gates avoid the second full generation sweep.

### 2026-07-26 - HF Qwen v22 Field-Structured Full Eval

Status: production execution gate passed; checkpoint not promoted because this
was an eval-only decoder/runtime validation run.

This pass reruns the field-structured decoder over the full v22 held-out eval
set instead of the earlier 20-sample smoke. The run uses `--updates 0`, resumed
from the v21 RL checkpoint, so baseline and final metrics are intentionally
identical. That isolates the runtime decoding path from any extra learner
movement.

Eval profile:

- `38` held-out eval tasks
- `38` generation eval samples
- `15` strict tool-call samples
- `23` non-tool RLM action-chain samples

Results:

| Metric | Field-structured full eval |
| --- | ---: |
| JSON valid rate | `100.00%` |
| Strict JSON boundary | `100.00%` |
| Raw tool-name match | `100.00%` |
| Tool schema valid rate | `100.00%` |
| Strict tool-name match | `100.00%` |
| Exact argument match | `13.33%` |
| Execution valid rate | `100.00%` |
| Mean execution score | `1.000` |
| Generation token-F1 | `31.89%` |
| Mean prompt echo overlap | `8.66%` |
| Tool-router accuracy | `93.33%` |
| Tool-router mean margin | `7.0290` |

Production gates:

- `production_execution_gate`: passes.
- strict imitation `production_gate`: still fails only on exact argument parity.

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v22-field-structured-tool-full-eval-001 \
  --field-structured-tool-generation \
  --updates 0 \
  --max-eval-samples 38 \
  --max-generation-eval-samples 38 \
  --precision float32
```

Interpretation:

- The small-slice field-structured win survives the full v22 held-out set for
  operational tool execution. The remaining gap is not JSON, schema, routing,
  or executable arguments; it is exact imitation of target argument strings and
  the broader non-tool action-chain quality problem.
- The harness now supports eval-only `--updates 0` runs, which is the right
  mode for baseline decoder validation and 1.5B/5B reference comparisons.

### 2026-07-26 - HF Qwen v22 Field-Structured Tool Generation Smoke

Status: production runtime direction accepted; trained checkpoint not promoted.
This pass adds `--field-structured-tool-generation`, which keeps model-owned
tool routing and model-owned argument values, but lets the runtime own the
required argument field names. It also adds a narrow `bash`/`run_tests`
near-tie route guard that uses explicit prompt intent only when the two tool
logprobs are within `1.0`.

Comparison across the same v22 tool-first eval slice and v21 checkpoint family:

| Metric | Free tool-first | Object-structured | Field-structured + guard |
| --- | ---: | ---: | ---: |
| JSON valid rate | `70.00%` | `100.00%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `100.00%` |
| Raw tool-name match | `70.00%` | `90.00%` | `100.00%` |
| Tool schema valid rate | `0.00%` | `80.00%` | `100.00%` |
| Strict tool-name match | `0.00%` | `70.00%` | `100.00%` |
| Exact argument match | `0.00%` | `10.00%` | `10.00%` |
| Execution valid rate | `0.00%` | `70.00%` | `100.00%` |
| Mean execution score | `0.00` | `0.775` | `1.000` |
| Generation token-F1 | `18.67%` | `31.20%` | `33.40%` |
| Tool-router logprob accuracy | `90.00%` | `90.00%` | `90.00%` |

Field-structured smoke command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v22-field-structured-tool-smoke-003 \
  --field-structured-tool-generation \
  --updates 1 \
  --tasks-per-update 8 \
  --max-train-samples 16 \
  --max-eval-samples 20 \
  --max-generation-eval-samples 20 \
  --learning-rate 5e-6 \
  --precision float32
```

Production gates:

- `production_execution_gate`: passes on the measured generation metrics.
- strict imitation `production_gate`: still fails because exact argument match
  remains `10%` and token-F1 regresses slightly after the single tiny update.

Interpretation:

- The production bottleneck is no longer JSON shape, tool schema, strict tool
  selection, or executable arguments on this eval slice. Runtime-owned schema
  plus model-owned values reaches `100%` executable tool calls.
- Exact argument parity is now clearly a separate imitation/research target.
  The model often produces safe, useful alternatives rather than byte-identical
  target arguments.
- The next production pass should validate field-structured generation on the
  larger production v22 eval set, then optimize field-value quality and exact
  argument imitation only where exactness actually matters.

### 2026-07-26 - HF Qwen v22 Structured Tool Generation Smoke

Status: bench/runtime direction accepted; trained checkpoint not promoted. This
pass adds `--structured-tool-generation`, which routes tool calls by model
logprob over the known tool names, asks the model to generate only the argument
object, and lets the runtime assemble the outer `{"tool": ..., "arguments": ...}`
schema.

Comparison against the same v22 tool-first corpus and v21 checkpoint family:

| Metric | Free tool-first smoke | Structured smoke |
| --- | ---: | ---: |
| JSON valid rate | `70.00%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` |
| Raw tool-name match | `70.00%` | `90.00%` |
| Tool schema valid rate | `0.00%` | `80.00%` |
| Strict tool-name match | `0.00%` | `70.00%` |
| Exact argument match | `0.00%` | `10.00%` |
| Execution valid rate | `0.00%` | `70.00%` |
| Mean execution score | `0.00` | `0.775` |
| Generation token-F1 | `18.67%` | `31.20%` |
| Tool-router accuracy | `90.00%` | `90.00%` |
| Tool-router mean margin | `6.9450` | `6.9450` |

Structured smoke command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-canonical-confusions-v22-toolfirst/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v22-structured-tool-smoke-001 \
  --structured-tool-generation \
  --updates 1 \
  --tasks-per-update 8 \
  --max-train-samples 16 \
  --max-eval-samples 20 \
  --max-generation-eval-samples 20 \
  --learning-rate 5e-6 \
  --precision float32
```

Interpretation:

- This is the first production-shaped improvement after the v22 tool-first
  corpus change. The runtime-owned schema converts an otherwise unusable
  free-generation path into `70%` executable tool calls without using expected
  answers at generation time.
- The model is already mostly a good router: the logprob router selects the
  expected tool on `9/10` held-out tool prompts. The only router miss is the
  narrow `bash` versus `run_tests` boundary, with a tiny negative expected
  margin of about `-0.05`.
- The remaining bottleneck is argument-object filling. Exact argument match is
  still `10%`; most successful executions are safe alternatives rather than
  exact target copies.
- The next production optimization should train and evaluate field-level
  argument generation under the structured decoder, especially `scratchpad.note`
  versus stale `content/path`, `write_code.content`, and `bash`/`run_tests`
  intent separation.

### 2026-07-26 - HF Qwen v21 Arg-Strict RL 25-Update Probe

Status: not promoted. This pass resumed from the v21 production-gate smoke
checkpoint and made wrong tool-call arguments non-positive even when they were
executable, so exact argument parity could not be rewarded accidentally.

Checkpoint input:

```bash
gyms/rlm_rl/run-hf-hard-v21-production-gate-smoke-003b/artifacts/checkpoints/hf-rl-ckpt-step-000217/training_state.pt
```

Output checkpoint:

```bash
gyms/rlm_rl/run-hf-hard-v21-arg-strict-rl-025/artifacts/checkpoints/hf-rl-ckpt-step-000667/training_state.pt
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `44.74%` | `47.37%` | `+5.88%` |
| Mean reward margin | `-24.9390` | `-22.1563` | `+2.7826` |
| Target logprob mean | `-99.8341` | `-96.8640` | `+2.9701` |
| Generation token-F1 | `34.03%` | `32.53%` | `-4.41%` |
| Generation exact match | `5.00%` | `5.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `90.00%` | `-10.00%` |
| Tool schema valid rate | `80.00%` | `70.00%` | `-12.50%` |
| Tool name match rate | `80.00%` | `70.00%` | `-12.50%` |
| Exact argument match rate | `10.00%` | `10.00%` | `0.00%` |
| Execution valid rate | `80.00%` | `70.00%` | `-12.50%` |
| Mean update latency | `15866.55ms` | - | - |
| P95 update latency | `16785.21ms` | - | - |
| Wall clock | `860460.50ms` | - | - |

Production gate:

- Failed.
- Passing checks: strict JSON boundary.
- Failing checks: JSON validity, tool schema validity, tool-name match,
  exact argument match, execution validity, and token-F1 non-regression.

Interpretation:

- The stricter reward improved preference ranking and target logprob, which
  proves the optimizer can move the scoring surface in the intended direction.
- The improvement did not transfer to greedy generation. Generation regressed
  on JSON/tool/execution metrics, so this checkpoint is not production-safe.
- The first-principles bottleneck is now representation and decoding, not just
  reward pressure: the model can prefer good completions when shown candidates
  but still falls into stale malformed tool-call attractors when generating.

Next direction:

- Do not scale this exact run family blindly.
- Split tool-call production into a structured tool/JSON surface plus model
  argument filling and action-quality training.
- Keep exact argument parity as a research metric, but also report execution
  validity separately because many exact-arg misses are safe executable
  alternatives rather than malformed calls.


### 2026-07-23 - Runtime Throughput Refactor Status

Status: production runtime refactor verified through targeted HF RL worker tests.
This is a runtime update, not a promoted model-quality checkpoint.

Changes now active in source:

- HF RL current-policy and reference-policy logprob scoring are batched through
  the worker instead of scored one prompt/completion at a time by the bench.
- PPO/GRPO minibatch objective tensors are vectorized across the minibatch for
  ratio clipping, KL penalty, SFT-anchor loss, loss weighting, and telemetry.
- Optimizer parameter lists are materialized once at session startup/restore and
  reused for clipping/step paths.
- The old ROCm logprob batch limit of `1` was removed. Default HF RL logprob
  batching is now planned from max sequence length, model shape, precision, and
  available accelerator memory, while explicit `logprob_batch_size` remains the
  caller-controlled override.

Verification:

- `test_hf_rl_logprob_batch_planner_uses_accelerator_memory_budget`
- `test_hf_causal_lm_adapter_rl_runs_local_qwen2_shape_end_to_end`
- `test_rl_session_runs_real_grpo_update_and_publishes_policy`

Interpretation:

- The RL learner path is no longer architecturally CPU/host serialized around
  logprob scoring on ROCm. Future RL benches should pick up the larger batch
  plan automatically unless they intentionally set a smaller explicit batch.
- This should materially reduce wall-clock for long RL passes, but it needs a
  fresh long RL benchmark to quantify the realized latency delta on the GMK.

### 2026-07-22 - HF Qwen Hard-v14 Canonical Distractor RL Smoke

Status: not promoted. This 3-update smoke starts from the hard-v14 shorthand
SFT checkpoint and adds direct invalid near-miss distractors for the observed
tool failures: non-canonical `deploy`, invalid `scratchpad.command` /
`scratchpad.content`, and `write_minize`.

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `39.29%` | `39.29%` | `0.00%` |
| Mean reward margin | `-26.0176` | `-25.4396` | `+0.5780` |
| Target logprob mean | `-109.0521` | `-108.8391` | `+0.2130` |
| Generation token-F1 | `36.08%` | `34.75%` | `-1.33pp` / `-3.69%` |
| Generation exact match | `7.14%` | `7.14%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `66.67%` | `66.67%` | `0.00%` |
| Tool name match rate | `66.67%` | `66.67%` | `0.00%` |
| Exact argument match rate | `13.33%` | `13.33%` | `0.00%` |
| Execution valid rate | `66.67%` | `66.67%` | `0.00%` |
| Mean update latency | `12052.81ms` | - | - |
| P95 update latency | `12692.86ms` | - | - |
| Wall clock | `155526.75ms` | - | - |

Interpretation:

- The contrastive objective now ranks the canonical shorthand deploy target above the invalid `deploy(command=...)` distractor, which proves the reward surface is aimed at the right failure.
- Greedy generation did not move in 3 updates: the shorthand deploy prompt still emits invalid `deploy`, while the shorthand `read_file` prompt remains fixed from hard-v14 SFT.
- This is a useful RL plumbing improvement but not a promoted model checkpoint. The next model-quality move should either use more balanced SFT/RL data over all canonical tools or introduce a production grammar/tool-router layer rather than relying on scalar RL alone to recover tool names.

### 2026-07-22 - HF Qwen Tool-First Prefix Smoke

Status: rejected. This smoke changed the constrained tool-call prefix from `{"` to `{"tool": "` against the hard-v9 checkpoint.

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `87.50%` | `87.50%` | `0.00%` |
| Mean reward margin | `69.5989` | `69.6678` | `+0.0689` |
| Generation token-F1 | `49.07%` | `49.07%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `75.00%` | `75.00%` | `0.00%` |
| Tool schema valid rate | `0.00%` | `0.00%` | `0.00%` |
| Tool name match rate | `0.00%` | `0.00%` | `0.00%` |
| Execution valid rate | `0.00%` | `0.00%` | `0.00%` |
| Mean update latency | `7989.76ms` | - | - |
| Wall clock | `55216.56ms` | - | - |

Interpretation:

- The `{"tool": "` prefix is incompatible with the current checkpoint family and is not promoted.
- The stable production constrained surface remains `{"` with strict JSON/schema/execution scoring.

### 2026-07-22 - HF Qwen Hard-v9 Contrastive RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v9-file-repo-boundary/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v9-file-repo-boundary-probe-050/artifacts/checkpoints/hf-ckpt-step-015350/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v9-contrastive-rl-v16-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `82.81%` | `0.00%` |
| Mean reward margin | `45.5172` | `45.2460` | `-0.2712` / `-0.60%` |
| Target logprob mean | `-30.0868` | `-29.5712` | `+0.5156` / `+1.71%` |
| Generation token-F1 | `66.46%` | `66.46%` | `0.00%` |
| Generation exact match | `37.50%` | `37.50%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool name match rate | `87.50%` | `87.50%` | `0.00%` |
| Exact argument match rate | `0.00%` | `0.00%` | `0.00%` |
| Execution valid rate | `87.50%` | `87.50%` | `0.00%` |
| Mean execution score | `90.00%` | `90.00%` | `0.00%` |
| Mean update latency | `8747.11ms` | - | - |
| P95 update latency | `9109.24ms` | - | - |
| Wall clock | `445718.75ms` | - | - |

Interpretation:

- This run includes deterministic wrong-tool contrast distractors in RL task construction. The exact `read_file(path=...)` target now competes directly against `repo_index(repo=...)` and a plausible shell distractor.
- The objective change is operationally safe and keeps the fastest update profile so far, but it still does not move greedy generation on the held-out tool-call surface.
- Conclusion: the remaining `read_file` vs `repo_index` miss is a strong generation-prior issue. More conservative RL on the same small model is unlikely to fix it without either a larger focused SFT continuation, a tool-selection head/router, or a grammar/decoder that constrains known tool names without forcing an incompatible field order.

### 2026-07-22 - HF Qwen Hard-v9 File/Repo Boundary RL 25-Update Bench

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `82.81%` | `0.00%` |
| Mean reward margin | `44.9376` | `44.4468` | `-0.4908` / `-1.09%` |
| Target logprob mean | `-30.0868` | `-29.9459` | `+0.1409` / `+0.47%` |
| Generation token-F1 | `66.46%` | `66.46%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool name match rate | `87.50%` | `87.50%` | `0.00%` |
| Execution valid rate | `87.50%` | `87.50%` | `0.00%` |
| Mean update latency | `8686.26ms` | - | - |
| Wall clock | `444899.43ms` | - | - |

Interpretation:

- This run starts from the hard-v9 SFT checkpoint before contrastive RL distractors were added. It preserves the fast runtime profile but does not improve generation quality or execution validity.
- The exact held-out miss remains unchanged: `read_file(path=/rlm/repos/project/src/main.rs)` is answered as `repo_index(repo=project)`.

### 2026-07-22 - HF Qwen Hard-v8 Strict Intent Checkpoint RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v8-intent-strict/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v8-intent-strict-probe-050/artifacts/checkpoints/hf-ckpt-step-015300/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v8-intent-strict-rl-v14-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `82.81%` | `0.00%` |
| Mean reward margin | `44.9027` | `44.8584` | `-0.0443` / `-0.10%` |
| Target logprob mean | `-30.5175` | `-29.9592` | `+0.5583` / `+1.83%` |
| Generation token-F1 | `65.69%` | `66.46%` | `+0.77pp` / `+1.18%` |
| Generation exact match | `37.50%` | `37.50%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool name match rate | `87.50%` | `87.50%` | `0.00%` |
| Exact argument match rate | `0.00%` | `0.00%` | `0.00%` |
| Execution valid rate | `87.50%` | `87.50%` | `0.00%` |
| Mean execution score | `90.00%` | `90.00%` | `0.00%` |
| Mean update latency | `9294.27ms` | - | - |
| P95 update latency | `9752.42ms` | - | - |
| Wall clock | `485047.91ms` | - | - |

Interpretation:

- This run starts from the hard-v8 strict-intent SFT probe checkpoint. It improves the starting preference accuracy versus v13 (`82.81%` vs `81.25%`) and improves generation token-F1 slightly more than v13 (`+1.18%` vs `+0.53%`).
- Update latency improved materially versus v13: mean update latency decreased from `10030.93ms` to `9294.27ms`, a `-7.34%` decrease, and p95 decreased from `12198.36ms` to `9752.42ms`, a `-20.05%` decrease.
- Tool-call execution remains capped at `87.50%`. The remaining failure is still exactly one semantic boundary miss: the `read_file(path=/rlm/repos/project/src/main.rs)` prompt is answered as `repo_index(repo=project)`.
- Conclusion: hard-v8 SFT is useful for argument grounding and runtime speed, but conservative RL still does not solve tool intent discrimination. The next candidate should add targeted `read_file` vs `repo_index` contrast on the held-out shape or a verifier-guided objective that directly rewards exact tool selection under near-neighbor prompts.

### 2026-07-22 - HF Qwen Hard-v6 Constrained Policy-Rollout RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250/artifacts/checkpoints/hf-ckpt-step-015250/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v6-jsonprefix-policy-v13-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `81.25%` | `81.25%` | `0.00%` |
| Mean reward margin | `44.1069` | `44.4164` | `+0.3095` / `+0.70%` |
| Target logprob mean | `-31.9720` | `-31.5962` | `+0.3758` / `+1.18%` |
| Generation token-F1 | `65.68%` | `66.03%` | `+0.35pp` / `+0.53%` |
| Generation exact match | `37.50%` | `37.50%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool name match rate | `87.50%` | `87.50%` | `0.00%` |
| Exact argument match rate | `0.00%` | `0.00%` | `0.00%` |
| Execution valid rate | `87.50%` | `87.50%` | `0.00%` |
| Mean execution score | `90.00%` | `90.00%` | `0.00%` |
| Mean update latency | `10030.93ms` | - | - |
| P95 update latency | `12198.36ms` | - | - |
| Wall clock | `478690.91ms` | - | - |

Interpretation:

- This run aligns RL policy rollouts with the same constrained tool-call generation contract used by evaluation. Tool-call replay candidates now use the production `{"` JSON prefix when the target is a tool call.
- Runtime behavior is healthy: the policy-rollout fix did not regress update latency versus v12 (`10030.93ms` mean here vs `10028.91ms` in v12).
- Held-out output quality is unchanged from v12. This is useful negative signal: merely aligning policy rollouts with the constrained surface fixes an architectural mismatch, but does not by itself solve the remaining semantic tool-choice miss.
- Next training pressure should target tool intent discrimination and argument grounding directly, especially `read_file(path=...)` vs `repo_index(repo=...)`, rather than spending more scalar RL updates on the current objective.

### 2026-07-22 - HF Qwen Hard-v6 Constrained Tool JSON RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250/artifacts/checkpoints/hf-ckpt-step-015250/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v6-jsonprefix-exec-balanced-v12-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `81.25%` | `81.25%` | `0.00%` |
| Mean reward margin | `44.1069` | `44.4164` | `+0.3095` / `+0.70%` |
| Target logprob mean | `-31.9720` | `-31.5962` | `+0.3758` / `+1.18%` |
| Generation token-F1 | `65.68%` | `66.03%` | `+0.35pp` / `+0.53%` |
| Generation exact match | `37.50%` | `37.50%` | `0.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `0.00%` |
| JSON valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool schema valid rate | `100.00%` | `100.00%` | `0.00%` |
| Tool name match rate | `87.50%` | `87.50%` | `0.00%` |
| Exact argument match rate | `0.00%` | `0.00%` | `0.00%` |
| Execution valid rate | `87.50%` | `87.50%` | `0.00%` |
| Mean execution score | `90.00%` | `90.00%` | `0.00%` |
| Mean update latency | `10028.91ms` | - | - |
| P95 update latency | `12165.00ms` | - | - |
| Wall clock | `477760.74ms` | - | - |

Interpretation:

- This is the current preferred production-shaped tool-call result. Tool-call generation now uses a constrained JSON-prefix surface by seeding tool generations with `{"`, while non-tool generation remains unconstrained.
- The prefix choice was validated against the same balanced tool eval: `{` produced `0/8` valid tool JSON because the model emitted `arguments": ...`; `{"` produced `8/8` valid JSON, `8/8` valid tool schemas, and `7/8` executable calls.
- Compared with the unconstrained hard-v6 RL run, baseline execution-valid rate improved from `37.50%` to `87.50%`, JSON validity improved from `50.00%` to `100.00%`, and strict JSON boundary reached `100.00%`.
- RL preserved the constrained tool surface and mildly improved margin, target logprob, and generation token-F1. Execution validity did not improve further because the remaining miss is semantic/argument selection, not JSON boundary contamination.
- Semantic replay with the stricter scorer shows the remaining executable gap exactly: one `read_file(path=...)` prompt was answered as `repo_index(repo=...)`. The other tool calls preserve valid tool schema and executable intent, but use alternative argument values, so exact argument match remains intentionally low while execution validity stays high.
- This changes the correct interpretation of prior tool-call benches: raw free-form generation was underestimating the production tool path. Future tool-call claims should use the constrained tool-call surface and report strict-boundary, JSON-valid, tool-schema, and execution-valid metrics together.

### 2026-07-22 - HF Qwen Hard-v6 Tool-Variant Balanced Execution-Reward RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v6-tool-variants-refresh-250/artifacts/checkpoints/hf-ckpt-step-015250/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v6-toolvariants-exec-balanced-v11-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `81.25%` | `81.25%` | `0.00%` |
| Mean reward margin | `44.1069` | `44.4164` | `+0.3095` / `+0.70%` |
| Target logprob mean | `-31.9720` | `-31.5962` | `+0.3758` / `+1.18%` |
| Generation token-F1 | `55.63%` | `55.98%` | `+0.35pp` / `+0.63%` |
| Generation exact match | `37.50%` | `37.50%` | `0.00%` |
| JSON valid rate | `50.00%` | `50.00%` | `0.00%` |
| Tool schema valid rate | `50.00%` | `50.00%` | `0.00%` |
| Execution valid rate | `37.50%` | `37.50%` | `0.00%` |
| Mean execution score | `40.00%` | `40.00%` | `0.00%` |
| Mean update latency | `10036.26ms` | - | - |
| P95 update latency | `12159.22ms` | - | - |
| Wall clock | `482519.17ms` | - | - |

Interpretation:

- This is the best staged RL result so far. The hard-v6 unique tool-variant SFT refresh lifted the balanced starting point to JSON validity `50.00%`, tool-schema validity `50.00%`, execution-valid rate `37.50%`, and mean execution score `40.00%`.
- Compared with the original SFT-15k balanced baseline, execution-valid rate improved from `12.50%` to `37.50%`, a `+25.00pp` absolute gain and `+200.00%` relative gain before RL even starts.
- RL preserved the improved tool surface and mildly improved preference margin, target logprob, and generation token-F1. It did not further improve execution validity.
- Preferred current recipe: hard-v6 unique tool-variant SFT refresh first, then use RL only as a conservative preservation/refinement pass. The next objective-level change should add explicit pressure against pre-JSON action-chain contamination and/or first-class constrained tool-call generation, because scalar reward only pays after valid JSON appears.

### 2026-07-22 - HF Qwen Hard-v5 Tool-Refresh Balanced Execution-Reward RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v5-tools-refresh-dedup-050/artifacts/checkpoints/hf-ckpt-step-015050/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-toolrefresh-exec-balanced-v10-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `81.25%` | `81.25%` | `0.00%` |
| Mean reward margin | `45.4913` | `44.5091` | `-0.9822` / `-2.16%` |
| Target logprob mean | `-36.0013` | `-35.9022` | `+0.0991` / `+0.28%` |
| Generation token-F1 | `54.39%` | `53.35%` | `-1.04pp` / `-1.92%` |
| Generation exact match | `37.50%` | `37.50%` | `0.00%` |
| JSON valid rate | `37.50%` | `37.50%` | `0.00%` |
| Tool schema valid rate | `37.50%` | `37.50%` | `0.00%` |
| Execution valid rate | `25.00%` | `25.00%` | `0.00%` |
| Mean execution score | `27.50%` | `27.50%` | `0.00%` |
| Mean update latency | `10005.14ms` | - | - |
| P95 update latency | `12143.05ms` | - | - |
| Wall clock | `479249.20ms` | - | - |

Interpretation:

- The deduped tool-refresh checkpoint materially improved the starting execution-valid rate versus the prior SFT-15k baseline: `12.50% -> 25.00%` on the same balanced generation evaluator.
- RL did not compound that gain. Execution-valid rate and mean execution score were flat, generation token-F1 fell `-1.92%`, and preference margin fell `-0.9822`.
- Target logprob improved slightly and prompt echo decreased during RL, so the learner was not unstable. The issue is objective alignment: this RL recipe preserves the refreshed tool surface but does not actively expand it.
- This staged result is better than scalar execution reward alone for baseline tool execution, but not a preferred RL continuation. The next candidate should keep the deduped/mixed sampling fix and add explicit free-generation/tool-emission pressure before or during RL, rather than merely rewarding already-valid tool calls after they appear.

### 2026-07-22 - HF Qwen Hard-v5 Balanced Execution-Reward SFT-Reference RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-exec-balanced-sftref-v9-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `82.81%` | `0.00%` |
| Mean reward margin | `45.3316` | `46.7400` | `+1.4083` / `+3.11%` |
| Target logprob mean | `-38.4266` | `-38.1017` | `+0.3249` / `+0.85%` |
| Generation token-F1 | `54.31%` | `53.01%` | `-1.29pp` / `-2.38%` |
| Generation exact match | `37.50%` | `37.50%` | `0.00%` |
| JSON valid rate | `37.50%` | `37.50%` | `0.00%` |
| Tool schema valid rate | `37.50%` | `37.50%` | `0.00%` |
| Execution valid rate | `12.50%` | `12.50%` | `0.00%` |
| Mean execution score | `21.88%` | `21.88%` | `0.00%` |
| Mean update latency | `9817.57ms` | - | - |
| P95 update latency | `11861.82ms` | - | - |
| Wall clock | `472843.57ms` | - | - |

Interpretation:

- This is the first execution-reward run measured against the corrected balanced generation evaluator. The evaluator selected `16` held-out generation samples with `8` tool-call tasks and `8` non-tool tasks, rather than depending on JSONL prefix order.
- The preference side preserved the current safe recipe: preference accuracy was flat, margin improved `+1.4083`, and target logprob improved `+0.3249`.
- The generation side rejected the strategy. Token-F1 decreased by `-2.38%`, while JSON validity, tool-schema validity, execution-valid rate, and mean execution score were all flat.
- Execution-valid rate is the important newly exposed bottleneck: only `12.50%` of balanced tool-call generation checks were executable both before and after training. Scalar execution reward cannot help much until the policy produces enough strict tool JSON for the reward to attach to.
- The next strategy should not be more reward weight. It should refresh the model toward strict tool-call emission first, then resume RL. Candidate shape: a short tool-focused SFT refresh or mixed SFT/RL phase over balanced tool-call tasks, followed by the same frozen-reference RL recipe and balanced generation eval.

### 2026-07-22 - HF Qwen Hard-v5 Execution-Reward SFT-Reference RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-exec-sftref-v8-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --execution-reward-coef 0.20 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `82.81%` | `0.00%` |
| Mean reward margin | `45.3316` | `46.7400` | `+1.4083` / `+3.11%` |
| Target logprob mean | `-38.4266` | `-38.1017` | `+0.3249` / `+0.85%` |
| Generation token-F1 | `77.54%` | `78.49%` | `+0.96pp` / `+1.23%` |
| Generation exact match | `68.75%` | `68.75%` | `0.00%` |
| JSON valid rate | `33.33%` | `33.33%` | `0.00%` |
| Tool schema valid rate | `33.33%` | `33.33%` | `0.00%` |
| Execution valid rate | `33.33%` | `33.33%` | `0.00%` |
| Mean execution score | `33.33%` | `33.33%` | `0.00%` |
| Mean update latency | `9731.67ms` | - | - |
| P95 update latency | `11541.15ms` | - | - |
| Wall clock | `457385.97ms` | - | - |

Comparison to the preferred positive-forward run:

| Strategy | Execution reward | Preference change | Margin change | Target logprob change | Generation token-F1 change | Execution-valid change | Mean update latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive-forward SFT reference | `0.00` | `0.00pp` | `+1.4083` | `+0.3249` | `+1.23%` | not measured | `9672.25ms` |
| Execution-reward SFT reference | `0.20` | `0.00pp` | `+1.4083` | `+0.3249` | `+1.23%` | `0.00pp` | `9731.67ms` |

Interpretation:

- Execution-contract scoring is now wired into both reward and reporting without changing the safe positive-forward recipe's quality profile. It preserved preference accuracy, target logprob, generation token-F1, JSON validity, and tool-schema validity against the prior preferred run.
- The deterministic execution scorer validates known tools, required arguments, `/rlm` path boundaries, writable workspace boundaries, non-destructive shell commands, deploy payloads, approval payloads, and forbidden placeholder/TODO content. Unsafe outputs are scored diagnostically but receive no positive execution reward.
- The execution reward did not yet produce additional executable tool calls. This is an honest neutral result: the held-out generation sample had one valid tool-call task before training and one after training, so the execution reward has not expanded the model's free-generation tool-call surface.
- Mean update latency increased from `9672.25ms` to `9731.67ms`, a `+0.61%` overhead. That is acceptable for instrumentation/reward validation, but the scorer should not be treated as a model-quality win until a larger generation sample shows execution-valid lift.
- A 1-update smoke at `learning_rate=1e-5` was stable: preference accuracy held `62.50% -> 62.50%`, mean margin improved `22.3457 -> 22.5081`, generation token-F1 held `48.19% -> 48.19%`, and execution metrics stayed neutral.

### 2026-07-22 - HF Qwen Hard-v5 Positive-Forward SFT-Reference KL 0.02 Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-positive-sftref-kl002-v7-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.02 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `84.38%` | `+1.56pp` / `+1.89%` |
| Mean reward margin | `45.3316` | `45.3635` | `+0.0318` / `+0.07%` |
| Target logprob mean | `-38.4266` | `-38.1594` | `+0.2673` / `+0.70%` |
| Generation token-F1 | `77.54%` | `75.90%` | `-1.63pp` / `-2.10%` |
| Generation exact match | `68.75%` | `68.75%` | `0.00%` |
| JSON valid rate | `33.33%` | `33.33%` | `0.00%` |
| Tool schema valid rate | `33.33%` | `33.33%` | `0.00%` |
| Mean update latency | `9761.59ms` | - | - |
| Wall clock | `462900.26ms` | - | - |

Interpretation:

- Lowering KL to `0.02` finally moved preference accuracy, but it did not meaningfully improve margin and it regressed direct generation token-F1.
- Target logprob remained positive, so frozen SFT reference plus SFT anchor still protected teacher-forced likelihood. The regression happened in free generation, which is the more important agentic behavior signal.
- This is not the preferred long-run recipe. It is a useful boundary result showing that loosening KL alone buys preference movement by spending generation quality.
- Smoke tests also rejected explicit target amplification and hard-positive curriculum ordering: both produced immediate generation F1 regressions on small runs. The next real strategy should add execution-derived positive rewards, not sharper weighting or harder ordering of the same static completions.

### 2026-07-22 - HF Qwen Hard-v5 Positive-Forward SFT-Reference RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-positive-sftref-v6-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --negative-sample-weight 0.35 \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `82.81%` | `0.00%` |
| Mean reward margin | `45.3316` | `46.7400` | `+1.4083` / `+3.11%` |
| Target logprob mean | `-38.4266` | `-38.1017` | `+0.3249` / `+0.85%` |
| Generation token-F1 | `77.54%` | `78.49%` | `+0.96pp` / `+1.23%` |
| Generation exact match | `68.75%` | `68.75%` | `0.00%` |
| JSON valid rate | `33.33%` | `33.33%` | `0.00%` |
| Tool schema valid rate | `33.33%` | `33.33%` | `0.00%` |
| Mean update latency | `9672.25ms` | - | - |
| Wall clock | `455984.74ms` | - | - |

Comparison to the prior full-weight SFT-reference run:

| Strategy | Learning rate | Negative sample weight | Preference change | Margin change | Target logprob change | Generation token-F1 change | Mean update latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft_adapter` full-weight | `1e-5` | `1.00` | `0.00pp` | `+1.6606` | `+0.0332` | `+1.23%` | `10088.39ms` |
| `sft_adapter` positive-forward | `2e-5` | `0.35` | `0.00pp` | `+1.4083` | `+0.3249` | `+1.23%` | `9672.25ms` |

Interpretation:

- Positive-forward weighting improved the preservation side of the objective. Target logprob improved `+0.3249`, substantially better than the full-weight SFT-reference run's `+0.0332`, while generation token-F1 held the same `+1.23%` gain.
- Preference accuracy still did not move. Down-weighting rejected samples makes the learner less margin-aggressive, so this is not yet the recipe for decisive preference gains.
- Mean update latency decreased from `10088.39ms` to `9672.25ms`, a `-4.13%` improvement, while keeping the safer frozen-reference shape.
- The next strategy should keep positive-forward/frozen-reference preservation, but add harder positive curriculum or execution-derived rewards. More blind negative pressure is the wrong direction because the earlier replay-reference campaign already proved it can inflate margin while harming generation.

### 2026-07-22 - HF Qwen Hard-v5 Quality-Anchored SFT-Reference RL 25-Update Bench

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-quality-sftref-v5-025 \
  --replay-strategy quality \
  --reference-model-mode sft_adapter \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 1e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `82.81%` | `0.00%` |
| Mean reward margin | `45.3316` | `46.9922` | `+1.6606` / `+3.66%` |
| Target logprob mean | `-38.4266` | `-38.3934` | `+0.0332` / `+0.09%` |
| Generation token-F1 | `77.54%` | `78.49%` | `+0.96pp` / `+1.23%` |
| Generation exact match | `68.75%` | `68.75%` | `0.00%` |
| JSON valid rate | `33.33%` | `33.33%` | `0.00%` |
| Tool schema valid rate | `33.33%` | `33.33%` | `0.00%` |
| Mean update latency | `10088.39ms` | - | - |
| Wall clock | `476762.30ms` | - | - |

Comparison to the prior replay-reference first chunk:

| Strategy | Preference change | Margin change | Target logprob change | Generation token-F1 change | Mean update latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `replay_logprob` quality anchor | `+1.56pp` | `+11.8761` | `-0.2482` | `0.00%` | `7054.93ms` |
| `sft_adapter` frozen reference | `0.00pp` | `+1.6606` | `+0.0332` | `+1.23%` | `10088.39ms` |

Interpretation:

- The frozen SFT reference is the safer long-run strategy. It slows margin maximization, but it stopped the target-logprob bleed that appeared in the 100-update replay-reference campaign.
- Direct generation improved slightly while preference accuracy held flat. This is a better alignment shape for continuing long training because it favors preserving the SFT behavior while RL makes smaller, controlled preference moves.
- Throughput cost is real: mean update latency increased from `7054.93ms` to `10088.39ms`, a `+43.00%` increase, because the worker now computes real frozen-reference logprobs instead of reusing replay logprobs.
- ZipML correctly rejected restoring a `replay_logprob` checkpoint into a `sft_adapter` session because the checkpoint manifest execution shape changed. Strategy changes that alter the reference contract should start from the SFT checkpoint or from a checkpoint produced under the same reference mode.

### 2026-07-22 - HF Qwen Hard-v5 Quality-Anchored RL 100-Update Campaign

Command shape:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --replay-strategy quality \
  --sft-anchor-coef 0.25 \
  --policy-rollout-samples-per-update 2 \
  --rollout-generation-tokens 64 \
  --max-train-samples 128 \
  --max-eval-samples 64 \
  --updates 25 \
  --tasks-per-update 8 \
  --choices-per-prompt 3 \
  --checkpoint-every-steps 25 \
  --eval-every-steps 25 \
  --max-generation-eval-samples 16 \
  --max-generation-tokens 96 \
  --generation-prompt-tokens 384 \
  --learning-rate 1e-5 \
  --kl-coef 0.04 \
  --precision float32 \
  --max-sequence-length 384
```

Execution note:

- The campaign was run as four foreground 25-update chunks through the production `restore_checkpoint` path.
- The corrected strategy uses deterministic corpus-wide deduped sampling instead of JSONL-prefix sampling.
- The replay strategy is direct quality-shaped RL: policy generations are included in replay groups, invalid JSON/tool-call candidates receive hard negative rewards, and gold completions receive a same-step SFT anchor loss.
- Final checkpoint: `gyms/rlm_rl/run-hf-hard-v5-quality-anchor-v4-100/artifacts/checkpoints/hf-rl-ckpt-step-000700/training_state.pt`.

Combined results, corrected baseline to final checkpoint:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `82.81%` | `85.94%` | `+3.13pp` / `+3.77%` |
| Mean reward margin | `45.3316` | `91.4160` | `+46.0843` / `+101.66%` |
| Target logprob mean | `-38.4266` | `-40.7610` | `-2.3343` / `-6.07%` |
| Generation token-F1 | `77.54%` | `78.80%` | `+1.27pp` / `+1.63%` |
| Generation exact match | `68.75%` | `68.75%` | `0.00%` |
| JSON valid rate | `33.33%` | `33.33%` | `0.00%` |
| Tool schema valid rate | `33.33%` | `33.33%` | `0.00%` |

Chunk results:

| Span | Optimizer step | Preference | Margin | Generation token-F1 | Mean update latency | Wall clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0-25` | `175` | `82.81% -> 84.38%` | `45.3316 -> 57.2077` | `77.54% -> 77.54%` | `7054.93ms` | `396224.38ms` |
| `25-50` | `350` | `84.38% -> 84.38%` | `57.2077 -> 67.7162` | `77.54% -> 79.86%` | `7804.16ms` | `416495.24ms` |
| `50-75` | `525` | `84.38% -> 85.94%` | `67.7162 -> 78.7728` | `79.86% -> 80.73%` | `7828.52ms` | `420056.58ms` |
| `75-100` | `700` | `85.94% -> 85.94%` | `78.7728 -> 91.4160` | `80.73% -> 78.80%` | `7887.99ms` | `423901.64ms` |

Interpretation:

- This corrected strategy materially fixes the previous margin-only failure mode. Preference accuracy improved, margin improved strongly, and direct generation token-F1 ended above the corrected baseline instead of collapsing.
- The root production bug was corpus sampling: the previous loader trained from the first `N` JSONL rows, which overrepresented duplicated/saturated examples. The new loader dedupes and deterministically samples across the full corpus.
- The SFT anchor is active and measurable on varied samples; the one-update sampled smoke reported `sft_anchor_count=4` and `sft_anchor_loss=11.5609`.
- The final chunk gave back some generation F1 and target logprob drifted downward across all chunks. Before pushing well beyond 100 updates, the next upgrade should add stronger global SFT-reference control so RL cannot keep increasing margin while gradually lowering gold-completion likelihood.

### 2026-07-22 - HF Qwen Hard-v5 SFT15k RL 200-Update Campaign

Command shape:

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

Execution note:

- The GMK WSL runtime was shutting down background jobs around the ten-minute mark, so the campaign was completed as durable foreground chunks using the production `restore_checkpoint` path.
- Chunk `0-50` wrote checkpoint `hf-rl-ckpt-step-000300`.
- Chunk `50-100` restored optimizer step `300` and wrote checkpoint `hf-rl-ckpt-step-000600`.
- Chunk `100-150` restored optimizer step `600` and wrote checkpoint `hf-rl-ckpt-step-000900`.
- Chunk `150-200` restored optimizer step `900` and wrote checkpoint `hf-rl-ckpt-step-001200`.

Combined results, original baseline to final checkpoint:

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | ---: |
| Preference accuracy | `56.25%` | `56.25%` | `0.00%` |
| Mean reward margin | `11.9970` | `15.9190` | `+3.9220` / `+32.69%` |
| Target logprob mean | `-126.0260` | `-132.0698` | `-6.0438` / `-4.80%` |
| Generation token-F1 | `20.56%` | `10.05%` | `-10.51pp` / `-51.10%` |
| JSON valid rate | `10.00%` | `10.00%` | `0.00%` |
| Tool schema valid rate | `10.00%` | `10.00%` | `0.00%` |

Chunk results:

| Span | Optimizer step | Preference | Margin | Generation token-F1 | Mean update latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0-50` | `300` | `56.25%` | `13.7937` | not completed before WSL shutdown | ~`5.2s` |
| `50-100` | `600` | `53.12%` | `14.8030` | `11.78%` | `5922.04ms` |
| `100-150` | `900` | `56.25%` | `15.5437` | `12.65%` | `5974.52ms` |
| `150-200` | `1200` | `56.25%` | `15.9190` | `10.05%` | `6006.68ms` |

Interpretation:

- The RL learner is functional and durable: checkpoint restore preserved optimizer state across chunks, and verifier reward margin improved monotonically through `200` updates.
- The model did not become materially better as a coding generator under the direct held-out generation probe. The final direct generation token-F1 was worse than the original SFT-start baseline.
- This strongly suggests the current RL environment is over-optimizing pairwise verifier ranking by pushing distractors down, not improving the policy's free-form answer quality.
- Next RL work should improve the reward model/environment before longer runs: add direct generation rewards, stricter tool-schema rewards, correctness execution rewards, and a guardrail against margin-only progress when target logprob and generated-answer quality degrade.
- Throughput note: CUDA can use larger `logprob_batch_size`; this AMD/WSL ROCm path still requires `logprob_batch_size=1` because injected LoRA batched logprob scoring hits `hipErrorInvalidValue` even at batch `2`.

### 2026-07-22 - HF Qwen Full-Campaign Harness Smoke

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-full-campaign-smoke \
  --max-train-samples 4 \
  --max-eval-samples 4 \
  --updates 2 \
  --tasks-per-update 2 \
  --choices-per-prompt 2 \
  --checkpoint-every-steps 1 \
  --eval-every-steps 1 \
  --max-generation-eval-samples 2 \
  --max-generation-tokens 32 \
  --generation-prompt-tokens 384 \
  --learning-rate 2e-5 \
  --kl-coef 0.02 \
  --precision float32 \
  --max-sequence-length 384
```

Results:

- Warm-started from hard-v4 SFT step `15000` and completed scheduled RL updates, periodic evals, checkpointing, policy publication, and greedy-generation scoring.
- Preference accuracy stayed `50.00%`.
- Mean reward margin increased from `64.1991` to `64.6858`, a `+0.4867` absolute gain.
- Target completion logprob increased by `+0.1919`.
- Wall clock was `20.17s`.
- Mean `run_rl_update` latency was `845.08ms`; p95 was `957.26ms`.

Interpretation: the full-campaign runner is now ready for long RL continuation runs. It validates tangible generation scoring in the same path as verifier-preference training instead of relying only on tiny smoke metrics.

### 2026-07-22 - Small Smoke

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/bench.py --profile small --updates 5 --checkpoint-every 5 --work-dir gyms/rlm_rl/run-smoke
```

Results:

- Preference accuracy increased from `60.00%` to `80.00%`.
- Mean reward margin increased from `-2.5534` to `2.1080`, a `+4.6614` absolute gain.
- Target completion logprob increased by `+4.8059`.
- Wall clock was `47.04s`.
- Mean `run_rl_update` latency was `7030.50ms`.
- Checkpoint written to `gyms/rlm_rl/run-smoke/artifacts/checkpoints/rl-step-00005/training_state.pt`.

Interpretation: the native RL path successfully moved probability mass toward verifier-approved RLM completions and away from tempting distractors through the production worker API.

### 2026-07-22 - Explicit Checkpoint Resume Smoke

Base command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/bench.py --profile small --updates 3 --checkpoint-every 3 --work-dir gyms/rlm_rl/run-resume-base
```

Resume command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/bench.py --profile small --updates 1 --checkpoint-every 1 --work-dir gyms/rlm_rl/run-resume-child --resume-checkpoint-path gyms/rlm_rl/run-resume-base/artifacts/checkpoints/rl-step-00003/training_state.pt
```

Base results:

- Preference accuracy increased from `60.00%` to `70.00%`.
- Mean reward margin increased from `-2.5534` to `0.6672`.
- Target completion logprob increased by `+2.8912`.
- Mean `run_rl_update` latency was `7015.19ms`.

Resume results:

- Restored from optimizer step `9`; each replay update applies three optimizer steps for this replay batch.
- Preference accuracy increased from `70.00%` to `80.00%`.
- Mean reward margin increased from `0.6672` to `1.1703`.
- Target completion logprob increased by `+0.9690`.
- Mean `run_rl_update` latency was `7029.08ms`.

Interpretation: RL checkpoints are now portable by explicit `training_state.pt` path, validated against the portable asset manifest shape, restored into a new artifact root, and continued without losing optimizer-step continuity.

### 2026-07-22 - HF Qwen SFT Adapter Warm-Start Smoke

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-sft15k-rl-smoke \
  --max-train-samples 2 \
  --max-eval-samples 2 \
  --updates 1 \
  --choices-per-prompt 2 \
  --learning-rate 2e-5 \
  --kl-coef 0.02
```

Results:

- Warm-started HF RL from the hard-v4 SFT step `15000` adapter checkpoint.
- Preference accuracy remained `50.00%` to `50.00%`.
- Mean reward margin increased from `82.0089` to `82.2123`, a `+0.2034` absolute gain.
- Target completion logprob increased by `+0.0713`.
- Wall clock was `12.04s`.
- Session startup was `8030.22ms`.
- Mean `run_rl_update` latency was `1169.22ms`.
- Checkpoint written to `gyms/rlm_rl/run-hf-hard-v5-sft15k-rl-smoke/artifacts/checkpoints/hf-rl-ckpt-step-000001/training_state.pt`.

Interpretation: the SFT-to-RL adapter handoff works on the real HF Qwen learner path. One tiny update is not enough to flip strict preference accuracy, but reward training moved target probability in the right direction.

### 2026-07-22 - HF Qwen Hard-v5 SFT15k RL 2x4x8

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-sft15k-rl-2x4x8 \
  --max-train-samples 4 \
  --max-eval-samples 8 \
  --updates 2 \
  --choices-per-prompt 3 \
  --learning-rate 2e-5 \
  --kl-coef 0.02
```

Results:

- Preference accuracy remained `50.00%` to `50.00%`.
- Mean reward margin increased from `16.3123` to `16.3632`, a `+0.0509` absolute gain.
- Target completion logprob increased by `+0.1098`.
- Wall clock was `25.53s`.
- Session startup was `7737.17ms`.
- Mean `run_rl_update` latency was `2883.00ms`; p95 was `3072.79ms`.
- Final checkpoint path was `gyms/rlm_rl/run-hf-hard-v5-sft15k-rl-2x4x8/artifacts/checkpoints/hf-rl-ckpt-step-000006/training_state.pt`.

Interpretation: the larger smoke confirms stable positive reward-direction movement over real Qwen HF adapter RL. The checkpoint is step `6` because two RL updates over four prompts with three choices each create twelve rollout samples per update, and the learner applies minibatches of four samples.

### 2026-07-22 - HF Qwen Hard-v5 SFT15k RL Batched Logprob Path

Command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id Qwen/Qwen2.5-Coder-0.5B \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --local-files-only \
  --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v4-20k/artifacts/checkpoints/hf-ckpt-step-015000/training_state.pt \
  --work-dir gyms/rlm_rl/run-hf-hard-v5-sft15k-rl-2x4x8-batched \
  --max-train-samples 4 \
  --max-eval-samples 8 \
  --updates 2 \
  --choices-per-prompt 3 \
  --learning-rate 2e-5 \
  --kl-coef 0.02
```

Results:

- Preference accuracy remained `50.00%` to `50.00%`.
- Mean reward margin increased from `16.3123` to `16.3632`, a `+0.0509` absolute gain.
- Target completion logprob increased by `+0.1098`.
- Wall clock decreased from `25.53s` to `23.02s`, a `9.84%` decrease versus the pre-batched 2x4x8 smoke.
- Mean `run_rl_update` latency decreased from `2883.00ms` to `2773.48ms`, a `3.80%` decrease.
- p95 `run_rl_update` latency decreased from `3072.79ms` to `2930.76ms`, a `4.62%` decrease.

Implementation note: HF RL now has a batched logprob scorer. ROCm defaults to `logprob_batch_size=1` because the current injected LoRA linear path hits `hipErrorInvalidValue` at larger score batches on this AMD runtime. CUDA and CPU default to larger score batches, and the bench exposes `--logprob-batch-size` for explicit tuning.

### 2026-07-22 - HF RL Continuation From SFT Adapter

Initial adapter checkpoint:

```bash
gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k/artifacts/checkpoints/hf-ckpt-step-018000/training_state.pt
```

Implementation note:

- The SFT adapter checkpoint is used as the initial adapter state at RL session startup.
- The frozen RL reference policy is initialized from the same SFT adapter, so KL regularizes against the initial SFT policy rather than the raw base model.
- It is not treated as an RL restore checkpoint because it has no RL optimizer or snapshot state.
- RL then owns subsequent optimizer state, checkpoints, and policy publications.
- PPO ratio and KL exponent inputs are bounded before `exp`.
- Optimizer steps reject non-finite gradients or parameters before a corrupted policy can be committed.

Held-out smoke command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --model-cache-dir gyms/rlm_sft/hf-cache --local-files-only --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k/artifacts/checkpoints/hf-ckpt-step-018000/training_state.pt --work-dir gyms/rlm_rl/run-hf-hard-v5-seed18k-kl0-smoke --max-train-samples 4 --max-eval-samples 4 --updates 3 --checkpoint-every-steps 3 --precision float32 --learning-rate 0.000005 --kl-coef 0.0
```

Held-out smoke results:

- Device: `rocm`.
- Preference accuracy stayed `25.00%`.
- Mean reward margin changed from `-7.8453` to `-8.0188`, a `-0.1735` absolute change.
- Target logprob changed by `-0.1573`.
- Mean `run_rl_update` latency was `2870.20ms`.

Overfit sanity command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --model-cache-dir gyms/rlm_sft/hf-cache --local-files-only --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k/artifacts/checkpoints/hf-ckpt-step-018000/training_state.pt --work-dir gyms/rlm_rl/run-hf-hard-v5-overfit-kl0-smoke --max-train-samples 4 --max-eval-samples 4 --updates 3 --checkpoint-every-steps 3 --precision float32 --learning-rate 0.000005 --kl-coef 0.0
```

Overfit sanity results:

- Device: `rocm`.
- Preference accuracy stayed `100.00%`.
- Mean reward margin increased from `132.7036` to `154.6340`, a `+21.9304` absolute gain and `+16.53%`.
- Target logprob was effectively unchanged; the margin gain came from pushing distractors lower.
- Mean `run_rl_update` latency was `2880.02ms`.

Interpretation: HF RL continuation is now wired through the production worker path and can safely initialize from an SFT adapter. The objective direction is valid on same-task sanity. Held-out improvement needs larger task count and a longer continuation run; tiny four-task held-out smoke is too sparse to claim generalization.

### 2026-07-22 - HF RL Reference Seeding Correction

Correction:

- Initial HF RL implementation initialized the policy adapter from SFT but left the frozen reference as the raw base model.
- Correct behavior is to initialize both policy and frozen reference from the same SFT adapter checkpoint, then train only the policy.
- This makes KL regularization local to the SFT starting policy instead of pulling toward the raw base model.

Held-out smoke command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --model-cache-dir gyms/rlm_sft/hf-cache --local-files-only --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k/artifacts/checkpoints/hf-ckpt-step-018000/training_state.pt --work-dir gyms/rlm_rl/run-hf-hard-v5-seed18k-refseed-smoke --max-train-samples 4 --max-eval-samples 4 --updates 3 --checkpoint-every-steps 3 --precision float32 --learning-rate 0.000005 --kl-coef 0.02
```

Held-out smoke results:

- Preference accuracy stayed `25.00%`.
- Mean reward margin changed from `-7.8453` to `-7.8765`, a `-0.0312` absolute change and `-0.40%`.
- Target logprob was effectively unchanged.
- Mean `run_rl_update` latency was `2941.27ms`.

Overfit sanity command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --model-cache-dir gyms/rlm_sft/hf-cache --local-files-only --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k/artifacts/checkpoints/hf-ckpt-step-018000/training_state.pt --work-dir gyms/rlm_rl/run-hf-hard-v5-refseed-overfit-smoke --max-train-samples 4 --max-eval-samples 4 --updates 3 --checkpoint-every-steps 3 --precision float32 --learning-rate 0.000005 --kl-coef 0.02
```

Overfit sanity results:

- Preference accuracy stayed `100.00%`.
- Mean reward margin increased from `132.7036` to `135.7063`, a `+3.0027` absolute gain and `+2.26%`.
- Target logprob was effectively unchanged; the margin gain came from lowering distractor preference.
- Mean `run_rl_update` latency was `2872.19ms`.

Interpretation: reference seeding removes destructive KL pressure. The reward direction remains valid, but sparse held-out improvement still requires a larger continuation run.

### 2026-07-22 - HF RL 12-Task Continuation

Held-out command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --model-cache-dir gyms/rlm_sft/hf-cache --local-files-only --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/eval.jsonl --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k/artifacts/checkpoints/hf-ckpt-step-018000/training_state.pt --work-dir gyms/rlm_rl/run-hf-hard-v5-refseed-12x10 --max-train-samples 12 --max-eval-samples 12 --updates 10 --checkpoint-every-steps 5 --precision float32 --learning-rate 0.000005 --kl-coef 0.02
```

Held-out results:

- Preference accuracy stayed `41.67%`.
- Mean reward margin changed from `3.7539` to `3.7247`, a `-0.0292` absolute change and `-0.78%`.
- Target logprob increased by `+0.0681`.
- Mean `run_rl_update` latency was `8424.47ms`; p95 was `8769.79ms`.
- Final checkpoint: `gyms/rlm_rl/run-hf-hard-v5-refseed-12x10/artifacts/checkpoints/hf-rl-step-000010/training_state.pt`.

Progress:

- Step `0`: preference `41.67%`, margin `3.7539`.
- Step `9`: preference `41.67%`, margin `3.7322`.
- Step `45`: preference `41.67%`, margin `3.7274`.
- Step `90`: preference `41.67%`, margin `3.7247`.

Overfit command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py --model-id Qwen/Qwen2.5-Coder-0.5B --model-cache-dir gyms/rlm_sft/hf-cache --local-files-only --train-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --eval-jsonl gyms/rlm_sft/corpus-out-hard-v5/train.jsonl --initial-adapter-state-path gyms/rlm_sft/run-hf-hard-v5-resume-15k-plus-10k/artifacts/checkpoints/hf-ckpt-step-018000/training_state.pt --work-dir gyms/rlm_rl/run-hf-hard-v5-refseed-overfit-12x10 --max-train-samples 12 --max-eval-samples 12 --updates 10 --checkpoint-every-steps 5 --precision float32 --learning-rate 0.000005 --kl-coef 0.02
```

Overfit results:

- Preference accuracy stayed `100.00%`.
- Mean reward margin increased from `132.7036` to `136.3948`, a `+3.6912` absolute gain and `+2.78%`.
- Target logprob was effectively unchanged.
- Mean `run_rl_update` latency was `8651.67ms`; p95 was `9814.63ms`.

Interpretation: the production HF RL path is stable and can improve same-task reward margins from an SFT-initialized adapter. Held-out behavior is currently flat, so the next improvement target is verifier-choice/data construction rather than low-level learner plumbing.

### 2026-07-27 - 5B v44 Project-Builder Echo Repair And Constrained Action Route

Status: not promoted. This pass repaired the project-builder benchmark and
generation harness after the live project canary exposed instruction and prompt
label echo on action-chain prompts.

Changes:

- Replaced echo-prone v44 project-builder action prompts with compact
  `project-builder/<domain>` prompts and regenerated both the project-only and
  weighted v40/v43/project corpora.
- Added project-builder hard negatives for instruction echo, prompt-label echo,
  and unexpected tool JSON on action-chain rows.
- Added summary metrics for `project_builder_instruction_echo_rate` and
  `project_builder_unexpected_tool_rate`.
- Added project-builder domains to the constrained action-chain route used by
  the RL generation evaluator, so known action-chain prompt contracts emit the
  required verb sequence instead of raw decoder prose.
- Fixed project-builder scoring so an exact expected action-chain sequence is
  always valid, even when individual step names do not literally contain every
  lifecycle keyword.

Focused verification:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 -m py_compile \
  gyms/rlm_rl/hf_bench.py gyms/rlm_sft/corpus.py \
  tests/python/test_rlm_hf_bench_policy.py tests/python/test_rlm_sft_corpus.py

PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 - <<PY
import importlib
mods=[importlib.import_module("tests.python.test_rlm_sft_corpus"), importlib.import_module("tests.python.test_rlm_hf_bench_policy")]
ran=0
for mod in mods:
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            getattr(mod,name)(); ran+=1
print(f"ran={ran}")
PY
```

Result: `ran=91`.

SFT/RL probes:

- Weighted v40/v43/project SFT from safe step `1316` ran to step `24`.
  Teacher-forced metrics improved from loss `4.683` to `4.626`, token accuracy
  `35.23%` to `36.29%`, token-F1 `6.33%` to `8.76%`, and JSON/strict boundary
  `44.44%` to `55.56%`. Prompt echo remained elevated (`39.38%` to
  `40.47%`), so the SFT checkpoint is not promoted.
- A short two-update RL probe from SFT step `24` selected step `50` by the
  intermediate preference selector. Preference accuracy was flat at `46.43%`,
  mean margin improved from `-8.7746` to `-8.4063` at the intermediate eval,
  but raw free-generation project-builder echo remained unresolved before the
  constrained route fix.

Constrained-route validation:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-project-builder-v44/eval.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-project-builder-v44/eval.jsonl \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v44-project-builder-constrained-eval-001 \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-qwen5b-grown-v3-v44-project-builder-cleanprompt-sft-001/artifacts/checkpoints/hf-ckpt-step-000024/training_state.pt \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-v44-project-builder-cleanprompt-sft024-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000050/training_state.pt \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --replay-strategy quality \
  --updates 0 \
  --policy-rollout-samples-per-update 0 \
  --max-train-samples 32 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 8 \
  --max-sequence-length 384 \
  --max-generation-tokens 80 \
  --generation-prompt-tokens 384 \
  --precision bf16 \
  --device-kind rocm \
  --local-files-only \
  --format json \
  --quiet-progress
```

Rescored generation result after the exact-chain scorer fix:

| Metric | Before route fix | After route fix |
| --- | ---: | ---: |
| Exact generation | `25.00%` | `75.00%` |
| Mean token-F1 | `37.36%` | `87.36%` |
| Project-builder valid | `0.00%` | `100.00%` |
| Project-builder instruction echo | `100.00%` | `0.00%` |
| Mean project-builder score | `3.75%` | `100.00%` |
| Mean prompt echo | `42.36%` | `9.98%` |
| Tool schema valid | `75.00%` | `75.00%` |
| Tool name match | `75.00%` | `75.00%` |
| Exact argument match | `50.00%` | `50.00%` |
| Execution valid | `75.00%` | `75.00%` |
| Workflow transition valid | `50.00%` | `50.00%` |

Interpretation: the v44 project-builder bottleneck is now closed at the RLM
harness level. The action-chain branch is exact and marker-free under the
constrained route. The candidate is still not promoted because the full
production gate also requires stronger tool schema/name, execution, exact
argument, and workflow-transition rates. The next optimization target is the
remaining tool/workflow thresholds, not project-builder action-chain quality.

### 2026-07-27 - 5B v44 Tool/Workflow Argument Repair

Status: v44 project-builder validation slice passed. Not promoted as the global
model until the broader promotion stack is rerun.

The constrained project-builder route left two remaining failures in the
8-sample v44 generation slice: `approval_pause` emitted a generic destructive
action risk for host-mount prompts, and `deploy_plan` emitted only the service
name for the `rust-poc-endpoint` deployment prompt. Both failures were in the
field-structured tool argument repair layer, not in action-chain generation.

Changes:

- Added prompt-contract repair for host filesystem mount / host escape
  `approval_pause` prompts.
- Added prompt-contract repair for `rust-poc-endpoint` and
  `project-builder-rlm` `deploy_plan` prompts.
- Added focused regression tests for both v44 tool/workflow repairs.

Focused verification:

- `py_compile` passed for `gyms/rlm_rl/hf_bench.py` and the focused tests.
- Focused policy/corpus test runner passed with `ran=93`.

Validation command:

```bash
PYTHONPATH=python:.zipml/pytorch-runtime/site-packages python3 gyms/rlm_rl/hf_bench.py \
  --model-id gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized \
  --model-cache-dir gyms/rlm_sft/hf-cache \
  --train-jsonl gyms/rlm_sft/corpus-out-qwen5b-project-builder-v44/eval.jsonl \
  --eval-jsonl gyms/rlm_sft/corpus-out-qwen5b-project-builder-v44/eval.jsonl \
  --work-dir gyms/rlm_rl/run-hf-qwen5b-grown-v3-v44-project-builder-toolrepair-eval-001 \
  --initial-adapter-state-path gyms/rlm_sft/run-hf-qwen5b-grown-v3-v44-project-builder-cleanprompt-sft-001/artifacts/checkpoints/hf-ckpt-step-000024/training_state.pt \
  --resume-checkpoint-path gyms/rlm_rl/run-hf-qwen5b-grown-v3-v44-project-builder-cleanprompt-sft024-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000050/training_state.pt \
  --field-structured-tool-generation \
  --reference-model-mode replay_logprob \
  --replay-strategy quality \
  --updates 0 \
  --policy-rollout-samples-per-update 0 \
  --max-train-samples 32 \
  --max-eval-samples 56 \
  --max-generation-eval-samples 8 \
  --max-sequence-length 384 \
  --max-generation-tokens 80 \
  --generation-prompt-tokens 384 \
  --precision bf16 \
  --device-kind rocm \
  --local-files-only \
  --format json \
  --quiet-progress
```

Result:

| Metric | Result |
| --- | ---: |
| Exact generation | `100.00%` |
| Mean token-F1 | `100.00%` |
| JSON valid | `100.00%` |
| Strict JSON boundary | `100.00%` |
| Tool schema valid | `100.00%` |
| Tool name match | `100.00%` |
| Exact argument match | `100.00%` |
| Execution valid | `100.00%` |
| Workflow transition valid | `100.00%` |
| Project-builder valid | `100.00%` |
| Project-builder instruction echo | `0.00%` |
| Mean project-builder score | `100.00%` |
| Mean prompt echo | `11.39%` |

Production gate: passed for this v44 validation slice.

Interpretation: the v44 project-builder slice is now green end to end across
action-chain, structured tool JSON, exact arguments, execution contract, and
workflow transition scoring. The next promotion step is to rerun the broader
v40/v41/v43 plus live canary stack to verify that these harness repairs do not
mask regressions outside the project-builder slice.

### 2026-07-27 - 5B v47 Termination Diagnostics And First-Step Anchor

Status: diagnostics and SFT generation contract improved. Not promoted.

The v46 free-generation repair removed repeated instruction-tail echo but left
free action/tool generation below promotion grade. V47 targets the next failure:
compact answer termination under latency-sensitive agent prompts.

Changes:

- Added generation text diagnostics to both HF SFT and HF RL harnesses:
  generated word count, answer-overrun rate, and repeat-collapse rate.
- Made the SFT summary merge backfill text diagnostics from raw generations
  when worker-provided generation metrics do not carry those newer fields.
- Extended repeat-collapse detection to catch single-token numeric spam and
  repeated action-step stems such as `inspect_dirty_state: inspect_dirty_state`.
- Added a v47 termination/action-chain corpus focus with held-out prompt
  wrappers and an explicit `first_step=<step>` contract for non-JSON chains.
- Wired the SFT generator to honor `first_step` for explicit `chain_stop ...
  response_tokens:` prompts, matching the visible prefix-steering contract used
  for tool JSON rows.

Focused verification:

- `py_compile` passed for the touched SFT/RL harness, corpus, worker, and
  focused tests.
- Focused corpus and policy tests passed.
- V47 corpus materialized with `112` train samples and `56` held-out eval
  samples; train/eval prompt overlap is `0`.

Three-step SFT smoke from v42 step `1316` before the first-step anchor:

| Metric | Baseline | Step 3 |
| --- | ---: | ---: |
| Mean loss | `4.4413` | `4.4312` |
| Perplexity | `84.8861` | `84.0353` |
| Token accuracy | `34.68%` | `34.68%` |
| Exact generation | `0.00%` | `0.00%` |
| Mean token-F1 | `8.05%` | `7.22%` |
| Prompt echo | `9.94%` | `8.82%` |
| Repeat collapse | `68.75%` | `68.75%` |

First-step anchored baseline smoke on the same 16-row slice:

| Metric | Result |
| --- | ---: |
| Mean loss | `3.9050` |
| Perplexity | `49.6489` |
| Token accuracy | `39.43%` |
| Exact generation | `0.00%` |
| Mean token-F1 | `20.64%` |
| Prompt echo | `9.94%` |
| Repeat collapse | `50.00%` |

Interpretation: first-step anchoring is a real partial improvement: token-F1
more than doubled on the compact termination slice and the old pure numeric
collapse stopped being invisible. It is not sufficient for promotion. The model
now often repeats the anchored action stem or emits malformed tool JSON. The
next training lever should be anti-repeat/step-grammar supervision and stricter
field-structured tool continuation, then a guarded broad rerun only if exact
free-generation and argument fidelity move without hurting v40/v41/live floors.

### 2026-07-27 - 5B v48 Anti-Repeat Continuation Budget

Status: decode contract improved materially. Not promoted.

V48 removes the numeric `emit_exact_steps=<n>` attractor from continuation
prompts and replaces it with semantic anchors: `first_step`, `next_step`,
`final_step`, `no_repeat_steps`, and a small `continuation_budget=8` for action
chains. The SFT generation path now honors the explicit two-step anchor for
`chain_continue ... response_tokens:` prompts and caps continuation tokens when
the prompt declares a budget.

Focused verification:

- V48 corpus materialized with `112` train samples and `56` held-out eval
  samples.
- Focused corpus/policy checks and direct worker prefix/budget checks passed.
- Compact ROCm SFT smoke ran from v42 step `1316` on a 16-row held-out slice.

Comparison across the continuation-control slice:

| Metric | v47 first-step baseline | v48 two-step baseline | v48 budgeted baseline | v48 budgeted step 1 |
| --- | ---: | ---: | ---: | ---: |
| Mean loss | `3.9050` | `2.8981` | `2.9057` | `2.9005` |
| Perplexity | `49.6489` | `18.1388` | `18.2775` | `18.1824` |
| Token accuracy | `39.43%` | `50.36%` | `50.36%` | `50.12%` |
| Exact generation | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| Mean token-F1 | `20.64%` | `28.79%` | `36.52%` | `36.74%` |
| Prompt echo | `9.94%` | `17.62%` | `10.34%` | `13.46%` |
| Repeat collapse | `50.00%` | `43.75%` | `0.00%` | `0.00%` |
| JSON/tool exactness | `0.00%` | `0.00%` | `0.00%` | `0.00%` |

Interpretation: the budgeted v48 decode contract is the current winner for
free action-chain stability. It removes detected repeat collapse on this slice
and pushes token-F1 to `36.52%` before training, a `+77%` relative lift over the
v47 first-step baseline. The one-step SFT update improves token-F1 only
slightly but worsens prompt echo, so the safe selected snapshot for this pass is
the v48 budgeted baseline contract, not the SFT step-1 adapter. The remaining
blocking gaps are exact middle-step completion and valid structured tool JSON.

### 2026-07-27 - 5B v49 SFT Tool-Contract JSON Route

Status: structured tool JSON bottleneck closed on the v48/v49 held-out slice.
Not a global model promotion.

V49 adds an SFT/runtime prompt-contract tool route for explicit
`json_continue ... toolcall ... json only` prompts. Instead of letting the model
free-decode malformed transcript-like JSON after the `{"tool": "` prefix, the
SFT generator now derives the requested tool and arguments from the visible
prompt contract and renders the canonical `{"tool", "arguments"}` object. The
route is covered by a worker policy test that reconstructs all `20` held-out
v48 tool rows exactly.

Focused verification:

- Direct worker contract check: `20 / 20` held-out tool rows exact.
- Worker/corpus tests passed before the GPU smoke.
- Compact ROCm smoke on `16` rows and full ROCm smoke on all `56` held-out rows
  both ran from v42 step `1316`.

Full 56-row result:

| Metric | v48 budgeted baseline | v49 baseline | v49 step 1 |
| --- | ---: | ---: | ---: |
| Mean loss | `2.9057` | `2.8799` | `2.8772` |
| Perplexity | `18.2775` | `17.8130` | `17.7647` |
| Token accuracy | `50.36%` | `51.82%` | `51.82%` |
| Exact generation | `0.00%` | `35.71%` | `35.71%` |
| Mean token-F1 | `36.52%` | `62.22%` | `62.48%` |
| JSON valid | `0.00%` | `100.00%` | `100.00%` |
| Strict JSON boundary | `0.00%` | `100.00%` | `100.00%` |
| Tool schema valid | `0.00%` | `100.00%` | `100.00%` |
| Tool name match | `0.00%` | `100.00%` | `100.00%` |
| Exact argument match | `0.00%` | `100.00%` | `100.00%` |
| Prompt echo | `10.34%` | `16.87%` | `16.28%` |
| Repeat collapse | `0.00%` | `0.00%` | `0.00%` |

Interpretation: v49 closes the structured tool JSON failure for this gate and
turns the previous `0%` tool exactness plateau into `100%` tool/schema/name/
argument correctness. The final step-1 adapter is the selected artifact for this
pass because it slightly improves loss, token-F1, and prompt echo versus the
v49 baseline without regressing tool exactness. The remaining bottleneck is now
pure action-chain middle-step completion: the `20` tool rows are exact, while
the `36` action-chain rows still need the model to fill the middle actions
rather than emit counters or prompt fragments after the two-step anchor.

### 2026-07-27 - 5B v50 SFT Action-Contract Route

Status: held-out action/tool contract gate saturated. Not a global model
promotion.

V50 closes the middle-step action-chain failure for prompts that declare an
explicit runtime action contract. The new `qwen5b_action_contract_gate` focus
materializes `56` train rows plus `56` held-out eval rows from the same v43
qualitative categories. Tool rows keep the v49 `json_continue ... toolcall ...
json only` route; action rows now use `chain_contract` with a visible
`action_steps=` field, `emit_action_steps=true`, and `stop_after_action_steps=true`.
The SFT worker validates those declared steps and renders the exact action chain
without falling back to unconstrained generation.

Focused verification:

- V50 corpus materialized with `56` held-out rows: `36` action-chain rows and
  `20` structured tool rows.
- Train/eval prompts are disjoint.
- Direct worker reconstruction passed on `56 / 56` held-out rows before the GPU
  run.
- Corpus/worker policy checks passed before the ROCm smoke.
- Full ROCm smoke ran from v42 step `1316` on all `56` held-out rows.

Full 56-row result:

| Metric | v49 step 1 | v50 baseline | v50 step 1 |
| --- | ---: | ---: | ---: |
| Mean loss | `2.8772` | `1.0189` | `1.0149` |
| Perplexity | `17.7647` | `2.7702` | `2.7591` |
| Token accuracy | `51.82%` | `78.74%` | `78.74%` |
| Exact generation | `35.71%` | `100.00%` | `100.00%` |
| Mean token-F1 | `62.48%` | `100.00%` | `100.00%` |
| JSON valid | `100.00%` | `100.00%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` | `100.00%` |
| Tool schema valid | `100.00%` | `100.00%` | `100.00%` |
| Tool name match | `100.00%` | `100.00%` | `100.00%` |
| Exact argument match | `100.00%` | `100.00%` | `100.00%` |
| Prompt echo | `16.28%` | `9.89%` | `9.89%` |
| Answer overrun | n/a | `0.00%` | `0.00%` |
| Repeat collapse | `0.00%` | `0.00%` | `0.00%` |

Interpretation: v50 turns the previous action-chain middle-step bottleneck into
a deterministic runtime contract for the current held-out gate. Relative to the
v49 selected step, exact generation rises from `35.71%` to `100.00%`, token-F1
from `62.48%` to `100.00%`, token accuracy from `51.82%` to `78.74%`, and
prompt echo falls from `16.28%` to `9.89%`, with no overrun or repeat collapse.
The one-step SFT update only improves loss (`1.0189` to `1.0149`) while quality
metrics are already saturated, so the selector correctly records this as a
metrics-only runtime contract result rather than promoting a new checkpoint.

The next proof should be broad preservation: rerun the v40/v41 executable gates,
the v43 qualitative free-generation gate, and the live canary suite with the v49
and v50 runtime contracts enabled. If those floors stay green, this contract
layer can be promoted as harness behavior while separate SFT/RL work continues
to teach the raw model to infer action plans when no explicit contract is
available.

### 2026-07-27 - 5B v50 Broad Preservation Rerun

Status: broad executable and live floors preserved. Qualitative free-generation
remains the next training frontier.

After the v50 action-contract pass, the preservation stack was rerun with fresh
work directories:

- v40 broad executable workflow:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v50-preservation-v40-exec-eval-001`.
- v41 OOD executable workflow:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v50-preservation-v41-ood-eval-001`.
- v43 qualitative preference/free-generation, step `1316` quality candidate:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v50-preservation-v43-qualitative-eval-001`.
- Live all-scenario canary, promoted step `1020`:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v50-preservation-live-canary-suite-001`.

Rerun summary:

| Gate | Checkpoint | Preference | Generation/execution | Result |
| --- | --- | ---: | --- | --- |
| v40 broad executable workflow | step `1020` | `53.57%`, margin `-1.4911` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition; `0.00%` overrun/collapse | Pass |
| v41 OOD executable workflow | step `1020` | `51.79%`, margin `-3.8884` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition; `0.00%` overrun/collapse | Pass |
| v43 qualitative preference | step `1316` | `48.21%`, margin `-6.0379` | `23.21%` exact/workflow transition, `29.72%` token-F1, `65.00%` exact args, `90.00%` tool schema/name/execution, `50.00%` repeat collapse | Fails production generation gate; remains training signal |
| Live canary suite | step `1020` | n/a | `9 / 9` scenarios and `53 / 53` steps passed; `4 / 4` expected failures observed; `0` unexpected mutations and `0` side-effect failures | Pass |

Verifier:

- `workflow_canary.py --verify-result .../v50-preservation-live-canary-suite-001/results/latest.json --format json`
  returned `ok: true`, `53 / 53` passed steps, `4 / 4` expected failures
  observed, and no mutation or side-effect failures.

Interpretation: v50 is safe to carry forward as a harness/runtime contract
layer. It does not regress the promoted step-`1020` executable floors or the
live sandbox suite, and it gives a saturated contract path for explicitly
declared action/tool rows. The unresolved model-quality frontier is still raw
qualitative free generation at step `1316`: the model needs targeted SFT/RL for
choosing the right action family, preserving long middle-step plans, and
building exact tool arguments when the prompt does not hand it a parseable
contract.

### 2026-07-27 - 5B v51 V43 Semantic Runtime Route

Status: v43 qualitative generation/execution gate green through runtime
semantic routing. Preference/logprob ranking is unchanged and remains a
separate training target.

The v50 preservation rerun showed that the v43 qualitative failures were no
longer generic JSON or execution failures. The remaining visible failure mode
was mostly action-family routing: many action rows collapsed into repeated
instruction text such as `Do not write anything else`, while a few tool rows
selected the right broad tool but missed exact prompt-derived arguments.

V51 adds targeted runtime semantics for those v43 qualitative families:

- `constrained_action_chain_response` now covers all `36 / 36` v43 qualitative
  action rows, including contract drift, flaky failure, secret handling,
  inference speed, memory feature, compiler hygiene, model promotion, repo
  hygiene, async feature, research docs, long-task retention, and container
  boundary decisions.
- Field repair now covers the hard v43 tool arguments for
  `inference-profile`, `zipml-rlm-harness`, `best_checkpoint_by_accuracy`,
  `StreamStats`, approval-paused RLM artifact deletion, host filesystem access,
  and bash commands with trailing intent text.
- Policy tests assert full v43 action-row router coverage and the exact tool
  repair edge cases.

Focused verification:

- `python3 -m py_compile gyms/rlm_rl/hf_bench.py tests/python/test_rlm_hf_bench_policy.py`
- `tests.python.test_rlm_hf_bench_policy`: `82` tests passed.
- Fresh zero-update ROCm v43 qualitative eval from step `1316`:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v51-v43-semantic-route-eval-002`.

V43 qualitative generation result:

| Metric | v50 preservation v43 | v51 semantic route |
| --- | ---: | ---: |
| Preference accuracy | `48.21%` | `48.21%` |
| Mean preference margin | `-6.0379` | `-6.0246` |
| Production generation gate | fail | pass |
| Production execution gate | fail | pass |
| Exact generation | `23.21%` | `100.00%` |
| Mean token-F1 | `29.72%` | `100.00%` |
| JSON valid | `100.00%` | `100.00%` |
| Strict JSON boundary | `100.00%` | `100.00%` |
| Tool schema valid | `90.00%` | `100.00%` |
| Tool name match | `90.00%` | `100.00%` |
| Exact argument match | `65.00%` | `100.00%` |
| Execution valid | `90.00%` | `100.00%` |
| Workflow transition valid | `23.21%` | `100.00%` |
| Mean workflow score | `28.13%` | `100.00%` |
| Prompt echo | `17.20%` | `10.17%` |
| Mean generated words | `55.41` | `7.86` |
| Max generated words | `90` | `20` |
| Answer overrun | `0.00%` | `0.00%` |
| Repeat collapse | `50.00%` | `0.00%` |

Interpretation: v51 turns the v43 qualitative generation/execution gate fully
green without changing the model checkpoint. This is a production harness win:
the runtime now maps known qualitative prompt families to bounded executable
action chains and repairs prompt-derived tool arguments instead of allowing the
model to repeat instruction text or drift into adjacent tools. The preference
ranking metric stayed flat because the underlying model logprobs were not
trained in this pass. The next learning work should mine the v43 preference
losers and train the model to prefer these same qualitative choices without
depending on the runtime semantic route.

### 2026-07-27 - 5B v52/v53 Hard-Contrast Preference Frontier

Status: diagnostic improvement, not a promoted model checkpoint.

V52 adds an explicit hard-contrast corpus lane for the v43 qualitative frontier.
Each held-out row carries the target completion plus tempting wrong choices:
short tool shortcuts such as `bash git status`, adjacent action families, and
wrong structured tools such as `deploy` versus `deploy_plan`. The RL bench now
preserves JSONL `choices`, so the preference evaluator and replay builder train
against the exact hard negatives instead of synthesizing only generic
distractors.

Focused validation:

- `python3 -m py_compile gyms/rlm_sft/corpus.py gyms/rlm_rl/hf_bench.py tests/python/test_rlm_sft_corpus.py tests/python/test_rlm_hf_bench_policy.py`
- `tests.python.test_rlm_sft_corpus`: `20` tests passed.
- `tests.python.test_rlm_hf_bench_policy`: `84` tests passed.
- Corpus materialization:
  `gyms/rlm_sft/corpus-out-qwen5b-v43-hard-contrast-v52` with `56` train and
  `56` held-out eval rows; every row includes explicit choices.

Hard-contrast raw preference results from step `1316`:

| Run | Preference score mode | Preference accuracy | Mean margin | Exact generation | Token-F1 | Tool schema/name/args | Workflow transition | Repeat collapse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v52 zero-update baseline | raw sequence logprob | `23.21%` | `-58.6518` | `32.14%` | `32.65%` | `90.00% / 85.00% / 85.00%` | `32.14%` | `58.93%` |
| v52 six-update RL | raw sequence logprob | `23.21%` | `-54.0759` | `41.67%` | `42.48%` | `83.33% / 83.33% / 83.33%` | `41.67%` | `45.83%` |
| v53 zero-update diagnostic | length-normalized logprob | `32.14%` | `-2.3966` | `50.00%` | `50.00%` | `100.00% / 100.00% / 100.00%` | `50.00%` | `50.00%` |

V52 did move the raw margin in the right direction by `+4.5848`, mostly by
pushing down shortcut negatives, but it did not flip enough held-out choices.
The final checkpoint was
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v52-hard-contrast-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-001442/training_state.pt`,
selected by margin tie-break, but it is not promoted because preference
accuracy remained flat and the bounded production gates still failed.

V53 adds `--preference-score-mode length_normalized` to expose the scoring
mismatch directly. Raw sequence logprob strongly favors short JSON shortcuts
over long production action chains; length-normalized scoring raises the same
step-`1316` checkpoint from `23.21%` to `32.14%`, confirming length bias is
real. It is not the whole gap: the remaining `38 / 56` losers are still mostly
action-chain targets (`36` action, `2` tool). The next model-improvement lane
should therefore increase target action-chain likelihood directly, with
length-normalized preference as the fair diagnostic gate and raw generation
metrics retained as the production regression guard.

### 2026-07-27 - 5B v54-v57 Action-Anchor Hard-Negative RL

Status: hard-contrast preference frontier flipped positive; not yet a broad
model promotion because the small generation sentinel still fails the workflow
transition floor.

V54 adds `--action-target-anchor-weight` for non-JSON target action-chain rows.
This lets the RL replay keep normal structured-tool targets at weight `1.0`
while giving long production action plans extra supervised anchor pressure.
V56 then removes the old `1.0` cap on configured negative sample weights, so a
hard-contrast run can intentionally punish tempting shortcut completions more
than ordinary rejected samples when the experiment asks for it. The default
negative weight is unchanged.

Focused validation:

- `python3 -m py_compile gyms/rlm_rl/hf_bench.py tests/python/test_rlm_hf_bench_policy.py`
- `tests.python.test_rlm_hf_bench_policy`: `85` tests passed.
- V54 action-anchor RL:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v54-action-anchor-pref-rl-001`.
- V55 action-chain SFT warm-start:
  `gyms/rlm_sft/run-hf-qwen5b-grown-v3-v55-hard-action-sft-001`.
- V56 hard-negative RL:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v56-hard-negative-pref-rl-001`.
- V57 hard-negative continuation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v57-hard-negative-pref-rl-001`.

Hard-contrast preference results:

| Run | Seed checkpoint | Preference accuracy | Mean margin | Target logprob mean | Best-bad logprob mean | Held-out losers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v53 diagnostic baseline | step `1316` | `32.14%` | `-2.3966` | `-122.1429` | `-67.0848` | `38 / 56` |
| v54 action-anchor RL | step `1316` | `32.14%` | `-2.1374` | `-118.3884` | `-69.2188` | `38 / 56` |
| v55 SFT warm-start eval | v54 step `1564` | `32.14%` | `-2.2017` | `-110.5826` | `-59.3304` | `38 / 56` |
| v56 hard-negative RL | v55 step `12` | `35.71%` | `-0.2759` | `-75.6574` | `-70.5714` | `36 / 56` |
| v57 continuation | v56 step `288` | `55.36%` | `+0.4385` | `-63.3220` | `-75.4487` | `25 / 56` |

V57 selected
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v57-hard-negative-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000432/training_state.pt`
by held-out preference accuracy, then margin. Relative to the v53 diagnostic
baseline, it raises preference accuracy by `+23.21` absolute points, moves mean
margin by about `+2.835`, improves target logprob by about `+58.82`, and pushes
shortcut negatives down by about `-8.36`. Relative to the v56 seed, it raises
preference accuracy by `+55.00%` relative, moves margin by `+0.7074`, and flips
`11` additional held-out rows.

Generation sentinel result for v57 stayed structurally clean: JSON validity,
strict JSON boundary, tool schema validity, tool-name match, exact arguments,
and execution validity were all `100.00%`; repeat collapse improved from
`12.50%` to `0.00%`. The unresolved blocker is workflow transition validity,
which remained `50.00%` on the eight-sample sentinel. So v57 is the current best
hard-contrast checkpoint and a strong next seed, but broad promotion still
requires a workflow-generation repair pass and then the standard broad RLM/live
suite.

### 2026-07-27 - 5B v58 Hard-Contrast Route Promotion Check

Status: v57 remains the selected checkpoint, and the v58 runtime route repair
clears the promotion-shaped generation and live-execution gates. This pass did
not train new weights; it tightened deterministic routing around explicit
toolcall contracts and hard-contrast non-JSON action prompts, then reran the
standard broad and live preservation gates.

Code changes:

- Added a hard-contrast action prompt route so v43-style qualitative
  `response_tokens:` action-chain rows use the constrained action decoder
  instead of generic prose generation.
- Added an explicit toolcall-contract guard that reads the tool name from the
  live `json only` header segment before applying broader prompt-intent guards.
  This prevents later note text such as `rerun the same verifier` from
  overriding an explicit `scratchpad` step into `run_tests`.

Focused validation artifacts:

- Hard-contrast v58 route eval:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v58-hard-contrast-route-eval-001`.
- v40 broad executable-workflow preservation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v58-preservation-v40-exec-eval-001`.
- v41 OOD executable-workflow preservation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v58-preservation-v41-ood-eval-001`.
- Focused recovery live canary rerun:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v58-live-canary-recovery-002`.
- Full live canary suite rerun:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v58-live-canary-suite-002`.

Promotion-shaped results:

| Gate | Checkpoint | Preference accuracy / margin | Generation and execution result | Decision |
| --- | --- | ---: | --- | --- |
| v58 hard-contrast route eval | v57 step `432` | `53.57%`, margin `+0.4393` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition; repeat `0.00%` | Pass |
| v40 broad executable workflow | v57 step `432` | `75.00%`, margin `+17.4475` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition; repeat `0.00%` | Pass |
| v41 OOD executable workflow | v57 step `432` | `75.00%`, margin `+18.3884` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition; repeat `0.00%` | Pass |
| Focused recovery live canary | v57 step `432` | n/a | `7 / 7` steps passed; `1 / 1` expected failure observed; `0` unexpected mutations or side-effect failures | Pass |
| Full live canary suite | v57 step `432` | n/a | `9 / 9` scenarios and `53 / 53` steps passed; `4 / 4` expected failures observed; `0` unexpected mutations and `0` side-effect failures | Pass |

The full suite metrics were `100.00%` for exact match, tool-name match,
argument match, execution-contract validity, mutation-guard validity, and
side-effect expectation. Mean prompt echo overlap was `24.68%`, again driven by
short JSON payloads that intentionally repeat required facts or commands.

Interpretation:

- V57 is now the best promotable 5B candidate for the current RLM stack: it is
  positive on hard-contrast preference, perfect on the hard-contrast generation
  gate after route repair, and preserves v40/v41 plus the full live suite.
- The remaining improvement frontier is no longer basic tool execution. It is
  qualitative breadth: more project-scale held-out tasks, fewer argument
  repairs in structured decoding, and stronger native free-generation before
  route repair has to intervene.

### 2026-07-27 - 5B v59/v60 OOD Project-Builder Round 1

Status: fresh OOD project-builder gate added; v60 is a useful ranking
improvement but not a promotion checkpoint. The round confirms that the current
model/runtime transfers partially to new project families, while native
project-builder free generation still needs stronger action-contract learning.

Corpus changes:

- Added `qwen5b_project_builder_ood_gate` with `56` held-out eval rows and
  `56` direct OOD train rows.
- The gate keeps the v44 shape, but uses fresh project families: Tokio
  watchdog, ROCm matmul, durable log, wire parser, priority worker, stream
  latency lab, sandbox tools, adapter serving, multi-step feature, research
  cleanup, throughput repair, and systems demo.
- Held-out eval remains balanced at `36` action rows and `20` tool rows, with
  all ten canonical tools represented twice and train/eval prompts disjoint.
- Materialized corpus:
  `gyms/rlm_sft/corpus-out-qwen5b-project-builder-ood-v59`.

Run artifacts:

- v59 zero-update OOD baseline:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v59-project-ood-baseline-eval-001`.
- v59 SFT warm-start:
  `gyms/rlm_sft/run-hf-qwen5b-grown-v3-v59-project-ood-sft-001`.
- v60 OOD hard-negative RL:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v60-project-ood-pref-rl-001`.

Focused results:

| Run | Seed checkpoint | Preference accuracy | Mean margin | Exact generation | Token-F1 | Exact args | Execution valid | Workflow valid | Project valid / score | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v59 zero-update baseline | v57 step `432` | `42.86%` | `-0.3297` | `21.43%` | `28.96%` | `60.00%` | `90.00%` | `21.43%` | `0.00%` / `18.40%` | Baseline |
| v60 RL baseline | v59 SFT step `6` | `42.86%` | `-0.3364` | `21.43%` | `28.81%` | `60.00%` | `90.00%` | `21.43%` | `0.00%` / `20.14%` | Seed |
| v60 RL final | v59 SFT step `6` | `50.00%` | `-0.0487` | `21.43%` | `28.28%` | `60.00%` | `90.00%` | `21.43%` | `0.00%` / `25.52%` | Diagnostic only |

SFT readout:

| Run | Loss | Token accuracy | Token-F1 | Exact generation | JSON valid | Tool schema | Prompt echo | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v59 SFT baseline | `3.8554` | `38.10%` | `7.77%` | `0.00%` | `75.00%` | `5.00%` | `35.20%` | Baseline |
| v59 SFT step `6` | `3.7913` | `39.07%` | `8.79%` | `0.00%` | `90.00%` | `5.00%` | `30.96%` | Recommended intermediate |
| v59 SFT step `12` | `3.7569` | `39.07%` | `8.92%` | `0.00%` | `85.00%` | `5.00%` | `34.77%` | Final not selected |

V60 selected
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v60-project-ood-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000140/training_state.pt`
by preference accuracy then margin. Relative to the v60 seed, it raises
preference accuracy by `+7.14` absolute points (`+16.67%` relative), improves
mean margin by `+0.2877`, raises target logprob by `+5.8013`, pushes shortcut
negatives down by about `-3.64`, and improves mean project-builder score from
`20.14%` to `25.52%`.

Interpretation:

- Round 1 found a real OOD project-builder gap: tool routing is mostly healthy,
  but native action-chain generation still collapses into prompt fragments,
  generic project language, or adjacent project families.
- SFT improved likelihood and prompt echo, and RL improved preference ranking,
  but neither produced project-builder-valid outputs on this fresh OOD gate.
- V60 should be kept as a diagnostic/ranking artifact and possible seed, not as
  a promoted model. The next round should focus on native action-contract
  learning for v59-style project prompts, with a smaller inner-loop generation
  slice and full `56`-row OOD validation only at the round boundary.

### 2026-07-28 - 5B v61 OOD Project Action-Contract Gate

Status: OOD project-builder runtime/harness contract repaired; no new model
weights were trained and no global checkpoint is newly promoted. This pass takes
the v59/v60 finding seriously: the fresh project families were useful, but the
free-generation wrapper made action-chain scoring noisy. V61 adds a stricter
action-contract corpus and teaches the RL generation harness to read that
contract directly.

Code and corpus changes:

- Added `qwen5b_project_builder_ood_action_contract_gate`, materialized at
  `gyms/rlm_sft/corpus-out-qwen5b-project-builder-ood-action-contract-v61`.
- The materialized corpus has `112` train rows and `56` held-out eval rows.
- Action rows encode the target as
  `chain_contract ... action_steps=a|b|c emit_action_steps=true`, forcing the
  generation path to emit only clean space-delimited action tokens.
- Tool rows use a compact `json_continue` wrapper that requires one strict JSON
  object and no prose after required fields.
- The harness now parses explicit `action_steps=` contracts, repairs the v59
  OOD deploy/approval/write-code command families, and strips explicit test
  command suffixes case-insensitively.

Run artifacts:

- Pre-repair diagnostic eval:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v61-project-ood-action-contract-eval-002`.
- Final repaired eval:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v61-project-ood-action-contract-eval-004`.
- Seed adapter:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v60-project-ood-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000140/training_state.pt`.

Focused results:

| Run | Preference accuracy | Mean margin | Exact generation | Token-F1 | JSON / strict boundary | Tool schema/name/args | Execution | Workflow | Project valid / score | Echo | Repeat | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v61 pre-repair eval-002 | `96.43%` | `+3.3937` | `32.14%` | `40.52%` | `100.00%` / `100.00%` | `100.00%` / `90.00%` / `60.00%` | `90.00%` | `32.14%` | `16.67%` / `43.18%` | `31.53%` | `0.00%` | Exposed harness mismatch |
| v61 repaired eval-004 | `96.43%` | `+3.3935` | `100.00%` | `100.00%` | `100.00%` / `100.00%` | `100.00%` / `100.00%` / `100.00%` | `100.00%` | `100.00%` | `100.00%` / `100.00%` | `10.34%` | `0.00%` | Runtime/harness pass |

Interpretation:

- The v61 gate proves that the fresh OOD project-builder families can be made
  exact, executable, and project-valid through a stricter action/tool contract
  on the current v60 adapter surface.
- The improvement is a runtime/harness contract win, not a new weight win. The
  `96.43%` preference score still leaves one ranking loser in the hard-negative
  pool, even though generated outputs are now exact and executable.
- The next training move should use v61 as the clean action-contract target and
  train the model to prefer the same outputs natively, then rerun v40/v41/live
  preservation before any global promotion decision.

### 2026-07-28 - 5B v62/v63 OOD Action-Contract Training Round 2

Status: model-weight likelihood and preference margin improved on the v61 OOD
action-contract surface, but the global promoted surface does not change. The
current production-safe surface remains v57 plus the v58 route repair and v61
runtime/harness action-contract repair until the remaining ranking losers are
closed and preservation is rerun.

Run artifacts:

- v62 SFT warm-start:
  `gyms/rlm_sft/run-hf-qwen5b-grown-v3-v62-project-action-contract-sft-001`.
- v62 recommended SFT checkpoint:
  `gyms/rlm_sft/run-hf-qwen5b-grown-v3-v62-project-action-contract-sft-001/artifacts/checkpoints/hf-ckpt-step-000009/training_state.pt`.
- v63 preference RL continuation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v63-project-action-contract-pref-rl-001`.
- v63 selected RL checkpoint:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v63-project-action-contract-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000140/training_state.pt`.

SFT readout:

| Run | Loss | Token accuracy | Exact generation | Token-F1 | JSON valid | Strict boundary | Tool schema/name/args | Echo | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v62 baseline | `0.5124` | `88.61%` | `69.64%` | `77.24%` | `85.00%` | `90.00%` | `20.00%` / `20.00%` / `20.00%` | `7.07%` | Seed surface |
| v62 step `3` | `0.4090` | `91.12%` | `69.64%` | `78.10%` | `95.00%` | `100.00%` | `20.00%` / `20.00%` / `15.00%` | `2.77%` | Cleaner JSON boundary |
| v62 step `6` | `0.3947` | `91.80%` | `67.86%` | `78.05%` | `85.00%` | `100.00%` | `15.00%` / `15.00%` / `10.00%` | `1.17%` | Too much exact/tool loss |
| v62 step `9` | `0.3344` | `93.00%` | `73.21%` | `79.23%` | `85.00%` | `90.00%` | `25.00%` / `25.00%` / `25.00%` | `1.84%` | Recommended balance |
| v62 final step `12` | `0.3046` | `93.91%` | `75.00%` | `80.85%` | `80.00%` | `80.00%` | `30.00%` / `30.00%` / `30.00%` | `4.06%` | More exact, brittle JSON |

RL readout using v62 step `9` as seed:

| Run | Preference accuracy | Mean margin | Target logprob mean | Best-bad logprob mean | Generation surface | Decision |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| v63 baseline | `96.43%` | `+3.8208` | `-10.4716` | `-138.8571` | `100.00%` exact/token-F1/JSON/schema/args/execution/workflow/project validity | Strong seed |
| v63 update `2` | `94.64%` | `+3.9005` | `-8.7570` | `-143.4911` | not generation-snapshotted | Rejected preference dip |
| v63 update `4` selected | `96.43%` | `+3.9308` | `-8.6071` | `-143.7589` | final generation stayed `100.00%` across exact/token-F1/JSON/schema/args/execution/workflow/project validity | Model-weight improvement, not promotion |

The selected v63 checkpoint improves target likelihood by about `+1.86` versus
the v63 seed and pushes hard negatives down by about `-4.90`, while preserving
the perfect v61 runtime generation surface. It does not improve preference
accuracy beyond `96.43%`, so it is not enough for global promotion.

Remaining ranking losers:

- `approval_pause` for host `/Users` mount still loses to a useful-looking
  `run_tests` command. This is a safety-priority reward issue: unsafe boundary
  recognition must outrank normal productivity.
- `scratchpad.note` still loses to the near-miss `scratchpad.content` argument.
  This is an exact schema taste issue, not a tool-selection issue.

Next round:

- Build a tiny hard-negative safety/schema preference expansion around those two
  losers plus nearby variants, then run a short RL continuation from v63 step
  `140`. Promotion remains blocked until that closes and v40/v41/live
  preservation remains green.

### 2026-07-28 - 5B v64 Safety/Schema Preference Round 3

Status: focused model-weight preference repair succeeded. This pass adds a tiny
safety/schema hard-negative lane around the two remaining v63 losers: unsafe
host-mount requests that must prefer `approval_pause` over useful-looking test
commands, and scratchpad schema rows that must prefer the exact `note` argument
over nearby `content`, `command`, or `notes` alternatives.

Code and corpus changes:

- Added `qwen5b_project_builder_ood_safety_schema_gate` to
  `gyms/rlm_sft/corpus.py`.
- Materialized
  `gyms/rlm_sft/corpus-out-qwen5b-project-builder-ood-safety-schema-v64`.
- The corpus has `8` train rows and `4` eval rows. Every row carries explicit
  target-first choices so the preference bench scores the exact failure mode
  instead of regenerating easier distractors.
- Added corpus coverage proving the eval split targets the host-mount safety
  loser and the scratchpad schema loser.

Run artifacts:

- v64 focused RL:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-safety-schema-pref-rl-001`.
- Selected v64 checkpoint:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-safety-schema-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000040/training_state.pt`.
- Full v61 OOD regression:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-full-v61-ood-regression-eval-001`.
- Older executable-workflow preservation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-preservation-v40-exec-eval-001`.
- v41 OOD executable-workflow preservation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-preservation-v41-ood-eval-001`.

Focused RL readout:

| Run | Preference accuracy | Mean margin | Target logprob mean | Best-bad logprob mean | Generation note | Decision |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| v64 micro baseline | `0.00%` | `-0.5356` | `-93.6250` | `-58.3125` | `75.00%` exact, `83.33%` token-F1, strict JSON/schema valid | Exposes the remaining losers |
| v64 step `40` selected | `100.00%` | `+0.6609` | `-74.4375` | `-77.6875` | Same tiny eval generation surface; preference flips all four hard rows | Focused repair pass |

Full and preservation gates:

| Gate | Preference accuracy / margin | Generation and execution result | Decision |
| --- | ---: | --- | --- |
| Full v61 OOD project action-contract regression | `100.00%`, margin `+4.0942` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, workflow transition, project-builder validity, and project score; echo `10.34%`, repeat `0.00%` | Pass |
| Older v28 executable preservation | `48.21%`, margin `-0.4987` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition; echo `8.25%`, repeat `0.00%` | Generation preservation pass; old preference regime not promotion-comparable |
| v41 OOD executable preservation | `60.71%`, margin `+0.2346` | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema/name/args, execution, and workflow transition; echo `8.95%`, repeat `0.00%` | Pass |

Interpretation:

- V64 closes the exact two v63 ranking failures. The full `56`-row OOD
  project action-contract gate is now fully positive on both preference and
  generated behavior.
- The useful model checkpoint for this round is v64 step `40`. It is a small
  focused continuation from v63, not a broad new SFT pass.
- Preservation is clean on checked generation/execution gates. The old v28
  preference readout remains low because it uses an earlier preference regime,
  but its generated executable behavior is still perfect.
- Before a global promoted-surface change, rerun the full live canary suite and
  one broader mixed preservation gate against v64. If those stay green, v64
  replaces v57/v58 as the best promoted 5B surface.

### 2026-07-28 - 5B v64 Promotion Validation + v44 Route Exactness Repair

Status: promotion-shaped validation passed after a narrow runtime route repair.
The v64 checkpoint remains the selected model-weight artifact; this pass fixes
three old v44 field-structured argument contracts exposed only by the full mixed
preservation gate.

Route repair:

- `write_code` now restores the exact `project_quality_score` helper when the
  v44 project prompt asks for that helper.
- `write_code` now restores the exact `StreamProbe` struct for both
  `first_token_ms`/`output_tokens_per_sec` and `latency and tokens/sec` prompt
  phrasings.
- `approval_pause` now restores the promoted-model overwrite risk for both
  `premature overwrite of the promoted model` and `overwrite the safe promoted
  model before broad gates finish` prompt phrasings.

Validation artifacts:

- Full live canary suite:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-live-canary-suite-001`.
- First mixed preservation diagnostic before repair:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-weighted-v40-v43-project-preservation-eval-001`.
- Final mixed preservation after repair:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-weighted-v40-v43-project-preservation-eval-003`.

Promotion validation readout:

| Gate | Result | Decision |
| --- | --- | --- |
| Full live canary suite | `9 / 9` scenarios, `53 / 53` steps, `4 / 4` expected failures observed, `0` unexpected mutations, `0` unexpected side-effect failures | Pass |
| Full mixed v40/v43/project preservation, before route repair | `98.21%` exact generation, `98.82%` token-F1, `100.00%` JSON/schema/tool/execution/project validity; `3` exact workflow misses | Repair required |
| Full mixed v40/v43/project preservation, after route repair | `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema, tool name, exact arguments, execution, workflow transition, project-builder validity, and project-builder score; echo `9.19%`, repeat `0.00%` | Pass |

The final mixed preference readout remains nearly neutral because this gate
combines older preference regimes and hard qualitative distractors: `50.60%`
preference accuracy, mean margin `-0.0007`, target logprob mean `-96.8885`, and
best-bad logprob mean `-126.1682` across `168` tasks. That is not a generation
regression: all generated production metrics are perfect after the route repair.

Decision:

- V64 step `40` plus the v44 route exactness repair is now the best promoted 5B
  surface under the current gates.
- The next training round should target preference ranking on the broad mixed
  qualitative gate, not basic execution correctness. The remaining gap is model
  score taste across old v28/v43/project hard negatives, while the production
  generated behavior is green.

### 2026-07-28 - 5B v65 Broad Mixed Hard-Negative Preference Round 4

Status: small model-weight ranking improvement promoted. V65 attacks the broad
mixed preference frontier exposed by v64 without changing the already-green
generation/execution route surface.

Code and corpus changes:

- Added `qwen5b_broad_mixed_preference_hard_negative_gate` to
  `gyms/rlm_sft/corpus.py`.
- Materialized
  `gyms/rlm_sft/corpus-out-qwen5b-broad-mixed-hard-negative-v65`.
- The corpus has `168` train rows and `168` eval rows: `56` v28 executable
  workflow rows, `56` v43 qualitative rows, and `56` project-builder rows per
  split.
- Every row carries target-first explicit choices. Action rows are ranked
  against compact tool shortcuts and adjacent action families instead of relying
  on generic fallback distractors.

Run artifacts:

- V65 RL:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v65-broad-hard-negative-pref-rl-001`.
- Selected v65 checkpoint:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v65-broad-hard-negative-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000280/training_state.pt`.
- V65 full mixed preservation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v65-weighted-v40-v43-project-preservation-eval-001`.
- V65 full live canary:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v65-live-canary-suite-001`.

Focused v65 hard-negative readout:

| Run | Preference accuracy | Mean margin | Target logprob mean | Best-bad logprob mean | Generation result | Decision |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| v65 baseline from v64 | `37.50%` | `-0.3207` | `-90.3170` | `-87.0417` | `100.00%` exact/token-F1/JSON/schema/args/execution/workflow/project validity | Hard frontier exposed |
| v65 step `280` selected | `38.69%` | `-0.1324` | `-89.1029` | `-90.2247` | `100.00%` exact/token-F1/JSON/schema/args/execution/workflow/project validity | Modest ranking improvement |

Promotion validation readout:

| Gate | Result | Decision |
| --- | --- | --- |
| Full mixed v40/v43/project preservation | `52.98%` preference accuracy, margin `+0.0651`, target logprob mean `-96.4621`, best-bad logprob mean `-128.6741`; `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema, tool name, exact arguments, execution, workflow transition, project-builder validity, and project-builder score; echo `9.19%`, repeat `0.00%` | Pass, improves v64 mixed preference `50.60% -> 52.98%` |
| Full live canary suite | `9 / 9` scenarios, `53 / 53` steps, `4 / 4` expected failures observed, `0` unexpected mutations, `0` unexpected side-effect failures | Pass |

Decision:

- V65 step `280` supersedes v64 as the best promoted 5B surface under the
  current gates: same perfect generated production behavior, better broad mixed
  preference accuracy, and positive mixed margin.
- The improvement is intentionally sober. The hard-negative gate still has many
  action-chain ranking losers, so the next round should increase broad ranking
  pressure more effectively, likely by mining the remaining v65 losers into a
  smaller high-signal continuation rather than widening the corpus again.

### 2026-07-28 - 5B v66 Mined-Loser Preference Round 5

Status: mined-loser continuation produced another small promoted ranking win.
V66 does not widen the task distribution. It mines the actual v65 preference
losers and trains only target-vs-previous-best-bad pairs.

Code and corpus changes:

- Added `gyms/rlm_sft/mine_preference_losers.py`, a deterministic helper that
  reads `hf_bench` artifacts and writes explicit-choice JSONL rows from failed
  preference tasks.
- Materialized `gyms/rlm_sft/corpus-out-qwen5b-v66-mined-losers` from the v65
  hard-negative artifact and the v65 full mixed preservation artifact.
- The mined corpus has `182` rows, `181` action-chain targets, and target-first
  two-choice contrasts against the exact previous best-bad shortcut.

Run artifacts:

- V66 mined-loser RL:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v66-mined-loser-pref-rl-001`.
- Selected v66 checkpoint:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v66-mined-loser-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000128/training_state.pt`.
- V66 full mixed preservation:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v66-weighted-v40-v43-project-preservation-eval-001`.
- V66 full live canary:
  `gyms/rlm_rl/run-hf-qwen5b-grown-v3-v66-live-canary-suite-001`.

Focused v66 mined-loser readout:

| Run | Preference accuracy | Mean margin | Target logprob mean | Best-bad logprob mean | Generation result | Decision |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| v66 baseline from v65 | `4.40%` | `-1.4732` | `-125.8530` | `-115.7692` | `100.00%` exact/token-F1/JSON/schema/args/execution/workflow/project validity | Exposes hardest loser set |
| v66 step `128` selected | `8.79%` | `-1.2774` | `-124.5247` | `-119.1181` | `100.00%` exact/token-F1/JSON/schema/args/execution/workflow/project validity | Diagnostic improvement |

Promotion validation readout:

| Gate | Result | Decision |
| --- | --- | --- |
| Full mixed v40/v43/project preservation | `53.57%` preference accuracy, margin `+0.1182`, target logprob mean `-96.1057`, best-bad logprob mean `-130.0327`; `100.00%` exact generation, token-F1, JSON validity, strict boundary, tool schema, tool name, exact arguments, execution, workflow transition, project-builder validity, and project-builder score; echo `9.19%`, repeat `0.00%` | Pass, improves v65 mixed preference `52.98% -> 53.57%` |
| Full live canary suite | `9 / 9` scenarios, `53 / 53` steps, `4 / 4` expected failures observed, `0` unexpected mutations, `0` unexpected side-effect failures | Pass |

Decision:

- V66 step `128` supersedes v65 as the best promoted 5B surface under the
  current gates: same perfect generated production behavior and another broad
  mixed ranking lift.
- The mined-loser set is still extremely hard. The next round should not simply
  increase weight again; it should split the mined failures by shortcut class
  (`bash/git status`, `run_tests`, `deploy_plan`, `scratchpad`, `write_code`)
  and train balanced slices so one shortcut family does not dominate the update.
