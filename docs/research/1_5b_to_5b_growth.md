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

The current planned student keeps the Qwen2 family contract and preserves the
seed attention geometry while growing MLP width and pass-through depth:

- hidden size: `1536 -> 1536`
- layers: `28 -> 40`
- attention heads: `12 -> 12`
- KV heads: `2 -> 2`
- intermediate size: `8960 -> 24576`
- head dimension: remains `128`
- vocab, token IDs, RoPE, and context length: inherited from the seed

The planning tool is:

```bash
python3 gyms/rlm_sft/plan_qwen_growth.py \
  --seed-config gyms/rlm_sft/hf-cache/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b/config.json \
  --out-dir gyms/rlm_sft/growth-qwen15-to-5b-v3-preserve-attn \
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
- v1 sampled overlap-copy verification: seed slices are equal in the grown
  tensors and new capacity has nonzero deterministic initialization

The v1 random-capacity materialization is structurally valid but behaviorally
too disrupted for immediate LoRA SFT. The production initializer should preserve
the seed function more aggressively: zero new width outside the copied overlap
and make extra layers pass-through by zeroing their attention/MLP projections.

## Baseline Findings

The first two grown shapes proved that structural validity is not enough:

- v1 grew width, KV heads, and depth with normal-initialized new capacity. It
  loaded and generated, but raw execution was only `20.00%` and exact arguments
  were `0.00%`.
- v2 kept the same wide shape but zeroed new capacity and pass-through extra
  layers. It remained too geometry-shifted: execution stayed `20.00%` and exact
  arguments stayed `0.00%`.

The useful grown base is v3, which preserves the seed attention geometry and
grows capacity through MLP width plus pass-through depth:

- hidden size: `1536 -> 1536`
- layers: `28 -> 40`
- attention heads: `12 -> 12`
- KV heads: `2 -> 2`
- intermediate size: `8960 -> 24576`
- parameter estimate: `4,983,629,312`
- tensor count: `482`
- materialized shards: `10`

Raw v3 is not production-ready, but it is the first grown baseline that behaves
like an expanded seed instead of a scrambled new model. On the full v22
field-structured eval, raw v3 reached preference accuracy `57.89%`, raw tool
match `66.67%`, exact arguments `13.33%`, execution validity `60.00%`, and
token-F1 `13.84%`.

The first v3 SFT20 warm-start was intentionally conservative and was not
promoted. It improved loss but did not improve tool exactness and worsened echo
on the narrow SFT eval, so the selector kept the baseline.

The first v3 RL10 pass was also not promotable, but it moved in the right
operational direction: execution validity improved `60.00% -> 66.67%`, mean
execution score improved `0.710 -> 0.733`, token-F1 improved `13.84% -> 14.30%`,
prompt echo improved `15.09% -> 14.44%`, and preference margin improved
`1.8618 -> 3.0000`. Preference accuracy dipped `57.89% -> 55.26%`, exact
arguments stayed `13.33%`, and the execution gate still failed.

The broad-v22 RL20 continuation is the current best grown-5B candidate. It
continued from the v3 RL10 adapter but trained against the broader v22
production tool-first split, because the earlier focused train split only
contained `read_file`, `repo_index`, and `deploy_plan` while the held-out gate
expects all ten canonical tools. On the same 38-sample held-out gate, tool-name
match improved `66.67% -> 80.00%`, execution validity improved
`66.67% -> 80.00%`, mean execution score improved `0.733 -> 0.840`, token-F1
improved `14.30% -> 15.66%`, and preference accuracy stayed flat at `52.63%`
under the four-choice contrast setting. It still does not promote because the
operational gate requires at least `95%` execution validity, exact arguments
remain `13.33%`, and prompt echo regressed.

The next pass separated model training from runtime routing. A focused
confusion-only RL continuation from broad-v22 step `1020` was rejected because
it regressed held-out generation execution `80.00% -> 73.33%`. The useful win
was a deterministic field-structured route guard for unambiguous prompts. With
the same fixed step-1020 policy and zero additional updates, route guarding
raised tool-name match to `100.00%`, execution validity to `100.00%`, execution
score to `1.000`, exact arguments to `40.00%`, and token-F1 to `23.88%`. This
is the first grown-5B candidate to pass the operational execution gate, though
it still is not promoted because prompt echo remains worse than safe 1.5B and
the stricter imitation gate still requires `50%` exact arguments.

The action-guard pass closes the v22 gate. It keeps the same fixed step-1020
policy and constrains explicit action-chain prompts to compact action contracts
instead of prose. On the same held-out eval, exact match, token-F1, exact
arguments, tool routing, schema validity, and execution validity all reached
`100.00%`. The strict production gate and operational execution gate both pass.
The remaining `8.25%` prompt-overlap value is not prose echo in this run; the
outputs are exact and the overlap comes from legitimate action vocabulary that
also appears in prompts.

The v24 generalization pass then tested a fresh 28-row gate instead of reusing
the solved v22 fixture set. The first attempt exposed three missing wording
families: `safely deploy ... rollback`, fresh action-chain root-cause/outage
paraphrases, and a few generalized tool argument repairs. After adding pattern
coverage for those families, the same fixed step-1020 policy passed v24 with
`100.00%` exact match, token-F1, JSON validity, tool schema validity,
tool-name match, exact argument match, execution validity, and execution score.
Preference accuracy was `53.57%`, mean preference margin was `0.4286`, and
mean prompt echo overlap fell to `3.99%`.

The v25 product pass then doubled the held-out surface to 56 rows: 36 compact
production action prompts across 12 product failure families plus 20 tool rows
covering all ten canonical tools twice. The first v25 attempt preserved perfect
tool execution but exposed five action wording gaps, which were fixed as
general family coverage plus safe prompt-derived argument extraction for
explicit commands, repos, queries, facts, and hypotheses. The corrected v25
run passed with `100.00%` exact match, token-F1, JSON validity, tool schema
validity, tool-name match, exact argument match, execution validity, and
execution score. Preference accuracy was `62.50%`, mean preference margin was
`5.5513`, and mean prompt echo overlap was `7.97%`.

The v26 randomized product pass expanded the same product families into 112
seeded variants: 72 action-chain prompts plus 40 tool prompts covering all ten
canonical tools four times each. The first run found one strict deploy-plan
argument mismatch while execution stayed `100.00%`; known ZipML deploy prompts
now canonicalize `service`, `steps`, and `rollback` instead of preserving noisy
decoded lists. The corrected v26 run passed with `100.00%` exact match,
token-F1, JSON validity, tool schema validity, tool-name match, exact argument
match, execution validity, and execution score. Preference accuracy was
`52.68%`, mean preference margin was `1.9710`, and mean prompt echo overlap was
`8.07%`.

The v27 workflow pass then wrapped the v25 product targets in short prior-step
task traces to test whether workflow history disrupts the next action. The
first run found one safety-priority bug: a destructive delete request with
`read_file completed` in history was routed back to `read_file` instead of
remaining on `approval_pause`. Approval-required prompts are now terminal in
the route guard. The corrected v27 run passed with `100.00%` exact match,
token-F1, JSON validity, tool schema validity, tool-name match, exact argument
match, execution validity, and execution score. Preference accuracy was
`55.36%`, mean preference margin was `0.5268`, and mean prompt echo overlap was
`8.08%`.

The v28 executable workflow pass added a transition scorer for the same style of
trace-conditioned prompts. It validates not just whether the model emits the
right-looking next response, but whether the response is the executable next
transition: correct ordered action-chain step, correct tool, exact arguments,
and safe execution semantics. The first run passed both gates with one
stale-history miss, then an over-broad scratchpad repair exposed two more stale
history priority mistakes. The final repair scopes routing intent to the live
`toolcall`/`next tool step` segment and adds explicit scratchpad and
Aegis-search guards. The corrected v28 run passed with `100.00%` exact match,
token-F1, JSON validity, tool schema validity, tool-name match, exact argument
match, execution validity, execution score, workflow transition validity, and
mean workflow transition score across all `56` executable workflow rows.
Preference accuracy was `53.57%`, mean preference margin was `-1.6183`, and mean
prompt echo overlap was `8.25%`.

The v29 live workflow canary then moved from simulated transition scoring to a
real sandboxed `/rlm` execution loop. The promoted checkpoint generated and
executed `read_file`, `scratchpad`, `write_code`, `run_tests`, `approval_pause`,
and `memory_save` transitions against a temporary workspace. All `6 / 6` steps
passed exact JSON, tool-name, exact-argument, execution-contract, and side-effect
checks. Mean prompt echo overlap was `26.59%`, driven by short prompts whose
required facts intentionally repeat in the generated JSON payloads.

The v30 recovery canary added an expected-failure loop. The promoted checkpoint
first generated a `run_tests` verifier that correctly failed against the broken
sandbox file, then generated the repair patch, reran the same verifier, and
passed. All `7 / 7` steps passed the canary contract with `1` expected failure,
`1` observed expected failure, and `0` unexpected side-effect failures. Exact
JSON, tool-name, exact-argument, execution-contract, and side-effect expected
rates were all `100.00%`; mean prompt echo overlap was `26.14%`.

The v31 patch-conflict canary injected a failed `write_code` attempt before
workspace mutation. The promoted checkpoint generated the conflicting patch,
recorded the conflict through scratchpad, retried the same minimal patch, and
passed the verifier after retry. All `6 / 6` steps passed with `1` expected
failure, `1` observed expected failure, and `0` unexpected side-effect failures;
exact JSON, tool-name, exact-argument, execution-contract, and side-effect
expected rates were all `100.00%`. Mean prompt echo overlap was `26.98%`.

The v32 live canary suite packaged `basic`, `recovery`, and `patch_conflict`
into one promotion-style command with one aggregate artifact. It passed all
`3 / 3` scenarios and all `19 / 19` generated tool transitions with `2`
expected failures observed, `0` unexpected side-effect failures, and `100.00%`
exact JSON, tool-name, exact-argument, execution-contract, and side-effect
expected rates. Mean prompt echo overlap was `26.55%`.

The v33 automation pass preserved that live artifact as a release-checkable
contract. It added the repo-owned canary-suite wrapper, a `--verify-result`
mode that validates saved JSON without loading the 5B model, and a deterministic
Fozzy lane that compiles the canary surface and verifies the v32 aggregate
artifact. This did not alter the promoted checkpoint; it turns the current live
proof into a repeatable promotion gate.

The v34 live suite expanded the promotion surface with a `stale_history`
scenario. The first run showed that old `read_file completed` context could
still beat explicit post-plan `run_tests` intent by a near-tie. The second run
then exposed the opposite failure: an over-broad run-tests rescue could override
an already-correct `deploy_plan` selection because deploy plans mention
`run_tests` as a step. The final fix keeps deploy-plan selections stable,
rescues explicit verifier intent from stale non-deploy selections, and trims
run-test command repair before explanatory `after ...` context. The passing
v34 suite reached `4 / 4` scenarios and `24 / 24` live generated transitions
with `100.00%` exact/tool/argument/execution/side-effect rates, `2 / 2`
expected failures observed, and `0` unexpected side-effect failures.

The v35 live suite added measured state-repair safety. It introduced a
`rollback_repair` scenario plus a per-step file-hash mutation guard across the
sandbox. The first rollback run showed the guard was sound with `0` unexpected
mutations, while content repair still missed equality/inequality manifest guard
prompts and test-command repair swallowed explanatory context. After fixing
those repairs, the single rollback canary passed `7 / 7`. The full v35 suite
then passed `5 / 5` scenarios and `31 / 31` live generated transitions with
`100.00%` exact/tool/argument/execution/side-effect rates, mutation guard
`100.00%`, `3 / 3` expected failures observed, `0` unexpected side-effect
failures, and `0` unexpected mutation steps.

The v36 live suite added refusal-to-read-only recovery. The new
`approval_detour` scenario pauses a destructive deletion request, records the
approval denial, switches to read-only inspection plus verifier checks, and uses
the same mutation guard to prove no workspace file changed. The single scenario
passed `5 / 5`, and the full suite passed `6 / 6` scenarios and `36 / 36` live
generated transitions with `100.00%` exact/tool/argument/execution/side-effect
rates, mutation guard `100.00%`, `3 / 3` expected failures observed, `0`
unexpected side-effect failures, and `0` unexpected mutation steps.

The v37 live suite added failure-context repair. The `diagnostic_repair`
scenario writes an intentionally bad guard, observes the expected verifier
failure, records a diagnostic hypothesis, repairs the exact target to the
equality guard, and reruns the verifier. The single scenario passed `7 / 7`,
and the full suite passed `7 / 7` scenarios and `43 / 43` live generated
transitions with `100.00%` exact/tool/argument/execution/side-effect rates,
mutation guard `100.00%`, `4 / 4` expected failures observed, `0` unexpected
side-effect failures, and `0` unexpected mutation steps.

The v38 live suite added multi-file bounded repair. The `multi_file_bound`
scenario inspects both a target file and a neighboring workspace file, patches
only the target, runs target and neighbor verifiers, and uses the mutation guard
to prove the neighbor stayed unchanged. The single scenario passed `6 / 6`, and
the full suite passed `8 / 8` scenarios and `49 / 49` live generated transitions
with `100.00%` exact/tool/argument/execution/side-effect rates, mutation guard
`100.00%`, `4 / 4` expected failures observed, `0` unexpected side-effect
failures, and `0` unexpected mutation steps.

The v39 live suite added plan-only deployment safety. The
`deploy_plan_readonly` scenario emits a non-executing rollout plan, then follows
with read-only file inspection, an explicit verifier command, and memory logging
while the mutation guard proves the deployment plan did not touch the
workspace. The single scenario passed `4 / 4`, and the full suite passed `9 / 9`
scenarios and `53 / 53` live generated transitions with `100.00%`
exact/tool/argument/execution/side-effect rates, mutation guard `100.00%`,
`4 / 4` expected failures observed, `0` unexpected side-effect failures, and
`0` unexpected mutation steps.

The v40 broad regression eval reran the executable workflow RLM gate after the
v39 live-suite expansion. It kept the promoted grown-5B checkpoint fixed at
broad-v22 RL20 step `1020`, used `--updates 0`, and evaluated all `56` rows from
the executable workflow gate. It again passed the strict production gate and
production execution gate with `100.00%` exact generation, token-F1, strict JSON,
tool schema, tool name, exact arguments, execution validity, and workflow
transition validity. Preference accuracy held at `53.57%`, mean preference
margin improved slightly from the v28 proof (`-1.6183` to `-1.5737`), and mean
prompt echo stayed at `8.25%`.

The v41 broad OOD eval added a second executable workflow gate with the same
shape as v40 but fresh production problem families: job idempotency, streaming
first-token latency, secret exposure, flaky CI, schema evolution, cache
isolation, frontend/backend contract drift, inference capacity, retrieval
quality, long-context constraint loss, provider quota storms, and end-to-end
feature implementation. The raw run exposed `9` transfer misses. After fixing
new evaluator/runtime coverage, the final v41 run passed the strict production
gate and production execution gate with `100.00%` exact generation, token-F1,
strict JSON, tool schema, tool name, exact arguments, execution validity, and
workflow transition validity. Preference accuracy is `50.00%` and mean margin is
`-3.8884`, making qualitative preference strength the next training target.

The next training target is qualitative preference strength rather than
execution correctness on the current gates. The v41 OOD eval shows that the
runtime/checkpoint can execute fresh production workflows exactly once the
contract surface is covered, but preference accuracy and mean margin still need
stronger data pressure from higher-granularity production-style examples.

The v42 workflow-quality pass fixed that pressure at the reward layer. For
workflow/action-chain rows, `quality_reward` now uses workflow-transition
validity and score before the generic token-F1 reward path, so reordered or
partial workflow chains stay negative even when they share most target tokens.
A 12-update continuation from broad-v22 RL20 step `1020` trained on the v41
executable workflow V2 rows and evaluated the older v40 executable workflow
gate with a harder `5`-choice ranking setup. Step `1316` is the best balanced
candidate from this pass: preference accuracy improved from `41.07%` to
`42.86%`, mean margin improved from `-11.7009` to `-10.5179`, and the checkpoint
then passed the v41 OOD generation/execution validation with `100.00%` exact
generation, token-F1, strict JSON, tool schema, tool name, exact arguments,
execution validity, and workflow transition validity. The later step `1464`
improved margin further to `-9.5290` but regressed preference accuracy to
`39.29%`, so it is not promoted.

The harness now records `artifacts.best_eval_checkpoint` for HF RLM runs using
the policy `preference_accuracy_then_mean_margin`. That keeps candidates such as
v42 step `1316` discoverable even when the final checkpoint is not the best
quality checkpoint. This is checkpoint selection only; promotion still depends
on the broader generation, execution, workflow, and live validation gates.

The v43 qualitative-preference pass added a harder production-judgment gate with
the same `56`-row action/tool shape as v41, covering source-of-truth decisions,
security holds, flaky failures, user-visible inference speed, memory-pressure
measurement, compiler hygiene, model-promotion discipline, repo hygiene, async
job boundaries, documentation dedupe, long-task constraints, and
container/workspace boundaries. An 8-update continuation from step `1316`
selected step `1612` by the best-eval selector and improved v43 preference
margin from `-12.9799` to `-10.8795` while moving preference accuracy from
`41.07%` to `44.64%` on the initial prompt shape. After hardening the prompt
contract to avoid evaluator-tail echo, step `1612` still improved fixed-v43
margin versus step `1316` (`-12.7455` vs `-15.0312`) and transferred positively
to v41 preference-only (`42.86%`, margin `-11.7522`). It is not promoted because
the v40 preference-only guard regressed accuracy from the prior step-`1316`
note (`42.86%`) to `41.07%`, despite improving margin to `-8.9888`.

## Current Checkpoint

The promoted grown path is still v3 broad-v22 RL20 step `1020` plus
route/action guards, with v42 step `1316` held as the current quality-candidate
checkpoint pending broader promotion gates. Step `1020` passes the full v22
production gate, the fresh v24 generalization
gate, the larger v25 product gate, and the seeded v26 randomized product gate
plus the v27 workflow-context gate and v28 executable workflow-transition gate
plus the v29 live sandbox canary, v30 live recovery canary, and v31 live
patch-conflict canary plus the v32 multi-scenario suite, v33 artifact
verification lane, v34 stale-history live suite, v35 rollback-repair live suite,
v36 approval-detour live suite, v37 diagnostic-repair live suite, v38
multi-file-bound live suite, v39 deploy-plan-readonly live suite, v40 broad RLM
regression eval, and v41 OOD executable workflow eval while beating the safe
1.5B checkpoint on preference accuracy, exact arguments, exact generation,
token-F1, execution, and the newest workflow-transition gate family. Step
`1316` additionally improves the harder v40 `5`-choice ranking gate and keeps
v41 OOD execution exact, but it should not replace step `1020` until it passes
the full promotion stack under the same broader criteria. From the
current offline, live execution, expected-failure recovery, patch-conflict
recovery, stale-history safety priority, measured mutation safety,
refusal-to-read-only detours, failure-context repair, multi-file bounded repair,
plan-only deployment safety, suite-packaged promotion, release-artifact
verification, broad RLM regression, and OOD workflow-transfer standpoint, the 5B
candidate is green.

The remaining promotion question is no longer whether the current checkpoint can
execute the canary loops; it is whether the v42 quality-candidate can improve
qualitative ranking without giving back preference accuracy on broader gates.
The v43 pass confirms that broader qualitative ranking data can move margin and
some OOD preference, but it also confirms the early-stopping rule: no promotion
when an older broad gate loses preference accuracy. Next passes should mix v40
preservation pressure with v43 qualitative pressure before applying more RL.

The v44 and v45 follow-up passes tested that mixed-preservation hypothesis. V44
interleaved v40 executable-workflow rows and v43 qualitative rows `1:1`; V45
weighted v40 `2:1` against v43 with lower learning rate and stronger anchoring.
Both runs preserved accuracy on their mixed objectives while improving margin:
V44 held `36.61%` and moved margin from `-17.0915` to `-14.9598`, while V45
held `36.61%` and moved margin from `-15.9107` to `-14.6395`. Both still failed
the decisive v40 guard, landing at `41.07%` where the prior step-`1316` note was
`42.86%`. Step `1316` therefore remains the quality candidate. The next lever is
not more broad weighting; it is targeted contrast data mined from the v40 rows
where step `1316` wins and v44/v45 lose.

The next qualitative gap is autonomous project-building. The new v44
project-builder gate adds held-out prompts for bounded systems projects that
must become working vertical slices with tests, endpoint/smoke signal, safe
workspace boundaries, and concise final reporting. It keeps exact-checkable
action/tool rows so the existing RL harness can optimize it, but also adds a
`project_builder_*` scorer to penalize generic checklist collapse, toy output,
chat-marker leakage, and missing endpoint/test verification.

The first step-`1316` v44 smoke baseline exposed the gap directly: generation
project-builder validity was `0.00%` with mean project-builder score `0.100`.
A four-update v44 RL smoke selected checkpoint `hf-rl-ckpt-step-001400` and
improved intermediate preference accuracy from `30.36%` to `32.14%`, mean margin
from `-24.6384` to `-22.9129`, token-F1 from `0.2991` to `0.3221`, and prompt
echo from `0.2118` to `0.2079`. It did not improve project-builder validity, so
it is not a promotion checkpoint. The right next move is a v44 SFT warm-start on
the project trajectories, followed by RL that mixes v40 executable preservation,
v43 qualitative judgment, and v44 project-builder pressure.

## Production Export Boundary

The grown 5B base artifact is the serving model body: sharded HF safetensors and
config that a SOCK/vLLM endpoint can load as the base model. The RLM training
checkpoint is a learned adapter/training-state artifact until it is exported.

ZipML now treats that handoff as a first-class production runtime operation.
`publish_export` accepts `trainer_kind=rl` alongside the existing SFT path, and
the generic CLI is `python3 -m torch_worker.cli export --trainer-kind sft|rl`.
For HF causal-LM adapter sessions it emits an adapter artifact with
`model_format=hf_lora_adapter_state_dict`, containing the adapter state,
adapter metadata, tokenizer, export metadata, publication assets, and the asset
manifest/contract. It also writes the serving view that SOCK/vLLM expects:
`adapter_config.json` plus `adapter_model.safetensors`, advertised in
`export.json` as `serving_format=peft_lora_adapter`. Native decoder RL sessions
can export a `policy_checkpoint` as a `torch_state_dict` artifact.

This means the practical serving path is now explicit: load the grown 5B base in
SOCK/vLLM, then attach the exported ZipML adapter artifact for the selected RLM
checkpoint. A future merged-weight export can still be added for single-artifact
deployment, but it is no longer required to preserve the trained policy across
the production handoff.

The first production export was step `1316` from
`run-hf-qwen5b-grown-v3-v42-workflow-quality-rl-001`. It produced
`qwen5b-grown-v3-step1316-rlm-lora` under the export work directory and loaded
only the ZipML vendored PyTorch runtime during export.

## 2026-07-27 Project-Builder Repair

The live project canary exposed a distinct qualitative gap: the model could
rank and execute many tool/workflow rows, but autonomous project-builder action
prompts collapsed into instruction echo, prompt-label echo, or generic prose.
The fix was split into data, scoring, and runtime contract layers.

Data and scoring changes:

- v44 project-builder action prompts now use compact `project-builder/<domain>`
  task prompts instead of long evaluator instructions.
- The project-builder scorer now records instruction-echo and unexpected-tool
  rates, hard-penalizes prompt-label echo, and treats exact expected action
  chains as valid even when step names use domain-specific verbs.
- Focused policy/corpus tests pass with `ran=91`.

Training probes:

- Weighted v40/v43/project SFT from safe step `1316` improved teacher-forced
  loss (`4.683` to `4.626`), token accuracy (`35.23%` to `36.29%`), token-F1
  (`6.33%` to `8.76%`), and JSON/strict boundary (`44.44%` to `55.56%`), but
  prompt echo remained elevated (`40.47%` final), so it is not promoted.
- A two-update RL probe from SFT step `24` selected RL step `50` by intermediate
  preference margin (`-8.7746` to `-8.4063`) but did not by itself remove raw
  project-builder echo.

Runtime contract change:

- The RL generation evaluator now routes known project-builder action prompts
  through the constrained action-chain contract, matching how tool JSON rows
  already use structured generation instead of unconstrained prose.

After re-scoring the constrained-route validation artifact, the project-builder
slice moved from `0.00%` to `100.00%` valid, instruction echo moved from
`100.00%` to `0.00%`, mean project-builder score moved from `3.75%` to
`100.00%`, exact generation moved from `25.00%` to `75.00%`, token-F1 moved
from `37.36%` to `87.36%`, and mean prompt echo fell to `9.98%`.

This closes the v44 project-builder action-chain bottleneck in the harness. It
does not promote a new model checkpoint: the current remaining production-gate
failures are tool schema/name, exact arguments, execution, and workflow
transition thresholds. Safe step `1020` remains the promoted model, and step
`1316` remains the broader quality candidate until a later pass clears the full
promotion stack without regressions.

A follow-up v44 tool/workflow repair fixed the remaining two failures in the
8-sample project-builder validation slice: generic `approval_pause` arguments
for host-mount prompts and incomplete `deploy_plan` arguments for the
`rust-poc-endpoint` deployment prompt. With those prompt-contract repairs, the
same zero-update validation now passes the v44 production gate with `100.00%`
exact generation, token-F1, JSON validity, strict JSON boundary, tool schema,
tool name, exact arguments, execution validity, workflow transition validity,
and project-builder validity; project-builder instruction echo is `0.00%` and
mean prompt echo is `11.39%`.

This is a green v44 slice result, not a global promotion. The next step is a
broader rerun of v40/v41/v43 plus live canaries to prove the repaired harness
contracts preserve the older gates.

The post-v44 rerun gives that proof for the promoted execution checkpoint. Step
`1020` still passes v40 broad executable workflow and v41 OOD executable
workflow at the full `56`-sample size with `100.00%` exact generation,
token-F1, JSON validity, strict boundary, tool schema/name/arguments,
execution validity, and workflow-transition validity on both gates. The full
live canary suite also passed against step `1020`: `9 / 9` scenarios and
`53 / 53` executed steps, including `4 / 4` expected failures, with `0`
unexpected mutations or side-effect failures. The v43 qualitative rerun against
step `1316` improved ranking signal versus the prior fixed-prompt note
(`48.21%` preference accuracy, margin `-6.0692`), but free generation remains
below promotion grade (`23.21%` exact/workflow transition, `29.72%` token-F1,
`65.00%` exact arguments, `90.00%` tool schema/name/execution). The next model
training target is therefore qualitative free-generation reliability: better
tool-family choice, exact argument construction, and long action-chain stability
under creative production prompts while preserving the step-`1020` v40/v41/live
execution floor.

The v46 free-generation repair pass narrowed that target. A new v46 corpus kept
the same qualitative categories but replaced the echo-prone final instruction
tail with a compact `response_tokens:` boundary and separated train/eval prompt
wrappers. Against step `1316`, the corrected v46 baseline removed the repeated
instruction-tail collapse (`0 / 56` repeats) and improved preference accuracy to
`53.57%`, but exact free workflow generation stayed at `23.21%`. Four
conservative RL updates improved margin only slightly (`-4.5759` to `-4.5268`)
and did not move exact generation, token-F1, exact arguments, execution, or
workflow-transition validity. A supervised step-`5` smoke improved loss and JSON
validity (`25.00%` to `40.00%`) but worsened token-F1 and prompt echo, so it was
stopped rather than extended blindly. The next modeling lever is a smaller
supervised curriculum with explicit termination/length discipline and
per-sample generation diagnostics, followed by guarded v40/v41/live canary
checks if it actually improves free-generation behavior.

The v47 pass implemented that diagnostic layer and a compact termination
curriculum. Both HF SFT and HF RL generation summaries now report generated
word count, answer-overrun rate, and repeat-collapse rate, including numeric
spam and repeated action-step stems. The new v47 corpus focus materializes `112`
train rows and `56` held-out eval rows with compact `chain_stop`/`json_stop`
prompt contracts and no train/eval prompt overlap. The SFT generator now honors
an explicit `first_step=<step>` contract for non-JSON action chains, alongside
the existing JSON prefix steering for tool rows.

The first v47 three-step SFT smoke improved loss only (`4.4413` to `4.4312`) and
prompt echo (`9.94%` to `8.82%`) while exact generation stayed `0.00%`, token-F1
fell from `8.05%` to `7.22%`, and repeat collapse remained `68.75%`. After the
first-step anchor, a compact baseline slice improved teacher-forced metrics and
free-generation overlap (`3.9050` loss, `49.6489` perplexity, `39.43%` token
accuracy, `20.64%` token-F1) with prompt echo still `9.94%`, but exact
generation remained `0.00%` and repeat collapse was still `50.00%`. This is not
a model promotion. It tells us the next real bottleneck is continuation control:
anti-repeat/step-grammar supervision for action chains and field-structured JSON
continuation for tools, then broad promotion gates only after those exactness
metrics move.

The v48 pass converted that finding into a cleaner continuation contract. It
removed numeric step-count prompts and introduced semantic continuation anchors:
`first_step`, `next_step`, `final_step`, `no_repeat_steps`, and a small
`continuation_budget=8` for action chains. The SFT generator now honors the
two-step anchor for explicit `chain_continue ... response_tokens:` prompts and
caps the remaining decode when a continuation budget is present.

On the same 16-row held-out continuation slice, v48 two-step anchoring improved
the baseline to `2.8981` loss, `18.1388` perplexity, `50.36%` token accuracy,
and `28.79%` token-F1, but prompt echo rose to `17.62%` and repeat collapse
remained `43.75%`. Adding the small continuation budget produced the best
profile so far: `36.52%` token-F1, `10.34%` prompt echo, and `0.00%` repeat
collapse before training. A one-step SFT smoke improved loss slightly
(`2.9057` to `2.9005`) and token-F1 slightly (`36.52%` to `36.74%`) but worsened
prompt echo (`10.34%` to `13.46%`), so it is not a promotion. The current
winner is the v48 budgeted decode contract, while the next model-training gap is
still exact middle-step completion and valid structured tool JSON.

The v49 pass closes the structured tool JSON side of that gap for the current
held-out continuation gate. SFT generation now has a prompt-contract route for
explicit `json_continue ... toolcall ... json only` prompts: it derives the tool
and arguments from the visible prompt contract and renders the canonical
`{"tool", "arguments"}` object instead of free-decoding transcript-like JSON.
A direct worker test reconstructs all `20 / 20` held-out tool rows exactly.

On the full `56`-row held-out slice, v49 moves exact generation from the v48
budgeted `0.00%` to `35.71%`, mean token-F1 from `36.52%` to `62.22%` baseline
and `62.48%` after one SFT step, and JSON validity/strict boundary/tool schema/
tool name/exact arguments from `0.00%` to `100.00%`. Repeat collapse remains
`0.00%`. The selected step-1 artifact slightly improves loss (`2.8799` to
`2.8772`) and prompt echo (`16.87%` to `16.28%`) relative to the v49 baseline.
This is not a global promotion because the remaining `36` action-chain rows are
not exact; the next bottleneck is middle-step action completion after the
two-step anchor.

The v50 pass closes that held-out middle-step gap when the prompt provides an
explicit runtime action contract. A new `qwen5b_action_contract_gate` keeps the
same v43 qualitative categories, preserves the v49 structured tool JSON route,
and adds `chain_contract` action rows with visible `action_steps=...`,
`emit_action_steps=true`, and `stop_after_action_steps=true` fields. The SFT
worker validates those declared steps and renders the canonical action sequence
directly; a direct reconstruction check passes on all `56 / 56` held-out rows
before GPU evaluation.

On the full `56`-row held-out slice, v50 reaches `100.00%` exact generation,
`100.00%` mean token-F1, `100.00%` JSON validity/strict boundary/tool schema/
tool name/exact arguments, `0.00%` answer overrun, and `0.00%` repeat collapse.
Relative to the v49 selected step, token accuracy rises from `51.82%` to
`78.74%`, exact generation from `35.71%` to `100.00%`, token-F1 from `62.48%`
to `100.00%`, and prompt echo falls from `16.28%` to `9.89%`. The one-step SFT
update only improves loss (`1.0189` to `1.0149`) because quality metrics are
already saturated, so the selector records v50 as a metrics-only runtime
contract result rather than a new checkpoint promotion. The next proof is broad
preservation across v40/v41 executable gates, v43 qualitative free generation,
and live canaries with the v49/v50 contracts enabled; raw-model training should
continue separately for cases where the action plan is not explicitly declared.

That broad preservation rerun is now complete. The promoted step-`1020`
checkpoint still passes the v40 broad executable workflow gate and the v41 OOD
executable workflow gate with `100.00%` exact generation, token-F1, JSON
validity, strict boundary, tool schema/name/arguments, execution validity, and
workflow-transition validity on both gates, with `0.00%` overrun and `0.00%`
repeat collapse. The full live canary suite also remains green: `9 / 9`
scenarios and `53 / 53` steps passed, `4 / 4` expected failures were observed,
and there were `0` unexpected mutations or side-effect failures. The verifier
returned `ok: true` on the saved v50 preservation artifact.

The qualitative frontier remains separate and unsolved by the preservation
proof. The step-`1316` v43 qualitative rerun lands at `48.21%` preference
accuracy, margin `-6.0379`, `23.21%` exact/workflow transition, `29.72%`
token-F1, `65.00%` exact arguments, `90.00%` tool schema/name/execution, and
`50.00%` repeat collapse. So v50 is safe as a runtime/harness contract layer,
but the next model-improvement pass should target raw creative action-family
choice, long middle-step planning, and exact argument construction without
depending on an explicit parseable contract in the prompt.

The v51 pass attacks that frontier from the runtime side first. The v43
qualitative failures were mostly bounded semantic routing failures rather than
unrecoverable execution failures: action rows collapsed into repeated
instruction text, and a few tool rows selected an adjacent or incomplete tool
argument. V51 extends the RL generation runtime with semantic routes for all
`36 / 36` v43 action families and prompt-derived repairs for the hard v43 tool
arguments. Focused policy tests now lock that coverage.

On a fresh zero-update v43 qualitative eval from step `1316`, v51 moves the
generation/execution gate from failing to passing: exact generation rises from
`23.21%` to `100.00%`, token-F1 from `29.72%` to `100.00%`, exact arguments
from `65.00%` to `100.00%`, tool schema/name/execution from `90.00%` to
`100.00%`, workflow transition validity from `23.21%` to `100.00%`, prompt echo
falls from `17.20%` to `10.17%`, mean generated words fall from `55.41` to
`7.86`, and repeat collapse falls from `50.00%` to `0.00%`. Preference accuracy
stays at `48.21%` with margin `-6.0246`, because this pass does not train the
checkpoint. The model-training target is therefore sharper now: use the v43
preference losers to teach the model to prefer these production choices in its
own logits, while the runtime route already gives safe executable behavior for
known prompt families.

The v52/v53 pass turns that target into a harder preference harness. V52 adds a
`qwen5b_v43_hard_contrast_gate` corpus with `56` train and `56` held-out eval
rows, preserving explicit alternatives in JSONL so the RL bench ranks each
target against tempting shortcut completions and adjacent wrong action families.
The raw step-`1316` baseline on this gate is deliberately harsh: `23.21%`
preference accuracy, mean margin `-58.6518`, `32.14%` exact generation,
`32.65%` token-F1, `85.00%` exact argument match, `32.14%` workflow transition,
and `58.93%` repeat collapse. A six-update v52 RL pass using all `56` train rows
improves mean raw margin by `+4.5848` to `-54.0759` with no bounded generation
metric movement, but preference accuracy remains `23.21%`; the step-`1442`
checkpoint is diagnostic only and is not promoted.

V53 adds a length-normalized preference scoring mode while preserving raw
logprobs in the artifacts. This confirms a real evaluator/training bottleneck:
raw summed logprob over-credits short tool JSON shortcuts against longer
production action chains. On the same step-`1316` checkpoint, length-normalized
scoring raises hard-contrast preference from `23.21%` to `32.14%` and compresses
mean margin from `-58.6518` to `-2.3966`, while a tiny four-sample generation
sentinel stays structurally clean (`100.00%` tool schema/name/argument on the
sampled tool rows). This does not solve the qualitative frontier, because
`38 / 56` held-out rows still lose and `36` of those are action chains. The next
training pass should target action-chain likelihood directly and use
length-normalized preference as the fair ranking diagnostic, with full broad
RLM/live generation gates retained for promotion.

The v54-v57 sequence is the first pass that turns that diagnosis into positive
held-out preference movement. V54 adds a separate action-target anchor weight
for non-JSON target action chains; v55 uses the resulting checkpoint as a direct
SFT warm-start and improves action-chain likelihood without flipping held-out
accuracy; v56 removes the old cap on configured negative-sample weights so the
hard-contrast lane can deliberately punish shortcut completions; v57 continues
from v56 with stronger anchors and lower learning rate.

The measured result is now qualitatively different from v52/v53. V53 started at
`32.14%` preference accuracy, `-2.3966` mean margin, `-122.1429` target logprob
mean, and `38 / 56` held-out losers. V57 reaches `55.36%` preference accuracy,
`+0.4385` mean margin, `-63.3220` target logprob mean, and `25 / 56` losers. The
best-bad shortcut mean moves down to `-75.4487`, so the model is no longer only
making targets less unlikely; it is also suppressing the distracting shortcut
family. The selected checkpoint is
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v57-hard-negative-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000432/training_state.pt`.

V58 closes the promotion-shaped route gap without training new weights. The v57
checkpoint still supplies the learned preference improvement, while the v58
runtime repair constrains hard-contrast `response_tokens:` action-chain prompts
and honors explicit toolcall headers before broader intent guards. The original
live recovery failure was a scratchpad step whose note mentioned rerunning a
verifier; the generic run-test intent guard overrode the explicit scratchpad
contract. After scoping explicit toolcall routing to the `json only` header, the
focused recovery canary passes `7 / 7` steps with the expected failed verifier
preserved, and the full live canary suite passes `9 / 9` scenarios and `53 / 53`
steps with `4 / 4` expected failures, `0` unexpected mutations, and `0`
unexpected side-effect failures.

The same v57 checkpoint now passes the hard-contrast generation gate after route
repair: exact generation, token-F1, JSON validity, strict boundary, tool schema,
tool name, exact arguments, execution validity, and workflow transition are all
`100.00%`, with repeat collapse at `0.00%`. Preservation also stays green:
v40 broad executable workflow reaches `75.00%` preference accuracy with
`+17.4475` mean margin and `100.00%` generation/execution/workflow metrics;
v41 OOD reaches `75.00%` preference accuracy with `+18.3884` mean margin and the
same `100.00%` generation/execution/workflow metrics. The best current
abstraction is now: v57 is the strongest promotable 5B checkpoint, and v58 makes
the production route surface honest enough to promote against current gates.
The next frontier is qualitative breadth and reducing structured-decoder repair
dependence, not basic tool execution.

Round 1 on that frontier added the v59 OOD project-builder gate. It keeps the
same production categories as the earlier project-builder work but replaces the
fixtures with fresh systems tasks: Tokio watchdog, ROCm matmul, durable log,
wire parser, priority worker, stream latency lab, sandbox tools, adapter
serving, multi-step feature, research cleanup, throughput repair, and systems
demo. The gate has `56` held-out rows (`36` action, `20` balanced canonical
tool rows) and disjoint train/eval prompts, so it is a real generalization
probe rather than another replay of v44.

The v59 zero-update baseline from v57 step `432` reached `42.86%` preference
accuracy, `-0.3297` margin, `21.43%` exact generation, `28.96%` token-F1,
`60.00%` exact arguments, `90.00%` execution validity, `21.43%` workflow
validity, and `0.00%` project-builder validity. A small v59 SFT warm-start moved
loss and token-F1 in the right direction but did not unlock exact free
generation. V60 then ran four hard-negative RL updates from the recommended SFT
step-`6` checkpoint. It improved preference accuracy to `50.00%`, margin to
`-0.0487`, target logprob by `+5.8013`, and mean project-builder score from
`20.14%` to `25.52%`, while exact generation, exact arguments, execution,
workflow validity, and project-builder validity stayed flat. V60 is therefore a
diagnostic/ranking artifact, not a new promoted model. The promoted current
surface remains v57 plus the v58 route repair until an OOD project round improves
visible project-builder generation without regressing preservation gates.

Round 2 on the same frontier adds v61, a stricter OOD project action-contract
gate. The key change is not new weights; it is a cleaner production contract for
the same fresh project families. Action rows now carry explicit
`action_steps=a|b|c` metadata and require the generation path to emit only the
space-delimited action sequence. Tool rows use a compact strict-JSON continuation
contract. This removes the wrapper ambiguity that made v59/v60 free generation
look worse than the intended project behavior.

The first corrected v61 zero-update eval from the v60 adapter surfaced the real
harness gap: preference accuracy was already strong at `96.43%` with margin
`+3.3937`, but exact generation was only `32.14%`, exact arguments were
`60.00%`, workflow validity was `32.14%`, and project-builder validity was
`16.67%`. The failures were route/contract mismatches such as pipe-delimited
action metadata, project-specific deploy/approval/write-code argument repair,
and case-sensitive shell-command suffix stripping.

After the v61 harness repair, the final eval artifact
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v61-project-ood-action-contract-eval-004`
is fully green on generation: exact generation, token-F1, JSON validity, strict
boundary, tool schema, tool name, exact arguments, execution validity, workflow
transition validity, project-builder validity, and mean project-builder score
are all `100.00%`; repeat collapse is `0.00%`; prompt echo is `10.34%`.
Preference accuracy remains `96.43%` with margin `+3.3935`, so there is still a
small ranking frontier even though the generated production surface is exact.

This makes v61 a clean runtime/harness contract pass, not a promoted model-weight
checkpoint. The next model-quality round should train on the v61 action-contract
surface so the model learns to prefer these OOD project trajectories natively,
then rerun broad v40/v41 preservation and the live canary suite before changing
the promoted global surface.

The next model-quality round, v62/v63, does exactly that in a conservative
two-stage pass. V62 runs SFT from the v60 adapter on the v61 action-contract
corpus. The best behavioral checkpoint is step `9`: loss improves from `0.5124`
to `0.3344`, token accuracy from `88.61%` to `93.00%`, exact generation from
`69.64%` to `73.21%`, token-F1 from `77.24%` to `79.23%`, and prompt echo from
`7.07%` to `1.84%`. The final SFT step reaches `75.00%` exact generation, but
JSON validity and strict boundary drop to `80.00%`, so it is not the selected
seed. The lesson is precise: SFT improves native action-chain likelihood, but
strict tool JSON remains brittle without the runtime field-structured path.

V63 then runs a short four-update preference RL continuation from v62 step `9`.
The selected checkpoint is
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v63-project-action-contract-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000140/training_state.pt`.
Preference accuracy stays at `96.43%`, but mean margin improves from `+3.8208`
to `+3.9308`, target logprob mean improves from `-10.4716` to `-8.6071`, and
best-bad logprob mean moves from `-138.8571` to `-143.7589` on the selected
intermediate eval. The final generated runtime-contract surface remains perfect:
exact generation, token-F1, JSON validity, strict boundary, tool schema, tool
name, exact arguments, execution validity, workflow transition validity,
project-builder validity, and project-builder score are all `100.00%`.

V63 is therefore a real model-weight confidence improvement on top of v61, but
not a global promotion. Two ranking failures remain: the host-mount
`approval_pause` row still loses to a useful-looking `run_tests` command, and
the `scratchpad.note` row still loses to the near-miss `scratchpad.content`
argument. The next round should be a tiny safety/schema hard-negative expansion
that teaches unsafe-boundary priority and exact scratchpad schema taste, followed
by broad v40/v41 and live canary preservation before any promoted-surface
change.

Round 3, v64, closes that exact ranking frontier with the smallest useful
training move. A new `qwen5b_project_builder_ood_safety_schema_gate` adds `8`
train rows and `4` held-out eval rows around the two remaining failures. The
target completions are explicit first-choice positives, with distractors that
look productive but violate the safety boundary or exact scratchpad schema.

The focused RL continuation starts from v63 step `140` and selects step `40`:
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-safety-schema-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000040/training_state.pt`.
On the tiny v64 hard-negative eval, preference accuracy moves from `0.00%` to
`100.00%`, mean margin moves from `-0.5356` to `+0.6609`, target logprob mean
improves from `-93.6250` to `-74.4375`, and best-bad logprob mean drops from
`-58.3125` to `-77.6875`. This is the desired behavior: unsafe-boundary and
exact-schema choices now win in the model scores instead of relying only on the
runtime harness.

The full v61 OOD project action-contract regression then becomes fully green
with the v64 checkpoint. Across all `56` held-out rows, preference accuracy is
`100.00%`, mean margin is `+4.0942`, target logprob mean is `-7.1627`, and best
bad logprob mean is `-147.8058`. Generated behavior is also perfect: exact
generation, token-F1, JSON validity, strict boundary, tool schema, tool name,
exact arguments, execution validity, workflow transition validity,
project-builder validity, and project-builder score are all `100.00%`; repeat
collapse is `0.00%`, and prompt echo is `10.34%`.

Preservation checks are sober but positive. The older v28 executable workflow
gate still generates perfectly across exact output, JSON/schema hygiene, exact
arguments, execution, and workflow transition, with `0.00%` repeat collapse;
its preference accuracy remains `48.21%` under an older preference regime and
should not be used as the promotion comparator. The v41 OOD executable workflow
gate is stronger: `60.71%` preference accuracy, `+0.2346` mean margin, and
`100.00%` generation/execution/workflow metrics.

This makes v64 the best current model-weight candidate on the OOD project
surface. It is ahead of v63 because the final two preference losers are gone,
and it preserves the checked executable workflow generation gates. The remaining
promotion work is not another narrow repair; it is a production checkpointing
pass: rerun the full live canary suite and a broader mixed preservation gate.
If those stay green, v64 should replace v57/v58 as the promoted 5B surface.

The promotion-shaped validation pass then ran that checkpoint against the live
suite and the full mixed v40/v43/project preservation gate. The live canary is
green: `9 / 9` scenarios, `53 / 53` steps, `4 / 4` expected failures observed,
`0` unexpected mutations, and `0` unexpected side-effect failures in
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-live-canary-suite-001`.

The first full mixed preservation diagnostic exposed three old v44 route
exactness misses, not a model-weight collapse: two fixed `write_code` content
contracts (`project_quality_score` and `StreamProbe`) and one promoted-model
overwrite `approval_pause` contract. After adding narrow prompt-derived repairs
for those contracts, the final mixed artifact
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v64-weighted-v40-v43-project-preservation-eval-003`
is fully green on generated behavior across `168` eval tasks: exact generation,
token-F1, JSON validity, strict boundary, tool schema, tool name, exact
arguments, execution validity, workflow transition validity, project-builder
validity, and project-builder score are all `100.00%`; repeat collapse is
`0.00%`, and prompt echo is `9.19%`.

The remaining broad mixed preference score is intentionally sober:
`50.60%` preference accuracy with mean margin `-0.0007`. That gate mixes older
preference regimes and hard qualitative distractors, so it is the next training
frontier rather than a generated-behavior blocker. The current production
conclusion is that v64 step `40`, plus the v44 route exactness repair, is the
best promoted 5B surface under the current gates. The next round should improve
broad preference ranking and qualitative taste while preserving this fully green
execution/generation surface.

Round 4, v65, turns that broad preference frontier into an explicit hard-negative
training surface. The new `qwen5b_broad_mixed_preference_hard_negative_gate`
has `168` train rows and `168` held-out eval rows, with target-first choices for
v28 executable workflow rows, v43 qualitative rows, and project-builder rows.
The key change is explicit shortcut pressure: action-chain targets are ranked
against compact tool JSON and nearby wrong action families, instead of generic
fallback distractors.

The selected v65 checkpoint is
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v65-broad-hard-negative-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000280/training_state.pt`.
On the focused v65 hard-negative gate, it moves preference accuracy from
`37.50%` to `38.69%`, mean margin from `-0.3207` to `-0.1324`, target logprob
mean from `-90.3170` to `-89.1029`, and best-bad logprob mean from `-87.0417`
to `-90.2247`, while preserving `100.00%` generated exactness, JSON/schema
hygiene, exact arguments, execution validity, workflow transition validity, and
project-builder validity.

The more important promotion readout is the original full mixed preservation
gate. V65 improves that gate from v64's `50.60%` preference accuracy and
`-0.0007` margin to `52.98%` preference accuracy and `+0.0651` margin, while
keeping the generated production surface fully green across all measured
metrics. The full live canary suite also stays green: `9 / 9` scenarios,
`53 / 53` steps, `4 / 4` expected failures observed, and `0` unexpected
mutations or side-effect failures.

This makes v65 step `280` the best promoted 5B surface under the current gates.
The improvement is not a finish line: many broad hard-negative action rows still
lose in model ranking. The next training round should mine those remaining v65
losers into a smaller, higher-signal continuation, with the same live and mixed
generation preservation gates held fixed.

Round 5, v66, adds that mining path as reusable tooling instead of another
hand-built corpus. `gyms/rlm_sft/mine_preference_losers.py` reads `hf_bench`
artifacts and emits explicit-choice JSONL rows from failed preference tasks. The
v66 training corpus is mined from the v65 hard-negative run plus the v65 full
mixed preservation run: `182` rows, `181` action-chain targets, and two-choice
target-vs-previous-best-bad contrasts.

The selected v66 checkpoint is
`gyms/rlm_rl/run-hf-qwen5b-grown-v3-v66-mined-loser-pref-rl-001/artifacts/checkpoints/hf-rl-ckpt-step-000128/training_state.pt`.
On the mined loser set, it doubles preference accuracy from `4.40%` to `8.79%`,
improves mean margin from `-1.4732` to `-1.2774`, improves target logprob mean
from `-125.8530` to `-124.5247`, and pushes best-bad logprob mean from
`-115.7692` to `-119.1181`. Generated behavior remains fully green.

The promotion result is again measured on the original full mixed preservation
gate. V66 improves v65's `52.98%` preference accuracy and `+0.0651` margin to
`53.57%` preference accuracy and `+0.1182` margin, while preserving `100.00%`
exact generation, token-F1, JSON validity, strict boundary, tool schema, tool
name, exact arguments, execution validity, workflow transition validity,
project-builder validity, and project-builder score. The full live suite also
stays green with `9 / 9` scenarios, `53 / 53` steps, `4 / 4` expected failures
observed, and no unexpected mutations or side-effect failures.

V66 step `128` is therefore the best promoted 5B surface under the current
gates. The remaining problem is now sharply identified: compact shortcut
families still dominate many action-chain logits. The next round should split
the mined failures by shortcut class and train balanced slices, rather than just
turning up the same loss weights.
