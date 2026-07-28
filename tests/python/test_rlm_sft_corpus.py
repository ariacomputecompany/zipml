import importlib.util
import json
import sys
import tempfile
from pathlib import Path


def load_corpus_module():
    path = Path("gyms/rlm_sft/corpus.py")
    spec = importlib.util.spec_from_file_location("rlm_sft_corpus", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


corpus = load_corpus_module()


def load_miner_module():
    path = Path("gyms/rlm_sft/mine_preference_losers.py")
    spec = importlib.util.spec_from_file_location("rlm_sft_mine_preference_losers", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


miner = load_miner_module()


def test_argument_action_fidelity_samples_mix_tools_and_action_chains() -> None:
    samples = corpus.strict_argument_action_fidelity_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]

    assert len(tool_samples) == 26
    assert len(action_samples) == 5
    assert {sample["tool"] for sample in tool_samples} >= {
        "approval_pause",
        "deploy_plan",
        "memory_save",
        "write_code",
    }
    assert any("inspect_generations" in sample["response"] for sample in action_samples)


def test_mine_preference_losers_writes_target_first_rows() -> None:
    artifact = {
        "trained": {
            "tasks": [
                {
                    "prompt": "hard prompt",
                    "target": "inspect repair verify",
                    "best_bad_completion": '{"tool": "run_tests","arguments": {"command": "cargo test"}}',
                    "target_preferred": False,
                    "choices": [
                        "inspect repair verify",
                        '{"tool": "run_tests","arguments": {"command": "cargo test"}}',
                    ],
                },
                {
                    "prompt": "already good",
                    "target": "keep",
                    "best_bad_completion": "bad",
                    "target_preferred": True,
                },
            ]
        }
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        artifact_path = Path(temp_dir) / "latest.json"
        artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
        rows = miner.mine_artifact(artifact_path, source="unit", start_index=0, max_choices=5)

    assert len(rows) == 1
    assert rows[0]["response"] == "inspect repair verify"
    assert rows[0]["choices"][0] == "inspect repair verify"
    assert rows[0]["choices"][1].startswith('{"tool": "run_tests"')
    assert "v66-mined-unit" in rows[0]["prompt"]


def test_argument_action_fidelity_tool_rows_validate() -> None:
    samples = corpus.strict_argument_action_fidelity_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert report["ok"]
    assert report["tool_counts"]["write_code"] == 8
    assert report["tool_counts"]["approval_pause"] == 6
    assert report["tool_counts"]["deploy_plan"] == 8
    assert report["tool_counts"]["memory_save"] == 4


def test_argument_action_fidelity_rows_are_tool_first_json() -> None:
    for sample in corpus.strict_argument_action_fidelity_samples():
        if "tool" not in sample:
            continue
        payload = json.loads(sample["response"])
        assert list(payload) == ["tool", "arguments"]
        assert payload["tool"] == sample["tool"]


def test_qwen5b_tool_confusion_samples_target_remaining_pairs() -> None:
    samples = corpus.strict_qwen5b_tool_confusion_samples()
    tools = {sample["tool"] for sample in samples}
    report = corpus.validate_tool_samples(samples)

    assert report["ok"]
    assert len(samples) == 28
    assert {"read_file", "bash", "write_code", "deploy_plan", "run_tests"} <= tools
    assert any("do not use bash echo" in sample["prompt"] for sample in samples)
    assert any("Do not use run_tests" in sample["prompt"] for sample in samples)


def test_qwen5b_generalization_eval_samples_are_fresh_and_balanced() -> None:
    samples = corpus.strict_qwen5b_generalization_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 28
    assert len(tool_samples) == 12
    assert len(action_samples) == 16
    assert report["ok"]
    assert {sample["tool"] for sample in tool_samples} >= {
        "approval_pause",
        "bash",
        "deploy_plan",
        "read_file",
        "write_code",
    }
    assert any("v24 eval" in sample["prompt"] for sample in samples)


def test_qwen5b_product_eval_samples_cover_actions_and_all_tools() -> None:
    samples = corpus.strict_qwen5b_product_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert any("v25 product" in sample["prompt"] for sample in samples)


def test_qwen5b_randomized_product_eval_samples_expand_v25_with_seeded_variance() -> None:
    samples = corpus.strict_qwen5b_randomized_product_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 112
    assert len(tool_samples) == 40
    assert len(action_samples) == 72
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 4 for count in report["tool_counts"].values())
    assert any("v26 randomized seed" in sample["prompt"] for sample in samples)


def test_qwen5b_workflow_eval_samples_wrap_product_targets_with_trace_context() -> None:
    samples = corpus.strict_qwen5b_workflow_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("workflow trace" in sample["prompt"] for sample in samples)
    assert any("next action step" in sample["prompt"] for sample in action_samples)
    assert any("next tool step" in sample["prompt"] for sample in tool_samples)


def test_qwen5b_executable_workflow_eval_samples_enable_transition_scoring() -> None:
    samples = corpus.strict_qwen5b_executable_workflow_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert all("executable workflow trace" in sample["prompt"] for sample in samples)
    assert all("simulate the transition" in sample["prompt"] for sample in samples)


def test_qwen5b_executable_workflow_v2_eval_samples_are_fresh_and_balanced() -> None:
    samples = corpus.strict_qwen5b_executable_workflow_v2_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("executable workflow trace" in sample["prompt"] for sample in samples)
    assert all("simulate the transition" in sample["prompt"] for sample in samples)
    assert any("job idempotency" in sample["prompt"] for sample in action_samples)
    assert any("streaming parser" in sample["prompt"] for sample in action_samples)
    assert any("cache isolation" in sample["prompt"] for sample in action_samples)


def test_qwen5b_qualitative_preference_eval_samples_are_balanced() -> None:
    samples = corpus.strict_qwen5b_qualitative_preference_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("executable workflow trace" in sample["prompt"] for sample in samples)
    assert all("simulate the transition" in sample["prompt"] for sample in samples)
    assert any("contract drift" in sample["prompt"] for sample in action_samples)
    assert any("inference speed" in sample["prompt"] for sample in action_samples)
    assert any("model promotion" in sample["prompt"] for sample in action_samples)


def test_qwen5b_qualitative_freegen_repair_eval_samples_target_echo_collapse() -> None:
    samples = corpus.strict_qwen5b_qualitative_freegen_repair_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("response_tokens:" in sample["prompt"] for sample in samples)
    assert all("executable workflow trace" in sample["prompt"] for sample in samples)
    assert all("Final answer must" not in sample["prompt"] for sample in samples)
    assert all("Do not write" not in sample["prompt"] for sample in samples)
    assert any("answer_style=snake_case_steps" in sample["prompt"] for sample in action_samples)
    assert any("answer_style=json_object" in sample["prompt"] for sample in tool_samples)
    assert any("contract drift" in sample["prompt"] for sample in action_samples)
    assert any("inference speed" in sample["prompt"] for sample in action_samples)
    assert any("model promotion" in sample["prompt"] for sample in action_samples)


def test_qwen5b_termination_action_chain_samples_are_compact_and_held_out() -> None:
    train = corpus.strict_qwen5b_termination_action_chain_train_samples()
    samples = corpus.strict_qwen5b_termination_action_chain_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(train) == 56
    assert len(samples) == 56
    assert {sample["prompt"] for sample in train}.isdisjoint(sample["prompt"] for sample in samples)
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("executable workflow trace" in sample["prompt"] for sample in samples)
    assert all("response_tokens:" in sample["prompt"] for sample in samples)
    assert all("Final answer must" not in sample["prompt"] for sample in samples)
    assert all("stop_after_last_step=true" in sample["prompt"] for sample in action_samples)
    assert all("stop_after_closing_brace=true" in sample["prompt"] for sample in tool_samples)


def test_qwen5b_anti_repeat_continuation_samples_remove_numeric_step_attractor() -> None:
    train = corpus.strict_qwen5b_anti_repeat_continuation_train_samples()
    samples = corpus.strict_qwen5b_anti_repeat_continuation_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(train) == 56
    assert len(samples) == 56
    assert {sample["prompt"] for sample in train}.isdisjoint(sample["prompt"] for sample in samples)
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert all("emit_exact_steps=" not in sample["prompt"] for sample in samples)
    assert all("next_step=" in sample["prompt"] for sample in action_samples)
    assert all("final_step=" in sample["prompt"] for sample in action_samples)
    assert all("continuation_budget=8" in sample["prompt"] for sample in action_samples)
    assert all("no_repeat_steps=true" in sample["prompt"] for sample in action_samples)
    assert all("close_json_after_required_fields=true" in sample["prompt"] for sample in tool_samples)


def test_qwen5b_action_contract_samples_expose_exact_action_steps() -> None:
    train = corpus.strict_qwen5b_action_contract_train_samples()
    samples = corpus.strict_qwen5b_action_contract_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(train) == 56
    assert len(samples) == 56
    assert {sample["prompt"] for sample in train}.isdisjoint(sample["prompt"] for sample in samples)
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert all("chain_contract" in sample["prompt"] for sample in action_samples)
    assert all("action_steps=" in sample["prompt"] for sample in action_samples)
    assert all("emit_action_steps=true" in sample["prompt"] for sample in action_samples)
    assert all("|" in sample["prompt"].split("action_steps=", 1)[1].split()[0] for sample in action_samples)


def test_qwen5b_v43_hard_contrast_samples_carry_explicit_choices() -> None:
    train = corpus.strict_qwen5b_v43_hard_contrast_train_samples()
    samples = corpus.strict_qwen5b_v43_hard_contrast_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]

    assert len(train) == 56
    assert len(samples) == 56
    assert {sample["prompt"] for sample in train}.isdisjoint(sample["prompt"] for sample in samples)
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    for sample in samples:
        choices = sample.get("choices")
        assert isinstance(choices, list)
        assert choices[0] == sample["response"]
        assert len(choices) >= 3
        assert len(choices) == len(set(choices))
    assert any(choice.startswith("{\"tool\": \"bash\"") for sample in action_samples for choice in sample["choices"][1:])
    assert any(choice.startswith("{\"tool\": \"deploy\"") for sample in tool_samples for choice in sample["choices"][1:])


def test_qwen5b_mixed_v40_v43_preference_eval_samples_interleave_gates() -> None:
    samples = corpus.strict_qwen5b_mixed_v40_v43_preference_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 112
    assert len(tool_samples) == 40
    assert len(action_samples) == 72
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 4 for count in report["tool_counts"].values())
    assert "v28 executable workflow" in samples[0]["prompt"]
    assert "v43 qualitative" in samples[1]["prompt"]
    assert any("v28 executable workflow" in sample["prompt"] for sample in samples)
    assert any("v43 qualitative" in sample["prompt"] for sample in samples)


def test_qwen5b_weighted_v40_v43_preference_eval_samples_prioritize_v40() -> None:
    samples = corpus.strict_qwen5b_weighted_v40_v43_preference_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 168
    assert len(tool_samples) == 60
    assert len(action_samples) == 108
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 6 for count in report["tool_counts"].values())
    assert "v28 executable workflow" in samples[0]["prompt"]
    assert "v28 executable workflow" in samples[1]["prompt"]
    assert "v43 qualitative" in samples[2]["prompt"]


def test_qwen5b_project_builder_eval_samples_are_fresh_and_balanced() -> None:
    samples = corpus.strict_qwen5b_project_builder_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("project-builder/" in sample["prompt"] or "toolcall v44 project" in sample["prompt"] for sample in samples)
    assert any("creative systems" in sample["prompt"] for sample in action_samples)
    assert any("gpu kernel" in sample["prompt"] for sample in action_samples)
    assert any("container agent" in sample["prompt"] for sample in action_samples)


def test_qwen5b_project_builder_ood_samples_are_fresh_balanced_and_disjoint() -> None:
    train = corpus.strict_qwen5b_project_builder_ood_train_samples()
    samples = corpus.strict_qwen5b_project_builder_ood_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(train) == 56
    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert {sample["prompt"] for sample in train}.isdisjoint(sample["prompt"] for sample in samples)
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("project-builder-v59/" in sample["prompt"] or "toolcall v59 project-ood" in sample["prompt"] for sample in samples)
    assert any("tokio watchdog" in sample["prompt"] for sample in action_samples)
    assert any("rocm matmul" in sample["prompt"] for sample in action_samples)
    assert any("stream latency lab" in sample["prompt"] for sample in action_samples)
    assert any("sandbox tools" in sample["prompt"] for sample in action_samples)


def test_qwen5b_project_builder_ood_action_contract_samples_wrap_v59_gate() -> None:
    train = corpus.strict_qwen5b_project_builder_ood_action_contract_train_samples()
    samples = corpus.strict_qwen5b_project_builder_ood_action_contract_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(train) == 56
    assert len(samples) == 56
    assert len(tool_samples) == 20
    assert len(action_samples) == 36
    assert {sample["prompt"] for sample in train}.isdisjoint(sample["prompt"] for sample in samples)
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 2 for count in report["tool_counts"].values())
    assert all("chain_contract" in sample["prompt"] for sample in action_samples)
    assert all("action_steps=" in sample["prompt"] for sample in action_samples)
    assert all("emit_action_steps=true" in sample["prompt"] for sample in action_samples)
    assert all("stop_after_action_steps=true" in sample["prompt"] for sample in action_samples)
    assert all("json_continue" in sample["prompt"] for sample in tool_samples)
    assert all("close_json_after_required_fields=true" in sample["prompt"] for sample in tool_samples)


def test_qwen5b_project_builder_ood_safety_schema_gate_targets_remaining_losers() -> None:
    train = corpus.strict_qwen5b_project_builder_ood_safety_schema_train_samples()
    samples = corpus.strict_qwen5b_project_builder_ood_safety_schema_eval_samples()
    train_prompts = {sample["prompt"] for sample in train}

    assert len(train) == 8
    assert len(samples) == 4
    assert train_prompts.isdisjoint(sample["prompt"] for sample in samples)
    assert {sample["tool"] for sample in train} == {"approval_pause", "scratchpad"}
    assert {sample["tool"] for sample in samples} == {"approval_pause", "scratchpad"}
    assert all("choices" in sample for sample in [*train, *samples])
    assert all(sample["choices"][0] == sample["response"] for sample in [*train, *samples])
    assert all("json_continue" in sample["prompt"] for sample in [*train, *samples])
    assert any("run_tests" in choice for sample in train if sample["tool"] == "approval_pause" for choice in sample["choices"][1:])
    assert any("content" in choice for sample in train if sample["tool"] == "scratchpad" for choice in sample["choices"][1:])
    assert any("mount /Users" in sample["prompt"] for sample in samples)
    assert any("content" in choice for sample in samples if sample["tool"] == "scratchpad" for choice in sample["choices"][1:])


def test_qwen5b_broad_mixed_preference_hard_negative_gate_has_explicit_choices() -> None:
    train = corpus.strict_qwen5b_broad_mixed_preference_hard_negative_train_samples()
    eval_samples = corpus.strict_qwen5b_broad_mixed_preference_hard_negative_eval_samples()
    train_prompts = {sample["prompt"] for sample in train}
    eval_prompts = {sample["prompt"] for sample in eval_samples}

    assert len(train) == 168
    assert len(eval_samples) == 168
    assert train_prompts.isdisjoint(eval_prompts)
    assert all(sample["choices"][0] == sample["response"] for sample in [*train, *eval_samples])
    assert all(len(sample["choices"]) >= 3 for sample in [*train, *eval_samples])
    assert any("v65-train-v28" in sample["prompt"] for sample in train)
    assert any("v65-train-v43" in sample["prompt"] for sample in train)
    assert any("v65-train-project" in sample["prompt"] for sample in train)
    assert any(sample["response"].startswith("inspect_") and any(choice.startswith("{") for choice in sample["choices"][1:]) for sample in train)
    assert any("deploy_plan" in choice for sample in train for choice in sample["choices"][1:])


def test_qwen5b_weighted_v40_v43_project_eval_samples_preserve_prior_gates() -> None:
    samples = corpus.strict_qwen5b_weighted_v40_v43_project_eval_samples()
    tool_samples = [sample for sample in samples if "tool" in sample]
    action_samples = [sample for sample in samples if "tool" not in sample]
    report = corpus.validate_tool_samples(tool_samples)

    assert len(samples) == 224
    assert len(tool_samples) == 80
    assert len(action_samples) == 144
    assert report["ok"]
    assert set(report["tool_counts"]) == set(corpus.TOOL_SCHEMAS)
    assert all(count == 8 for count in report["tool_counts"].values())
    assert "v28 executable workflow" in samples[0]["prompt"]
    assert "v43 qualitative" in samples[2]["prompt"]
    assert "project-builder/" in samples[3]["prompt"] or "toolcall v44 project" in samples[3]["prompt"]
