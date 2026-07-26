from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


torch_worker = types.ModuleType("torch_worker")
common = types.ModuleType("torch_worker.common")
common.require_torch = lambda: None
training_plan = types.ModuleType("torch_worker.training_plan")
training_plan.should_checkpoint_update = lambda update, every, total: False
training_plan.should_snapshot_update = lambda update, every, total: False
vendored = types.ModuleType("torch_worker.vendored_pytorch")
vendored.activate_vendored_pytorch = lambda: None
worker = types.ModuleType("torch_worker.worker")
worker.TrainerWorkerRuntime = object
worker.WorkerPaths = object
sys.modules.setdefault("torch_worker", torch_worker)
sys.modules.setdefault("torch_worker.common", common)
sys.modules.setdefault("torch_worker.training_plan", training_plan)
sys.modules.setdefault("torch_worker.vendored_pytorch", vendored)
sys.modules.setdefault("torch_worker.worker", worker)


MODULE_PATH = Path(__file__).resolve().parents[2] / "gyms" / "rlm_rl" / "hf_bench.py"
spec = importlib.util.spec_from_file_location("rlm_hf_bench", MODULE_PATH)
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def tool_response(tool: str, arguments: dict[str, object]) -> str:
    return bench.tool_response(tool, arguments)


def test_quality_reward_makes_wrong_tool_a_hard_negative() -> None:
    expected = tool_response("read_file", {"path": "/rlm/repos/project/src/main.rs"})
    generated = tool_response("repo_index", {"repo": "project"})

    score = bench.score_generation("read exact file", expected, generated)

    assert score["tool_schema_valid"] is True
    assert score["tool_name_match"] is False
    assert bench.quality_reward(score, execution_reward_coef=0.25) == -0.90


def test_tool_response_is_tool_first_for_generation_prefix() -> None:
    response = tool_response("read_file", {"path": "/rlm/repos/project/src/main.rs"})

    assert response.startswith('{"tool": "read_file",')
    assert bench.tool_json_generation_prefix(response) == '{"tool": "'


def test_raw_tool_name_match_survives_incomplete_schema() -> None:
    expected = tool_response("read_file", {"path": "/rlm/repos/project/src/main.rs"})
    generated = '{"tool": "read_file"}'

    score = bench.score_generation("read exact file", expected, generated)

    assert score["raw_tool_name_match"] is True
    assert score["tool_schema_valid"] is False
    assert score["tool_name_match"] is False


def test_parse_leading_json_object_accepts_trailing_text() -> None:
    parsed = bench.parse_leading_json_object('{"path": "/rlm/repos/project/src/main.rs"} trailing')

    assert parsed == {"path": "/rlm/repos/project/src/main.rs"}


def test_quality_reward_keeps_wrong_arguments_below_positive_credit() -> None:
    expected = tool_response(
        "deploy_plan",
        {
            "service": "zipml-trainer",
            "steps": ["py_compile", "canary"],
            "rollback": ["restore_previous"],
        },
    )
    generated = tool_response(
        "deploy_plan",
        {
            "service": "zipml-trainer",
            "steps": ["backup", "dry_run"],
            "rollback": ["restore_previous"],
        },
    )

    score = bench.score_generation("deploy safely", expected, generated)
    reward = bench.quality_reward(score, execution_reward_coef=0.25)

    assert score["tool_name_match"] is True
    assert score["arguments_match"] is False
    assert reward <= 0.0


def test_policy_generation_sampler_balances_tool_types_before_remainder() -> None:
    tasks = [
        {"target": tool_response("read_file", {"path": "/rlm/repos/project/src/main.rs"})},
        {"target": tool_response("repo_index", {"repo": "project"})},
        {"target": tool_response("deploy_plan", {"service": "svc", "steps": ["test"], "rollback": ["restore"]})},
        {"target": "inspect patch verify"},
    ]

    selected = bench.select_policy_generation_task_indexes(tasks, limit=3, seed=7)
    selected_tools = {
        bench.parse_json_object(tasks[index]["target"])["tool"]
        for index in selected
        if bench.parse_json_object(tasks[index]["target"])
    }

    assert len(selected) == 3
    assert selected_tools == {"read_file", "repo_index", "deploy_plan"}


def test_tool_router_eval_scores_tool_choice_before_schema(monkeypatch=None) -> None:
    expected = tool_response("repo_index", {"repo": "project"})
    samples = [{"prompt": "index project", "response": expected}]

    original = bench.response_logprobs

    def fake_response_logprobs(_runtime, _loaded, pairs):
        return [
            10.0 if completion == bench.tool_router_completion("repo_index") else 0.0
            for _prompt, completion in pairs
        ]

    bench.response_logprobs = fake_response_logprobs
    try:
        runtime = types.SimpleNamespace(
            rl=types.SimpleNamespace(loaded_hf_sessions={"session": object()})
        )
        result = bench.evaluate_tool_router(runtime, "session", samples)
    finally:
        bench.response_logprobs = original

    assert result["metrics"]["accuracy"] == 1.0
    assert result["routes"][0]["selected_tool"] == "repo_index"
    assert result["routes"][0]["expected_margin"] == 10.0


def test_production_gate_requires_tool_argument_parity_and_no_f1_regression() -> None:
    baseline = {
        "mean_token_f1": 0.70,
        "json_valid_rate": 1.0,
        "strict_json_boundary_rate": 1.0,
        "tool_schema_valid_rate": 1.0,
        "tool_name_match_rate": 1.0,
        "argument_match_rate": 0.60,
        "execution_valid_rate": 1.0,
    }
    trained = dict(baseline)
    trained["argument_match_rate"] = 0.49

    gate = bench.production_gate(baseline, trained)

    assert gate["passed"] is False
    assert gate["checks"]["argument_match_rate"] is False
