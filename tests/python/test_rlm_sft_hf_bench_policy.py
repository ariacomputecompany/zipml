from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


torch_worker = types.ModuleType("torch_worker")
training_plan = types.ModuleType("torch_worker.training_plan")
training_plan.next_training_window_steps = lambda *_args, **_kwargs: 1
training_plan.should_snapshot = lambda *_args, **_kwargs: False
training_plan.target_steps = lambda **_kwargs: 0
vendored = types.ModuleType("torch_worker.vendored_pytorch")
vendored.activate_vendored_pytorch = lambda: None
worker = types.ModuleType("torch_worker.worker")
worker.TrainerWorkerRuntime = object
worker.WorkerPaths = object
sys.modules.setdefault("torch_worker", torch_worker)
sys.modules.setdefault("torch_worker.training_plan", training_plan)
sys.modules.setdefault("torch_worker.vendored_pytorch", vendored)
sys.modules.setdefault("torch_worker.worker", worker)


MODULE_PATH = Path(__file__).resolve().parents[2] / "gyms" / "rlm_sft" / "hf_bench.py"
spec = importlib.util.spec_from_file_location("rlm_sft_hf_bench", MODULE_PATH)
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def metrics(**overrides: float) -> dict[str, float]:
    base = {
        "mean_loss": 5.0,
        "perplexity": 150.0,
        "token_accuracy": 0.40,
        "exact_match_rate": 0.0,
        "mean_token_f1": 0.10,
        "strict_json_boundary_rate": 1.0,
        "json_valid_rate": 0.90,
        "tool_schema_valid_rate": 0.10,
        "raw_tool_name_match_rate": 0.30,
        "tool_name_match_rate": 0.10,
        "argument_match_rate": 0.0,
        "mean_prompt_echo_overlap": 0.08,
    }
    base.update(overrides)
    return base


def snapshot(step: int, **overrides: float) -> dict[str, object]:
    return {"optimizer_step": step, "metrics": metrics(**overrides)}


def test_tool_safe_selection_rejects_prompt_echo_regression() -> None:
    selection = bench.select_checkpoints(
        [
            snapshot(40),
            snapshot(50, mean_token_f1=0.12, mean_prompt_echo_overlap=0.13),
        ]
    )

    assert selection["best_tool_safe"]["optimizer_step"] == 40
    assert selection["best_tool_safe_unconstrained"]["optimizer_step"] == 50
    assert selection["monotonic_policy"]["promotable_snapshots"] == 1


def test_tool_safe_selection_allows_clean_argument_gain() -> None:
    selection = bench.select_checkpoints(
        [
            snapshot(40),
            snapshot(
                60,
                argument_match_rate=0.20,
                mean_token_f1=0.13,
                mean_prompt_echo_overlap=0.07,
            ),
        ]
    )

    assert selection["best_tool_safe"]["optimizer_step"] == 60
    assert selection["monotonic_policy"]["promotable_snapshots"] == 2


def test_summarize_eval_includes_generation_text_diagnostics() -> None:
    summary = bench.summarize_eval(
        {
            "mean_loss": 1.0,
            "perplexity": 2.0,
            "token_accuracy": 0.5,
            "generations": [
                {"expected": "inspect patch test", "generated": "inspect patch test extra"},
                {"expected": "verify", "generated": "do not write do not write do not write do not write"},
            ],
        }
    )

    assert summary["mean_generated_word_count"] == 8.0
    assert summary["max_generated_word_count"] == 12.0
    assert summary["answer_overrun_rate"] == 0.5
    assert summary["repeat_collapse_rate"] == 0.5


def test_repeat_collapse_detects_numeric_and_step_stem_loops() -> None:
    assert bench.has_repeat_collapse("100000000000000000000000000000") is True
    assert (
        bench.has_repeat_collapse(
            "inspect_dirty_state 1: inspect_dirty_state: inspect_dirty_state: "
            "inspect_dirty_state: inspect_dirty_state: inspect_dirty_state: "
            "inspect_dirty_state: inspect_dirty_state:"
        )
        is True
    )
