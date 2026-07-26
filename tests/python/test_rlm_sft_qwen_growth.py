from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[2] / "gyms" / "rlm_sft" / "plan_qwen_growth.py"
spec = importlib.util.spec_from_file_location("plan_qwen_growth", MODULE_PATH)
assert spec is not None and spec.loader is not None
growth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(growth)


SEED = {
    "model_type": "qwen2",
    "vocab_size": 151936,
    "hidden_size": 1536,
    "intermediate_size": 8960,
    "num_hidden_layers": 28,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}


def test_growth_shape_can_expand_width_and_depth() -> None:
    target = growth.make_target_config(
        SEED,
        hidden_size=2816,
        intermediate_size=15360,
        layers=32,
        attention_heads=22,
        kv_heads=11,
        target_name="test-5b",
    )
    manifest = growth.build_manifest(SEED, target)
    params = manifest["parameter_estimate"]

    assert params["target_total"]["total_parameters"] > 5_000_000_000
    assert params["growth_multiple"] > 3.0
    assert target["hidden_size"] > SEED["hidden_size"]
    assert target["num_hidden_layers"] > SEED["num_hidden_layers"]


def test_default_growth_shape_preserves_attention_geometry() -> None:
    target = growth.make_target_config(
        SEED,
        hidden_size=1536,
        intermediate_size=24576,
        layers=40,
        attention_heads=12,
        kv_heads=2,
        target_name="test-5b-preserve-attn",
    )
    manifest = growth.build_manifest(SEED, target)
    params = manifest["parameter_estimate"]

    assert params["target_total"]["total_parameters"] > 4_900_000_000
    assert target["hidden_size"] == SEED["hidden_size"]
    assert target["num_attention_heads"] == SEED["num_attention_heads"]
    assert target["num_key_value_heads"] == SEED["num_key_value_heads"]
    assert target["intermediate_size"] > SEED["intermediate_size"]
    assert target["num_hidden_layers"] > SEED["num_hidden_layers"]


def test_growth_manifest_tracks_new_capacity_and_layer_reuse() -> None:
    target = growth.make_target_config(
        SEED,
        hidden_size=2816,
        intermediate_size=15360,
        layers=32,
        attention_heads=22,
        kv_heads=11,
        target_name="test-5b",
    )
    manifest = growth.build_manifest(SEED, target)
    mapping = manifest["tensor_mapping"]

    assert any(row["target"] == "model.layers.31.self_attn.q_proj.weight" for row in mapping)
    layer_31 = next(row for row in mapping if row["target"] == "model.layers.31.self_attn.q_proj.weight")
    assert layer_31["source"] == "model.layers.3.self_attn.q_proj.weight"
    assert layer_31["new_capacity"] is True


def test_growth_manifest_includes_qwen_attention_biases() -> None:
    target = growth.make_target_config(
        SEED,
        hidden_size=2816,
        intermediate_size=15360,
        layers=32,
        attention_heads=22,
        kv_heads=11,
        target_name="test-5b",
    )
    manifest = growth.build_manifest(SEED, target)
    mapping = {row["target"]: row for row in manifest["tensor_mapping"]}

    assert "model.layers.0.self_attn.q_proj.bias" in mapping
    assert mapping["model.layers.0.self_attn.q_proj.bias"]["target_shape"] == [2816]
    assert mapping["model.layers.0.self_attn.k_proj.bias"]["target_shape"] == [1408]
