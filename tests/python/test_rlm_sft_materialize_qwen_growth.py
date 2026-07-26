from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[2] / "gyms" / "rlm_sft" / "materialize_qwen_growth.py"
spec = importlib.util.spec_from_file_location("materialize_qwen_growth", MODULE_PATH)
assert spec is not None and spec.loader is not None
materialize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(materialize)


def test_materialization_plan_shards_by_target_bytes() -> None:
    manifest = {
        "tensor_mapping": [
            {"target": "a", "target_shape": [4, 4]},
            {"target": "b", "target_shape": [4, 4]},
            {"target": "c", "target_shape": [2, 2]},
        ]
    }

    plan = materialize.materialization_plan(manifest, max_shard_bytes=40)

    assert plan["planned_tensors"] == 3
    assert plan["planned_total_size"] == 72
    assert len(plan["shards"]) == 2


def test_stable_seed_is_deterministic_per_tensor_name() -> None:
    assert materialize.stable_seed("model.layers.0.mlp.up_proj.weight") == materialize.stable_seed(
        "model.layers.0.mlp.up_proj.weight"
    )
    assert materialize.stable_seed("model.layers.0.mlp.up_proj.weight") != materialize.stable_seed(
        "model.layers.1.mlp.up_proj.weight"
    )


def test_extra_layer_detection_uses_source_layer_mismatch() -> None:
    assert materialize.is_extra_transformer_layer(
        {
            "target": "model.layers.31.self_attn.q_proj.weight",
            "source": "model.layers.3.self_attn.q_proj.weight",
        }
    )
    assert not materialize.is_extra_transformer_layer(
        {
            "target": "model.layers.3.self_attn.q_proj.weight",
            "source": "model.layers.3.self_attn.q_proj.weight",
        }
    )


def test_copy_hf_sidecars_preserves_snapshot_names() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        seed = tmp_path / "snapshot"
        out = tmp_path / "out"
        seed.mkdir()
        out.mkdir()
        (seed / "config.json").write_text("{}", encoding="utf-8")
        (seed / "model.safetensors").write_text("weights", encoding="utf-8")
        (seed / "tokenizer.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

        materialize.copy_hf_sidecars(seed, out)

        assert (out / "tokenizer.json").exists()
        assert not (out / "model.safetensors").exists()
        assert not (out / "config.json").exists()
