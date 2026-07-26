from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


QWEN_LINEAR_WEIGHTS = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)

QWEN_ATTENTION_BIASES = (
    "self_attn.q_proj.bias",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.bias",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan a Qwen 1.5B-to-5B growth manifest")
    parser.add_argument("--seed-config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-hidden-size", type=int, default=1536)
    parser.add_argument("--target-intermediate-size", type=int, default=24576)
    parser.add_argument("--target-layers", type=int, default=40)
    parser.add_argument("--target-attention-heads", type=int, default=12)
    parser.add_argument("--target-kv-heads", type=int, default=2)
    parser.add_argument("--target-name", default="zipml-qwen2.5-coder-5b-preserve-attn-grown-from-1.5b")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    seed_config = load_json(args.seed_config)
    target_config = make_target_config(
        seed_config,
        hidden_size=args.target_hidden_size,
        intermediate_size=args.target_intermediate_size,
        layers=args.target_layers,
        attention_heads=args.target_attention_heads,
        kv_heads=args.target_kv_heads,
        target_name=args.target_name,
    )
    manifest = build_manifest(seed_config, target_config)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(
        json.dumps(target_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "growth_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.format == "json":
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(render_summary(manifest, args.out_dir))
    return 0


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_target_config(
    seed: dict[str, Any],
    *,
    hidden_size: int,
    intermediate_size: int,
    layers: int,
    attention_heads: int,
    kv_heads: int,
    target_name: str,
) -> dict[str, Any]:
    if seed.get("model_type") != "qwen2":
        raise ValueError("seed config must be a Qwen2-family config")
    if hidden_size % attention_heads != 0:
        raise ValueError("target hidden size must be divisible by attention heads")
    head_dim = hidden_size // attention_heads
    if head_dim != int(seed["hidden_size"]) // int(seed["num_attention_heads"]):
        raise ValueError("target keeps the seed head dimension for stable Qwen growth")
    if kv_heads > attention_heads:
        raise ValueError("target kv heads cannot exceed attention heads")
    if attention_heads % kv_heads != 0:
        raise ValueError("target attention heads must be divisible by kv heads")
    if hidden_size < int(seed["hidden_size"]):
        raise ValueError("target hidden size must not shrink the seed")
    if intermediate_size < int(seed["intermediate_size"]):
        raise ValueError("target intermediate size must not shrink the seed")
    if layers < int(seed["num_hidden_layers"]):
        raise ValueError("target layer count must not shrink the seed")

    target = dict(seed)
    target.update(
        {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": layers,
            "num_attention_heads": attention_heads,
            "num_key_value_heads": kv_heads,
            "max_window_layers": layers,
            "zipml_growth": {
                "target_name": target_name,
                "seed_hidden_size": int(seed["hidden_size"]),
                "seed_intermediate_size": int(seed["intermediate_size"]),
                "seed_num_hidden_layers": int(seed["num_hidden_layers"]),
                "seed_num_attention_heads": int(seed["num_attention_heads"]),
                "seed_num_key_value_heads": int(seed["num_key_value_heads"]),
                "strategy": "overlap_copy_plus_deterministic_new_capacity",
            },
        }
    )
    return target


def build_manifest(seed: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    seed_estimate = estimate_qwen_params(seed)
    target_estimate = estimate_qwen_params(target)
    mapping = tensor_mapping(seed, target)
    return {
        "schema": "zipml.qwen_growth_manifest.v1",
        "position": "1.5B seed to 5B-class grown student",
        "seed_config_full": seed,
        "target_config_full": target,
        "seed_config": growth_fields(seed),
        "target_config": growth_fields(target),
        "parameter_estimate": {
            "seed_total": seed_estimate,
            "target_total": target_estimate,
            "growth_multiple": target_estimate["total_parameters"]
            / seed_estimate["total_parameters"],
        },
        "initialization": {
            "copied_capacity": "overlapping rows/columns/layers are copied from seed tensors",
            "new_capacity": "new rows/columns/layers use deterministic initializer_range sampling",
            "adapter_policy": "do not carry old LoRA adapters across shape growth; distill behavior into the grown base first",
        },
        "tensor_mapping": mapping,
        "promotion_gate": {
            "baseline": "safe 1.5B SFT40 field-structured checkpoint",
            "requires": [
                "production_execution_gate_pass",
                "strict_json_boundary_non_regression",
                "json_validity_non_regression",
                "tool_schema_non_regression",
                "tool_name_non_regression",
                "argument_match_non_regression",
                "prompt_echo_non_regression",
            ],
        },
    }


def growth_fields(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "model_type",
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
        "rope_theta",
        "tie_word_embeddings",
        "torch_dtype",
    )
    return {key: config[key] for key in keys if key in config}


def estimate_qwen_params(config: dict[str, Any]) -> dict[str, int]:
    vocab = int(config["vocab_size"])
    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    layers = int(config["num_hidden_layers"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = hidden // heads
    kv_hidden = kv_heads * head_dim

    embedding = vocab * hidden
    lm_head = 0 if bool(config.get("tie_word_embeddings", False)) else vocab * hidden
    attention_per_layer = hidden * hidden * 2 + hidden * kv_hidden * 2
    attention_biases_per_layer = hidden + kv_hidden * 2
    mlp_per_layer = hidden * intermediate * 3
    norms = layers * hidden * 2 + hidden
    transformer = layers * (attention_per_layer + attention_biases_per_layer + mlp_per_layer) + norms
    total = embedding + lm_head + transformer
    return {
        "embedding_parameters": embedding,
        "lm_head_parameters": lm_head,
        "attention_parameters": layers * (attention_per_layer + attention_biases_per_layer),
        "mlp_parameters": layers * mlp_per_layer,
        "norm_parameters": norms,
        "transformer_parameters": transformer,
        "total_parameters": total,
    }


def tensor_mapping(seed: dict[str, Any], target: dict[str, Any]) -> list[dict[str, Any]]:
    seed_layers = int(seed["num_hidden_layers"])
    target_layers = int(target["num_hidden_layers"])
    mapping: list[dict[str, Any]] = [
        row("model.embed_tokens.weight", [int(seed["vocab_size"]), int(seed["hidden_size"])], [int(target["vocab_size"]), int(target["hidden_size"])]),
        row("model.norm.weight", [int(seed["hidden_size"])], [int(target["hidden_size"])]),
    ]
    if not bool(target.get("tie_word_embeddings", False)):
        mapping.append(row("lm_head.weight", [int(seed["vocab_size"]), int(seed["hidden_size"])], [int(target["vocab_size"]), int(target["hidden_size"])]))
    for layer in range(target_layers):
        source_layer = layer if layer < seed_layers else layer % seed_layers
        layer_prefix = f"model.layers.{layer}"
        source_prefix = f"model.layers.{source_layer}"
        for suffix in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            mapping.append(row(f"{layer_prefix}.{suffix}", [int(seed["hidden_size"])], [int(target["hidden_size"])], source=f"{source_prefix}.{suffix}"))
        for suffix in QWEN_LINEAR_WEIGHTS:
            mapping.append(linear_row(seed, target, layer_prefix, source_prefix, suffix))
        for suffix in QWEN_ATTENTION_BIASES:
            mapping.append(bias_row(seed, target, layer_prefix, source_prefix, suffix))
    return mapping


def linear_row(
    seed: dict[str, Any],
    target: dict[str, Any],
    layer_prefix: str,
    source_prefix: str,
    suffix: str,
) -> dict[str, Any]:
    seed_hidden = int(seed["hidden_size"])
    target_hidden = int(target["hidden_size"])
    seed_intermediate = int(seed["intermediate_size"])
    target_intermediate = int(target["intermediate_size"])
    seed_kv = int(seed["num_key_value_heads"]) * seed_hidden // int(seed["num_attention_heads"])
    target_kv = int(target["num_key_value_heads"]) * target_hidden // int(target["num_attention_heads"])
    shapes = {
        "self_attn.q_proj.weight": ([seed_hidden, seed_hidden], [target_hidden, target_hidden]),
        "self_attn.k_proj.weight": ([seed_kv, seed_hidden], [target_kv, target_hidden]),
        "self_attn.v_proj.weight": ([seed_kv, seed_hidden], [target_kv, target_hidden]),
        "self_attn.o_proj.weight": ([seed_hidden, seed_hidden], [target_hidden, target_hidden]),
        "mlp.gate_proj.weight": ([seed_intermediate, seed_hidden], [target_intermediate, target_hidden]),
        "mlp.up_proj.weight": ([seed_intermediate, seed_hidden], [target_intermediate, target_hidden]),
        "mlp.down_proj.weight": ([seed_hidden, seed_intermediate], [target_hidden, target_intermediate]),
    }
    seed_shape, target_shape = shapes[suffix]
    return row(f"{layer_prefix}.{suffix}", seed_shape, target_shape, source=f"{source_prefix}.{suffix}")


def bias_row(
    seed: dict[str, Any],
    target: dict[str, Any],
    layer_prefix: str,
    source_prefix: str,
    suffix: str,
) -> dict[str, Any]:
    seed_hidden = int(seed["hidden_size"])
    target_hidden = int(target["hidden_size"])
    seed_kv = int(seed["num_key_value_heads"]) * seed_hidden // int(seed["num_attention_heads"])
    target_kv = int(target["num_key_value_heads"]) * target_hidden // int(target["num_attention_heads"])
    shapes = {
        "self_attn.q_proj.bias": ([seed_hidden], [target_hidden]),
        "self_attn.k_proj.bias": ([seed_kv], [target_kv]),
        "self_attn.v_proj.bias": ([seed_kv], [target_kv]),
    }
    seed_shape, target_shape = shapes[suffix]
    return row(f"{layer_prefix}.{suffix}", seed_shape, target_shape, source=f"{source_prefix}.{suffix}")


def row(
    name: str,
    seed_shape: list[int],
    target_shape: list[int],
    *,
    source: str | None = None,
) -> dict[str, Any]:
    copied = [min(seed_dim, target_dim) for seed_dim, target_dim in zip(seed_shape, target_shape)]
    return {
        "target": name,
        "source": source or name,
        "seed_shape": seed_shape,
        "target_shape": target_shape,
        "overlap_copy_shape": copied,
        "new_capacity": target_shape != copied,
    }


def render_summary(manifest: dict[str, Any], out_dir: Path) -> str:
    estimate = manifest["parameter_estimate"]
    seed = estimate["seed_total"]["total_parameters"]
    target = estimate["target_total"]["total_parameters"]
    return "\n".join(
        [
            "Qwen growth plan written",
            f"out_dir: {out_dir}",
            f"seed params: {seed:,}",
            f"target params: {target:,}",
            f"growth multiple: {estimate['growth_multiple']:.2f}x",
            "artifacts: config.json, growth_manifest.json",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
