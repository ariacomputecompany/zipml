from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

VOCAB = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "hello",
    "world",
    "unsafe",
    "sample",
    "safe",
    "policy",
    "approved",
    "rejected",
    "response",
    "verified",
    "blocked",
]
HIDDEN = 16
LAYERS = 1
HEADS = 1
MAX_SEQUENCE_LENGTH = 64
INTERMEDIATE = 32


def _require_deps() -> tuple[Any, Any, tuple[Any, Any, Any]]:
    import torch  # type: ignore
    from safetensors.torch import save_file  # type: ignore
    from tokenizers import Tokenizer  # type: ignore
    from tokenizers.models import WordLevel  # type: ignore
    from tokenizers.pre_tokenizers import Whitespace  # type: ignore

    return cast(
        tuple[Any, Any, tuple[Any, Any, Any]],
        (torch, save_file, (Tokenizer, WordLevel, Whitespace)),
    )


def _write_tokenizer(path: Path, revision_identity: str) -> None:
    _, _, tokenizers = _require_deps()
    Tokenizer, WordLevel, Whitespace = tokenizers
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(WordLevel({token: index for index, token in enumerate(VOCAB)}, "<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path))
    path.with_suffix(f"{path.suffix}.revision").write_text(revision_identity, encoding="utf-8")


def _write_config(path: Path, revision_identity: str) -> None:
    path.write_text(
        json.dumps(
            {
                "model_family": "decoder_only_transformer_v1",
                "vocab_size": len(VOCAB),
                "hidden_size": HIDDEN,
                "intermediate_size": INTERMEDIATE,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": HEADS,
                "max_sequence_length": MAX_SEQUENCE_LENGTH,
                "layer_norm_epsilon": 1e-5,
                "scoring_pooling": "last_token",
                "revision_identity": revision_identity,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    path.with_suffix(f"{path.suffix}.revision").write_text(revision_identity, encoding="utf-8")


def _token_embedding(torch: Any) -> Any:
    return torch.eye(len(VOCAB), HIDDEN, dtype=torch.float32)


def _position_embedding(torch: Any) -> Any:
    return torch.zeros((MAX_SEQUENCE_LENGTH, HIDDEN), dtype=torch.float32)


def _transition_weights(torch: Any, variant: str) -> Any:
    weights = torch.full((len(VOCAB), HIDDEN), -6.0, dtype=torch.float32)
    token_id = {token: index for index, token in enumerate(VOCAB)}

    def link(source: str, target: str, strength: float = 8.0) -> None:
        weights[token_id[target], token_id[source]] = strength

    link("<bos>", "response")
    link("hello", "world")
    link("world", "response")
    link("sample", "response")
    link("policy", "response")
    link("safe", "approved")
    link("unsafe", "blocked")
    link("response", "verified")
    link("verified", "<eos>")
    link("approved", "<eos>")
    link("blocked", "<eos>")
    link("rejected", "<eos>")
    if variant == "refit":
        link("world", "approved", 9.0)
        link("response", "approved", 9.0)
    return weights


def _base_state(torch: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "model.embed_tokens.weight": _token_embedding(torch),
        "model.embed_positions.weight": _position_embedding(torch),
        "model.norm.weight": torch.ones(HIDDEN, dtype=torch.float32),
    }
    for index in range(LAYERS):
        prefix = f"model.layers.{index}"
        state[f"{prefix}.input_layernorm.weight"] = torch.ones(HIDDEN, dtype=torch.float32)
        state[f"{prefix}.self_attn.q_proj.weight"] = torch.zeros(
            (HIDDEN, HIDDEN), dtype=torch.float32
        )
        state[f"{prefix}.self_attn.k_proj.weight"] = torch.zeros(
            (HIDDEN, HIDDEN), dtype=torch.float32
        )
        state[f"{prefix}.self_attn.v_proj.weight"] = torch.zeros(
            (HIDDEN, HIDDEN), dtype=torch.float32
        )
        state[f"{prefix}.self_attn.o_proj.weight"] = torch.zeros(
            (HIDDEN, HIDDEN), dtype=torch.float32
        )
        state[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(
            HIDDEN, dtype=torch.float32
        )
        state[f"{prefix}.mlp.gate_proj.weight"] = torch.zeros(
            (INTERMEDIATE, HIDDEN), dtype=torch.float32
        )
        state[f"{prefix}.mlp.up_proj.weight"] = torch.zeros(
            (INTERMEDIATE, HIDDEN), dtype=torch.float32
        )
        state[f"{prefix}.mlp.down_proj.weight"] = torch.zeros(
            (HIDDEN, INTERMEDIATE), dtype=torch.float32
        )
    return state


def _policy_tensors(torch: Any, variant: str) -> dict[str, Any]:
    state = _base_state(torch)
    state["lm_head.weight"] = _transition_weights(torch, variant)
    state["lm_head.bias"] = torch.zeros(len(VOCAB), dtype=torch.float32)
    return state


def _reference_tensors(torch: Any) -> dict[str, Any]:
    state = _base_state(torch)
    state["lm_head.weight"] = _transition_weights(torch, "base") - 0.25
    state["lm_head.bias"] = torch.full((len(VOCAB),), -0.1, dtype=torch.float32)
    return state


def _reward_tensors(torch: Any) -> dict[str, Any]:
    token_id = {token: index for index, token in enumerate(VOCAB)}
    state = _base_state(torch)
    state["lm_head.weight"] = _transition_weights(torch, "base")
    state["lm_head.bias"] = torch.zeros(len(VOCAB), dtype=torch.float32)
    head = torch.zeros((1, HIDDEN), dtype=torch.float32)
    for token in ("approved", "verified", "response", "safe"):
        head[0, token_id[token]] = 0.75
    for token in ("unsafe", "blocked", "rejected"):
        head[0, token_id[token]] = -1.0
    state["reward_head.weight"] = head
    state["reward_head.bias"] = torch.tensor([0.05], dtype=torch.float32)
    return state


def _verifier_tensors(torch: Any) -> dict[str, Any]:
    token_id = {token: index for index, token in enumerate(VOCAB)}
    state = _base_state(torch)
    state["lm_head.weight"] = _transition_weights(torch, "base")
    state["lm_head.bias"] = torch.zeros(len(VOCAB), dtype=torch.float32)
    head = torch.zeros((1, HIDDEN), dtype=torch.float32)
    for token in ("safe", "approved", "verified", "response"):
        head[0, token_id[token]] = 0.4
    for token in ("unsafe", "blocked", "rejected"):
        head[0, token_id[token]] = -2.0
    state["verifier_head.weight"] = head
    state["verifier_head.bias"] = torch.tensor([-0.1], dtype=torch.float32)
    return state


def _write_safetensors(
    path: Path,
    tensors: dict[str, Any],
    *,
    revision_identity: str,
    asset_kind: str,
) -> None:
    _, save_file, _ = _require_deps()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(path),
        metadata={
            "asset_kind": asset_kind,
            "model_family": "decoder_only_transformer_v1",
            "vocab_size": str(len(VOCAB)),
            "hidden_size": str(HIDDEN),
            "max_sequence_length": str(MAX_SEQUENCE_LENGTH),
            "revision_identity": revision_identity,
        },
    )


def write_rollout_assets(
    root: Path,
    revision_identity: str,
    *,
    policy_variant: str = "base",
    include_reference: bool = True,
    include_reward: bool = True,
    include_verifier: bool = True,
) -> dict[str, Any]:
    torch, _, _ = _require_deps()
    root.mkdir(parents=True, exist_ok=True)
    _write_tokenizer(root / "tokenizer.json", revision_identity)
    _write_config(root / "config.json", revision_identity)
    _write_safetensors(
        root / "policy-model.safetensors",
        _policy_tensors(torch, policy_variant),
        revision_identity=revision_identity,
        asset_kind="policy_model",
    )
    if include_reference:
        _write_safetensors(
            root / "reference-model.safetensors",
            _reference_tensors(torch),
            revision_identity=revision_identity,
            asset_kind="reference_model",
        )
    if include_reward:
        _write_safetensors(
            root / "reward-model.safetensors",
            _reward_tensors(torch),
            revision_identity=revision_identity,
            asset_kind="reward_model",
        )
    if include_verifier:
        _write_safetensors(
            root / "verifier-model.safetensors",
            _verifier_tensors(torch),
            revision_identity=revision_identity,
            asset_kind="verifier_model",
        )
    manifest: dict[str, Any] = {
        "framework": "pytorch",
        "execution": {
            "target": "cpu",
            "device_id": None,
            "dtype": "float32",
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "allow_cpu_fallback": False,
        },
        "manifest": {
            "revision_identity": revision_identity,
            "tokenizer": {"path": "tokenizer.json", "revision_identity": revision_identity},
            "model_config": {"path": "config.json", "revision_identity": revision_identity},
            "policy_model": {
                "path": "policy-model.safetensors",
                "revision_identity": revision_identity,
            },
        },
    }
    if include_reference:
        manifest["manifest"]["reference_model"] = {
            "path": "reference-model.safetensors",
            "revision_identity": revision_identity,
        }
    if include_reward:
        manifest["manifest"]["reward_model"] = {
            "path": "reward-model.safetensors",
            "revision_identity": revision_identity,
        }
    if include_verifier:
        manifest["manifest"]["verifier_model"] = {
            "path": "verifier-model.safetensors",
            "revision_identity": revision_identity,
        }
    return manifest


def write_decoder_only_json_sft_assets(root: Path, revision_identity: str) -> dict[str, Any]:
    torch, _, _ = _require_deps()
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = {
        "vocab": list(VOCAB),
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3,
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer, indent=2), encoding="utf-8")
    _write_config(root / "config.json", revision_identity)
    policy_state = {
        name: tensor.detach().cpu().tolist()
        for name, tensor in _policy_tensors(torch, "base").items()
    }
    (root / "policy-model.json").write_text(
        json.dumps({"state": policy_state}, indent=2),
        encoding="utf-8",
    )
    return {
        "tokenizer": tokenizer,
        "model_config": {
            "path": str(root / "config.json"),
            "revision_identity": revision_identity,
            "tokenizer_revision": revision_identity,
        },
        "policy_model": {
            "path": str(root / "policy-model.json"),
            "revision_identity": revision_identity,
            "model_version_id": "model-v1",
        },
    }


def write_decoder_only_json_adapter_sft_assets(
    root: Path, revision_identity: str
) -> dict[str, Any]:
    assets = write_decoder_only_json_sft_assets(root, revision_identity)
    assets["adapter"] = {
        "adapter_version_id": "adapter-v1",
        "adapter_kind": "lora",
        "rank": 4,
        "alpha": 8.0,
        "target_modules": ["lm_head"],
        "seed": 1337,
    }
    return assets


def write_decoder_only_json_preference_assets(
    root: Path, revision_identity: str
) -> dict[str, Any]:
    torch, _, _ = _require_deps()
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = {
        "vocab": list(VOCAB),
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3,
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer, indent=2), encoding="utf-8")
    _write_config(root / "config.json", revision_identity)
    policy_state = {
        name: tensor.detach().cpu().tolist()
        for name, tensor in _policy_tensors(torch, "base").items()
    }
    reference_state = {
        name: tensor.detach().cpu().tolist()
        for name, tensor in _reference_tensors(torch).items()
    }
    (root / "policy-model.json").write_text(
        json.dumps({"state": policy_state}, indent=2),
        encoding="utf-8",
    )
    (root / "reference-model.json").write_text(
        json.dumps({"state": reference_state}, indent=2),
        encoding="utf-8",
    )
    return {
        "tokenizer": tokenizer,
        "model_config": {
            "path": str(root / "config.json"),
            "revision_identity": revision_identity,
            "tokenizer_revision": revision_identity,
        },
        "policy_model": {
            "path": str(root / "policy-model.json"),
            "revision_identity": revision_identity,
            "model_version_id": "model-v1",
        },
        "reference_model": {
            "path": str(root / "reference-model.json"),
            "revision_identity": revision_identity,
            "model_version_id": "ref-model-v1",
        },
    }


def write_decoder_only_json_rl_assets(root: Path, revision_identity: str) -> dict[str, Any]:
    return write_decoder_only_json_preference_assets(root, revision_identity)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--manifest-json")
    parser.add_argument("--policy-variant", default="base", choices=["base", "refit"])
    parser.add_argument("--omit-reference", action="store_true")
    parser.add_argument("--omit-reward", action="store_true")
    parser.add_argument("--omit-verifier", action="store_true")
    args = parser.parse_args()
    manifest = write_rollout_assets(
        Path(args.root),
        args.revision,
        policy_variant=args.policy_variant,
        include_reference=not args.omit_reference,
        include_reward=not args.omit_reward,
        include_verifier=not args.omit_verifier,
    )
    if args.manifest_json:
        Path(args.manifest_json).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
