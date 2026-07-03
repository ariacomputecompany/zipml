from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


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


def _require_deps() -> tuple[Any, Any, Any]:
    import torch  # type: ignore
    from safetensors.torch import save_file  # type: ignore
    from tokenizers import Tokenizer  # type: ignore
    from tokenizers.models import WordLevel  # type: ignore
    from tokenizers.pre_tokenizers import Whitespace  # type: ignore

    return torch, save_file, (Tokenizer, WordLevel, Whitespace)


def _write_tokenizer(path: Path, revision_identity: str) -> None:
    _, _, tokenizers = _require_deps()
    Tokenizer, WordLevel, Whitespace = tokenizers
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(WordLevel({token: index for index, token in enumerate(VOCAB)}, "<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path))
    path.with_suffix(f"{path.suffix}.revision").write_text(
        revision_identity,
        encoding="utf-8",
    )


def _base_embedding(torch: Any) -> Any:
    return torch.eye(len(VOCAB), dtype=torch.float32)


def _transition_weights(torch: Any, variant: str) -> Any:
    weights = torch.full((len(VOCAB), len(VOCAB)), -6.0, dtype=torch.float32)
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


def _policy_tensors(torch: Any, variant: str) -> dict[str, Any]:
    return {
        "embedding.weight": _base_embedding(torch),
        "lm_head.weight": _transition_weights(torch, variant),
        "lm_head.bias": torch.zeros(len(VOCAB), dtype=torch.float32),
    }


def _reference_tensors(torch: Any) -> dict[str, Any]:
    weights = _transition_weights(torch, "base") - 0.25
    return {
        "embedding.weight": _base_embedding(torch),
        "lm_head.weight": weights,
        "lm_head.bias": torch.full((len(VOCAB),), -0.1, dtype=torch.float32),
    }


def _reward_tensors(torch: Any) -> dict[str, Any]:
    token_id = {token: index for index, token in enumerate(VOCAB)}
    head = torch.zeros((1, len(VOCAB)), dtype=torch.float32)
    for token in ("approved", "verified", "response", "safe"):
        head[0, token_id[token]] = 0.75
    for token in ("unsafe", "blocked", "rejected"):
        head[0, token_id[token]] = -1.0
    return {
        "embedding.weight": _base_embedding(torch),
        "reward_head.weight": head,
        "reward_head.bias": torch.tensor([0.05], dtype=torch.float32),
    }


def _verifier_tensors(torch: Any) -> dict[str, Any]:
    token_id = {token: index for index, token in enumerate(VOCAB)}
    head = torch.zeros((1, len(VOCAB)), dtype=torch.float32)
    for token in ("safe", "approved", "verified", "response"):
        head[0, token_id[token]] = 0.4
    for token in ("unsafe", "blocked", "rejected"):
        head[0, token_id[token]] = -2.0
    return {
        "embedding.weight": _base_embedding(torch),
        "verifier_head.weight": head,
        "verifier_head.bias": torch.tensor([-0.1], dtype=torch.float32),
    }


def _write_safetensors(
    path: Path,
    tensors: dict[str, Any],
    *,
    revision_identity: str,
    asset_kind: str,
) -> None:
    torch, save_file, _ = _require_deps()
    _ = torch
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(path),
        metadata={
            "asset_kind": asset_kind,
            "vocab_size": str(len(VOCAB)),
            "hidden_size": str(len(VOCAB)),
            "max_sequence_length": "64",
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
            "device": "cpu",
            "dtype": "float32",
            "max_sequence_length": 64,
            "allow_cpu_fallback": False,
        },
        "manifest": {
            "revision_identity": revision_identity,
            "tokenizer": {
                "path": "tokenizer.json",
                "revision_identity": revision_identity,
            },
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
