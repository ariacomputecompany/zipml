from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast


@dataclass(slots=True)
class DecoderOnlyTransformerConfig:
    model_family: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    max_sequence_length: int
    layer_norm_epsilon: float
    scoring_pooling: str = "last_token"

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_path(cls, path: Path) -> DecoderOnlyTransformerConfig:
        raw_payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError(f"decoder config at {path} must be a JSON object")
        payload = cast(dict[str, Any], raw_payload)
        model_family = str(payload.get("model_family") or "").strip()
        if model_family != "decoder_only_transformer_v1":
            raise ValueError(f"unsupported rollout model_family {model_family!r}")
        return cls(
            model_family=model_family,
            vocab_size=int(payload["vocab_size"]),
            hidden_size=int(payload["hidden_size"]),
            intermediate_size=int(payload["intermediate_size"]),
            num_hidden_layers=int(payload["num_hidden_layers"]),
            num_attention_heads=int(payload["num_attention_heads"]),
            max_sequence_length=int(payload["max_sequence_length"]),
            layer_norm_epsilon=float(payload.get("layer_norm_epsilon", 1e-5)),
            scoring_pooling=str(payload.get("scoring_pooling") or "last_token"),
        )


def _rms_norm(torch_module: Any, hidden: Any, weight: Any, eps: float) -> Any:
    variance = hidden.pow(2).mean(dim=-1, keepdim=True)
    normalized = hidden * torch_module.rsqrt(variance + eps)
    return normalized * weight


def _pool_hidden(config: DecoderOnlyTransformerConfig, hidden: Any) -> Any:
    if config.scoring_pooling == "mean":
        return hidden.mean(dim=0)
    if config.scoring_pooling != "last_token":
        raise ValueError(f"unsupported scoring_pooling {config.scoring_pooling!r}")
    return hidden[-1]


@dataclass(slots=True)
class _TransformerLayer:
    input_layernorm_weight: Any
    q_proj_weight: Any
    k_proj_weight: Any
    v_proj_weight: Any
    o_proj_weight: Any
    post_attention_layernorm_weight: Any
    gate_proj_weight: Any
    up_proj_weight: Any
    down_proj_weight: Any


@dataclass(slots=True)
class DecoderOnlyTransformerLayerCache:
    keys: Any
    values: Any


@dataclass(slots=True)
class DecoderOnlyTransformerKvCache:
    layers: list[DecoderOnlyTransformerLayerCache]
    sequence_length: int

    def tensors(self) -> list[Any]:
        tensors: list[Any] = []
        for layer in self.layers:
            tensors.append(layer.keys)
            tensors.append(layer.values)
        return tensors


class DecoderOnlyTransformerLm:
    def __init__(
        self,
        *,
        torch_module: Any,
        config: DecoderOnlyTransformerConfig,
        embed_tokens_weight: Any,
        embed_positions_weight: Any,
        layers: list[_TransformerLayer],
        final_norm_weight: Any,
        lm_head_weight: Any,
        lm_head_bias: Any | None,
    ) -> None:
        self.torch = torch_module
        self.config = config
        self.embed_tokens_weight = embed_tokens_weight
        self.embed_positions_weight = embed_positions_weight
        self.layers = layers
        self.final_norm_weight = final_norm_weight
        self.lm_head_weight = lm_head_weight
        self.lm_head_bias = lm_head_bias

    @classmethod
    def from_state(
        cls,
        *,
        torch_module: Any,
        config: DecoderOnlyTransformerConfig,
        state: dict[str, Any],
    ) -> DecoderOnlyTransformerLm:
        embed_tokens_weight = _require_tensor(state, "model.embed_tokens.weight")
        embed_positions_weight = _require_tensor(state, "model.embed_positions.weight")
        final_norm_weight = _require_tensor(state, "model.norm.weight")
        lm_head_weight = _require_tensor(state, "lm_head.weight")
        lm_head_bias = state.get("lm_head.bias")
        layers: list[_TransformerLayer] = []
        for index in range(config.num_hidden_layers):
            prefix = f"model.layers.{index}"
            layers.append(
                _TransformerLayer(
                    input_layernorm_weight=_require_tensor(
                        state, f"{prefix}.input_layernorm.weight"
                    ),
                    q_proj_weight=_require_tensor(state, f"{prefix}.self_attn.q_proj.weight"),
                    k_proj_weight=_require_tensor(state, f"{prefix}.self_attn.k_proj.weight"),
                    v_proj_weight=_require_tensor(state, f"{prefix}.self_attn.v_proj.weight"),
                    o_proj_weight=_require_tensor(state, f"{prefix}.self_attn.o_proj.weight"),
                    post_attention_layernorm_weight=_require_tensor(
                        state, f"{prefix}.post_attention_layernorm.weight"
                    ),
                    gate_proj_weight=_require_tensor(state, f"{prefix}.mlp.gate_proj.weight"),
                    up_proj_weight=_require_tensor(state, f"{prefix}.mlp.up_proj.weight"),
                    down_proj_weight=_require_tensor(state, f"{prefix}.mlp.down_proj.weight"),
                )
            )
        _validate_core_shapes(config, embed_tokens_weight, embed_positions_weight, lm_head_weight)
        return cls(
            torch_module=torch_module,
            config=config,
            embed_tokens_weight=embed_tokens_weight,
            embed_positions_weight=embed_positions_weight,
            layers=layers,
            final_norm_weight=final_norm_weight,
            lm_head_weight=lm_head_weight,
            lm_head_bias=lm_head_bias,
        )

    def parameter_bytes(self) -> int:
        total = 0
        for tensor in [
            self.embed_tokens_weight,
            self.embed_positions_weight,
            self.final_norm_weight,
            self.lm_head_weight,
            self.lm_head_bias,
        ]:
            if tensor is not None:
                total += int(tensor.element_size() * tensor.numel())
        for layer in self.layers:
            for tensor in [
                layer.input_layernorm_weight,
                layer.q_proj_weight,
                layer.k_proj_weight,
                layer.v_proj_weight,
                layer.o_proj_weight,
                layer.post_attention_layernorm_weight,
                layer.gate_proj_weight,
                layer.up_proj_weight,
                layer.down_proj_weight,
            ]:
                total += int(tensor.element_size() * tensor.numel())
        return total

    def _embed_hidden(self, token_ids: list[int], device: Any) -> Any:
        torch = self.torch
        token_tensor = torch.tensor(token_ids, dtype=torch.int64, device=device)
        positions = torch.arange(len(token_ids), dtype=torch.int64, device=device)
        return self.embed_tokens_weight.index_select(0, token_tensor) + (
            self.embed_positions_weight.index_select(0, positions)
        )

    def _layer_forward_full(
        self,
        hidden: Any,
        layer: _TransformerLayer,
        device: Any,
    ) -> tuple[Any, DecoderOnlyTransformerLayerCache]:
        torch = self.torch
        sequence_length = hidden.shape[0]
        head_dim = self.config.head_dim
        normed = _rms_norm(
            torch, hidden, layer.input_layernorm_weight, self.config.layer_norm_epsilon
        )
        q = normed.matmul(layer.q_proj_weight.transpose(0, 1))
        k = normed.matmul(layer.k_proj_weight.transpose(0, 1))
        v = normed.matmul(layer.v_proj_weight.transpose(0, 1))
        q = q.view(sequence_length, self.config.num_attention_heads, head_dim).transpose(0, 1)
        k = k.view(sequence_length, self.config.num_attention_heads, head_dim).transpose(0, 1)
        v = v.view(sequence_length, self.config.num_attention_heads, head_dim).transpose(0, 1)
        attn_scores = q.matmul(k.transpose(1, 2)) / math.sqrt(head_dim)
        causal_mask = torch.triu(
            torch.full(
                (sequence_length, sequence_length),
                float("-inf"),
                dtype=attn_scores.dtype,
                device=device,
            ),
            diagonal=1,
        )
        attn_scores = attn_scores + causal_mask.unsqueeze(0)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = attn_weights.matmul(v).transpose(0, 1).reshape(
            sequence_length, self.config.hidden_size
        )
        hidden = hidden + attn_output.matmul(layer.o_proj_weight.transpose(0, 1))
        post_norm = _rms_norm(
            torch,
            hidden,
            layer.post_attention_layernorm_weight,
            self.config.layer_norm_epsilon,
        )
        gate = post_norm.matmul(layer.gate_proj_weight.transpose(0, 1))
        up = post_norm.matmul(layer.up_proj_weight.transpose(0, 1))
        mlp = torch.nn.functional.silu(gate) * up
        hidden = hidden + mlp.matmul(layer.down_proj_weight.transpose(0, 1))
        return hidden, DecoderOnlyTransformerLayerCache(keys=k, values=v)

    def _layer_forward_incremental(
        self,
        hidden: Any,
        layer: _TransformerLayer,
        cache: DecoderOnlyTransformerLayerCache,
    ) -> tuple[Any, DecoderOnlyTransformerLayerCache]:
        torch = self.torch
        head_dim = self.config.head_dim
        normed = _rms_norm(
            torch, hidden, layer.input_layernorm_weight, self.config.layer_norm_epsilon
        )
        q = normed.matmul(layer.q_proj_weight.transpose(0, 1))
        k = normed.matmul(layer.k_proj_weight.transpose(0, 1))
        v = normed.matmul(layer.v_proj_weight.transpose(0, 1))
        q = q.view(1, self.config.num_attention_heads, head_dim).transpose(0, 1)
        next_k = k.view(1, self.config.num_attention_heads, head_dim).transpose(0, 1)
        next_v = v.view(1, self.config.num_attention_heads, head_dim).transpose(0, 1)
        keys = torch.cat([cache.keys, next_k], dim=1)
        values = torch.cat([cache.values, next_v], dim=1)
        attn_scores = q.matmul(keys.transpose(1, 2)) / math.sqrt(head_dim)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = attn_weights.matmul(values).transpose(0, 1).reshape(
            1, self.config.hidden_size
        )
        hidden = hidden + attn_output.matmul(layer.o_proj_weight.transpose(0, 1))
        post_norm = _rms_norm(
            torch,
            hidden,
            layer.post_attention_layernorm_weight,
            self.config.layer_norm_epsilon,
        )
        gate = post_norm.matmul(layer.gate_proj_weight.transpose(0, 1))
        up = post_norm.matmul(layer.up_proj_weight.transpose(0, 1))
        mlp = torch.nn.functional.silu(gate) * up
        hidden = hidden + mlp.matmul(layer.down_proj_weight.transpose(0, 1))
        return hidden, DecoderOnlyTransformerLayerCache(keys=keys, values=values)

    def prefill_cache(
        self,
        token_ids: list[int],
        device: Any,
    ) -> tuple[Any, DecoderOnlyTransformerKvCache]:
        hidden = self._embed_hidden(token_ids, device)
        layer_caches: list[DecoderOnlyTransformerLayerCache] = []
        for layer in self.layers:
            hidden, layer_cache = self._layer_forward_full(hidden, layer, device)
            layer_caches.append(layer_cache)
        hidden = _rms_norm(
            self.torch,
            hidden,
            self.final_norm_weight,
            self.config.layer_norm_epsilon,
        )
        return hidden, DecoderOnlyTransformerKvCache(
            layers=layer_caches,
            sequence_length=len(token_ids),
        )

    def next_logits_with_cache(
        self,
        token_ids: list[int],
        device: Any,
        cache: DecoderOnlyTransformerKvCache | None,
    ) -> tuple[Any, DecoderOnlyTransformerKvCache]:
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        if cache is None:
            hidden, next_cache = self.prefill_cache(token_ids, device)
        else:
            if cache.sequence_length != len(token_ids) - 1:
                raise ValueError(
                    "kv cache sequence length does not match incremental decode state"
                )
            next_token_id = token_ids[-1]
            position = len(token_ids) - 1
            torch = self.torch
            token_tensor = torch.tensor([next_token_id], dtype=torch.int64, device=device)
            position_tensor = torch.tensor([position], dtype=torch.int64, device=device)
            hidden = self.embed_tokens_weight.index_select(0, token_tensor) + (
                self.embed_positions_weight.index_select(0, position_tensor)
            )
            next_layers: list[DecoderOnlyTransformerLayerCache] = []
            for layer, layer_cache in zip(self.layers, cache.layers, strict=True):
                hidden, updated_cache = self._layer_forward_incremental(
                    hidden, layer, layer_cache
                )
                next_layers.append(updated_cache)
            hidden = _rms_norm(
                self.torch,
                hidden,
                self.final_norm_weight,
                self.config.layer_norm_epsilon,
            )
            next_cache = DecoderOnlyTransformerKvCache(
                layers=next_layers,
                sequence_length=len(token_ids),
            )
        logits = hidden[-1].matmul(self.lm_head_weight.transpose(0, 1))
        if self.lm_head_bias is not None:
            logits = logits + self.lm_head_bias
        return logits, next_cache

    def hidden_states(self, token_ids: list[int], device: Any) -> Any:
        hidden = self._embed_hidden(token_ids, device)
        for layer in self.layers:
            hidden, _ = self._layer_forward_full(hidden, layer, device)
        return _rms_norm(
            self.torch,
            hidden,
            self.final_norm_weight,
            self.config.layer_norm_epsilon,
        )

    def next_logits(self, token_ids: list[int], device: Any) -> Any:
        logits, _ = self.next_logits_with_cache(token_ids, device, None)
        return logits


class DecoderOnlyTransformerScalarHead:
    def __init__(
        self,
        *,
        base_model: DecoderOnlyTransformerLm,
        head_weight: Any,
        head_bias: Any,
    ) -> None:
        self.base_model = base_model
        self.head_weight = head_weight
        self.head_bias = head_bias

    @classmethod
    def from_state(
        cls,
        *,
        torch_module: Any,
        config: DecoderOnlyTransformerConfig,
        state: dict[str, Any],
        head_prefix: str,
    ) -> DecoderOnlyTransformerScalarHead:
        base_model = DecoderOnlyTransformerLm.from_state(
            torch_module=torch_module,
            config=config,
            state=state,
        )
        return cls(
            base_model=base_model,
            head_weight=_require_tensor(state, f"{head_prefix}.weight"),
            head_bias=_require_tensor(state, f"{head_prefix}.bias"),
        )

    def parameter_bytes(self) -> int:
        return self.base_model.parameter_bytes() + int(
            self.head_weight.element_size() * self.head_weight.numel()
            + self.head_bias.element_size() * self.head_bias.numel()
        )

    def score_sequence(self, token_ids: list[int], device: Any) -> float:
        hidden = self.base_model.hidden_states(token_ids, device)
        pooled = _pool_hidden(self.base_model.config, hidden)
        score = pooled.matmul(self.head_weight.transpose(0, 1)) + self.head_bias
        return float(score.reshape(-1)[0].item())


def _require_tensor(state: dict[str, Any], key: str) -> Any:
    try:
        return state[key]
    except KeyError as exc:
        raise ValueError(f"rollout model state missing tensor {key}") from exc


def _validate_core_shapes(
    config: DecoderOnlyTransformerConfig,
    embed_tokens_weight: Any,
    embed_positions_weight: Any,
    lm_head_weight: Any,
) -> None:
    if tuple(embed_tokens_weight.shape) != (config.vocab_size, config.hidden_size):
        raise ValueError("rollout model embed_tokens shape does not match config")
    if tuple(embed_positions_weight.shape) != (
        config.max_sequence_length,
        config.hidden_size,
    ):
        raise ValueError("rollout model embed_positions shape does not match config")
    if tuple(lm_head_weight.shape) != (config.vocab_size, config.hidden_size):
        raise ValueError("rollout model lm_head shape does not match config")
