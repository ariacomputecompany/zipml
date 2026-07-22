from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import cast

from .common import atomic_json_write, sha256_json
from .models import JsonDict

_PRECISIONS = {"float32", "float16", "bfloat16", "fp32", "fp16", "bf16"}
_RL_ALGORITHMS = {"grpo"}
_PREFERENCE_METHODS = {"dpo"}
_HF_QUANTIZATION_SCHEMES = {
    "awq",
    "bitsandbytes_4bit",
    "bitsandbytes_8bit",
    "fp8",
    "gptq",
}


def normalize_sft_assets(request: JsonDict, assets: JsonDict, config: JsonDict) -> JsonDict:
    normalized = copy.deepcopy(assets)
    identity = _require_json_dict(request, "identity")
    job = _require_json_dict(identity, "job")
    update_mode = _require_string(identity, "update_mode")
    if isinstance(normalized.get("hf_model"), dict):
        return _normalize_hf_causal_lm_sft_assets(
            normalized=normalized,
            job=job,
            update_mode=update_mode,
            precision=_normalize_precision(_require_string(config, "precision")),
            artifact_root=_artifact_root(config),
        )
    tokenizer = _require_json_dict(normalized, "tokenizer")
    precision = _normalize_precision(_require_string(config, "precision"))
    artifact_root = _artifact_root(config)

    vocab_value = tokenizer.get("vocab")
    if not isinstance(vocab_value, list) or not vocab_value:
        raise ValueError("sft tokenizer vocab must be a non-empty list")
    vocab = cast(list[object], vocab_value)
    token_list = [str(token) for token in vocab]
    if len(set(token_list)) != len(token_list):
        raise ValueError("sft tokenizer vocab contains duplicate tokens")
    _validate_special_token(tokenizer, "pad_token_id", len(token_list))
    _validate_special_token(tokenizer, "bos_token_id", len(token_list))
    _validate_special_token(tokenizer, "eos_token_id", len(token_list))
    _validate_special_token(tokenizer, "unk_token_id", len(token_list))

    if isinstance(normalized.get("model_config"), dict) and isinstance(
        normalized.get("policy_model"), dict
    ):
        return _normalize_decoder_only_sft_assets(
            normalized=normalized,
            job=job,
            update_mode=update_mode,
            tokenizer=tokenizer,
            token_list=token_list,
            precision=precision,
            artifact_root=artifact_root,
        )

    raise ValueError("sft assets must be decoder_only_transformer_v1 or hf_causal_lm")


def normalize_preference_assets(
    request: JsonDict, assets: JsonDict, config: JsonDict
) -> JsonDict:
    normalized = copy.deepcopy(assets)
    seed = _require_json_dict(request, "seed")
    job = _require_json_dict(seed, "job")
    contract = _require_json_dict(seed, "contract")
    version_binding = _require_json_dict(contract, "version_binding")
    method = _require_string(contract, "method").lower()
    if method not in _PREFERENCE_METHODS:
        raise ValueError(f"unsupported preference method {method!r}")
    tokenizer = _require_json_dict(normalized, "tokenizer")
    precision = _normalize_precision(_require_string(config, "precision"))
    artifact_root = _artifact_root(config)

    vocab_value = tokenizer.get("vocab")
    if not isinstance(vocab_value, list) or not vocab_value:
        raise ValueError("preference tokenizer vocab must be a non-empty list")
    vocab = cast(list[object], vocab_value)
    token_list = [str(token) for token in vocab]
    if len(set(token_list)) != len(token_list):
        raise ValueError("preference tokenizer vocab contains duplicate tokens")
    _validate_special_token(tokenizer, "pad_token_id", len(token_list))
    _validate_special_token(tokenizer, "bos_token_id", len(token_list))
    _validate_special_token(tokenizer, "eos_token_id", len(token_list))
    _validate_special_token(tokenizer, "unk_token_id", len(token_list))

    model_config = _require_json_dict(normalized, "model_config")
    policy_model = _require_json_dict(normalized, "policy_model")
    reference_model = _require_json_dict(normalized, "reference_model")
    model_config_path = _require_existing_file(model_config, "path")
    policy_model_path = _require_existing_file(policy_model, "path")
    reference_model_path = _require_existing_file(reference_model, "path")
    model_config_payload = _load_json_object(model_config_path, "preference model_config")
    if _require_string(model_config_payload, "model_family") != "decoder_only_transformer_v1":
        raise ValueError(
            "preference model_config model_family must be decoder_only_transformer_v1"
        )
    max_sequence_length = _require_positive_int(model_config_payload, "max_sequence_length")
    vocab_size = _require_positive_int(model_config_payload, "vocab_size")
    if vocab_size != len(token_list):
        raise ValueError("preference model_config vocab size must equal tokenizer vocab size")

    policy_model_payload = _load_json_object(policy_model_path, "preference policy_model")
    reference_model_payload = _load_json_object(
        reference_model_path, "preference reference_model"
    )
    policy_state = _require_json_dict(policy_model_payload, "state")
    reference_state = _require_json_dict(reference_model_payload, "state")
    if not policy_state:
        raise ValueError("preference policy_model state must be a non-empty object")
    if not reference_state:
        raise ValueError("preference reference_model state must be a non-empty object")

    policy_binding_model_version_id = _require_string(
        version_binding, "policy_model_version_id"
    )
    reference_binding_model_version_id = _require_string(
        version_binding, "reference_model_version_id"
    )
    policy_model_version_id = _require_optional_string(policy_model, "model_version_id")
    reference_model_version_id = _require_optional_string(
        reference_model, "model_version_id"
    )
    if (
        policy_model_version_id is not None
        and policy_model_version_id != policy_binding_model_version_id
    ):
        raise ValueError(
            "preference policy_model asset does not match binding policy_model_version_id"
        )
    if (
        reference_model_version_id is not None
        and reference_model_version_id != reference_binding_model_version_id
    ):
        raise ValueError(
            "preference reference_model asset does not match binding reference_model_version_id"
        )

    tokenizer_revision = _require_optional_string(model_config, "tokenizer_revision") or sha256_json(
        tokenizer
    )
    manifest_assets: JsonDict = {
        "tokenizer": _component_contract(
            logical_name="tokenizer",
            asset_kind="tokenizer",
            revision_identity=tokenizer_revision,
            format_name="json",
            shape={"vocab_size": len(token_list)},
            payload=tokenizer,
            storage_uri="inline://tokenizer",
        ),
        "model_config": _component_contract(
            logical_name="model_config",
            asset_kind="model_config",
            revision_identity=_require_optional_string(model_config, "revision_identity")
            or sha256_hex(model_config_path),
            format_name="json",
            shape={
                "model_family": _require_string(model_config_payload, "model_family"),
                "vocab_size": vocab_size,
                "hidden_size": _require_positive_int(model_config_payload, "hidden_size"),
                "num_hidden_layers": _require_positive_int(
                    model_config_payload, "num_hidden_layers"
                ),
                "num_attention_heads": _require_positive_int(
                    model_config_payload, "num_attention_heads"
                ),
                "max_sequence_length": max_sequence_length,
            },
            payload=model_config_payload,
            storage_uri=f"file://{model_config_path}",
        ),
        "policy_model": _component_contract(
            logical_name="policy_model",
            asset_kind="policy_model",
            revision_identity=_require_optional_string(policy_model, "revision_identity")
            or sha256_hex(policy_model_path),
            format_name="json",
            shape={
                "state_tensors": len(policy_state),
                "max_sequence_length": max_sequence_length,
            },
            payload=policy_model,
            storage_uri=f"file://{policy_model_path}",
        ),
        "reference_model": _component_contract(
            logical_name="reference_model",
            asset_kind="reference_model",
            revision_identity=_require_optional_string(reference_model, "revision_identity")
            or sha256_hex(reference_model_path),
            format_name="json",
            shape={
                "state_tensors": len(reference_state),
                "max_sequence_length": max_sequence_length,
            },
            payload=reference_model,
            storage_uri=f"file://{reference_model_path}",
        ),
    }
    normalized["manifest"] = _manifest_contract(
        runtime_family="preference",
        model_version_id=_require_string(job, "model_version_id"),
        adapter_version_id=None,
        execution={
            "backend": "pytorch",
            "precision": precision,
            "max_sequence_length": max_sequence_length,
            "artifact_root": str(artifact_root),
            "method": method,
            "model_family": "decoder_only_transformer_v1",
        },
        assets=manifest_assets,
    )
    normalized["inventory"] = {
        "validated": True,
        "manifest_identity": normalized["manifest"]["revision_identity"],
        "assets": manifest_assets,
    }
    return normalized


def _normalize_decoder_only_sft_assets(
    *,
    normalized: JsonDict,
    job: JsonDict,
    update_mode: str,
    tokenizer: JsonDict,
    token_list: list[str],
    precision: str,
    artifact_root: Path,
) -> JsonDict:
    model_config = _require_json_dict(normalized, "model_config")
    policy_model = _require_json_dict(normalized, "policy_model")
    if update_mode not in {"full_weight", "adapter"}:
        raise ValueError(f"unsupported decoder-only sft update_mode {update_mode!r}")

    model_config_path = _require_existing_file(model_config, "path")
    policy_model_path = _require_existing_file(policy_model, "path")
    model_config_payload = _load_json_object(model_config_path, "sft model_config")
    if _require_string(model_config_payload, "model_family") != "decoder_only_transformer_v1":
        raise ValueError("sft model_config model_family must be decoder_only_transformer_v1")
    max_sequence_length = _require_positive_int(model_config_payload, "max_sequence_length")
    vocab_size = _require_positive_int(model_config_payload, "vocab_size")
    if vocab_size != len(token_list):
        raise ValueError("sft model_config vocab size must equal tokenizer vocab size")

    policy_model_payload = _load_json_object(policy_model_path, "sft policy_model")
    state = _require_json_dict(policy_model_payload, "state")
    if not state:
        raise ValueError("sft policy_model state must be a non-empty object")

    job_model_version_id = _require_string(job, "model_version_id")
    policy_model_version_id = _require_optional_string(policy_model, "model_version_id")
    if policy_model_version_id is not None and policy_model_version_id != job_model_version_id:
        raise ValueError("sft policy_model asset does not match job model_version_id")

    adapter_payload: JsonDict | None = None
    if update_mode == "adapter":
        adapter_payload = _require_json_dict(normalized, "adapter")
        adapter_version_id = _require_string(job, "adapter_version_id")
        if _require_string(adapter_payload, "adapter_version_id") != adapter_version_id:
            raise ValueError("sft adapter asset does not match job adapter_version_id")
        adapter_kind = _require_string(adapter_payload, "adapter_kind").lower()
        if adapter_kind != "lora":
            raise ValueError(f"unsupported decoder-only sft adapter_kind {adapter_kind!r}")
        rank = _require_positive_int(adapter_payload, "rank")
        alpha = _require_positive_float(adapter_payload, "alpha")
        target_modules_value = adapter_payload.get("target_modules")
        if not isinstance(target_modules_value, list) or not target_modules_value:
            raise ValueError("decoder-only sft adapter target_modules must be a non-empty list")
        target_modules = [str(module).strip() for module in target_modules_value]
        if any(not module for module in target_modules):
            raise ValueError("decoder-only sft adapter target_modules cannot contain blanks")
        adapter_payload["adapter_kind"] = adapter_kind
        adapter_payload["rank"] = rank
        adapter_payload["alpha"] = alpha
        adapter_payload["target_modules"] = target_modules
    elif normalized.get("adapter") is not None:
        raise ValueError("decoder-only full_weight sft must not include an adapter asset")

    tokenizer_revision = _require_optional_string(model_config, "tokenizer_revision") or sha256_json(
        tokenizer
    )
    tokenizer_contract = _component_contract(
        logical_name="tokenizer",
        asset_kind="tokenizer",
        revision_identity=tokenizer_revision,
        format_name="json",
        shape={"vocab_size": len(token_list)},
        payload=tokenizer,
        storage_uri=f"file://{artifact_root / 'exports' / 'tokenizer.json'}",
    )
    model_config_contract = _component_contract(
        logical_name="model_config",
        asset_kind="model_config",
        revision_identity=_require_optional_string(model_config, "revision_identity")
        or sha256_hex(model_config_path),
        format_name="json",
        shape={
            "model_family": _require_string(model_config_payload, "model_family"),
            "vocab_size": vocab_size,
            "hidden_size": _require_positive_int(model_config_payload, "hidden_size"),
            "num_hidden_layers": _require_positive_int(model_config_payload, "num_hidden_layers"),
            "num_attention_heads": _require_positive_int(
                model_config_payload, "num_attention_heads"
            ),
            "max_sequence_length": max_sequence_length,
        },
        payload=model_config_payload,
        storage_uri=f"file://{model_config_path}",
    )
    policy_model_contract = _component_contract(
        logical_name="policy_model",
        asset_kind="policy_model",
        revision_identity=_require_optional_string(policy_model, "revision_identity")
        or sha256_hex(policy_model_path),
        format_name="json",
        shape={
            "state_tensors": len(state),
            "max_sequence_length": max_sequence_length,
        },
        payload=policy_model,
        storage_uri=f"file://{policy_model_path}",
    )
    manifest_assets: JsonDict = {
        "tokenizer": tokenizer_contract,
        "model_config": model_config_contract,
        "policy_model": policy_model_contract,
    }
    if adapter_payload is not None:
        manifest_assets["adapter"] = _component_contract(
            logical_name="adapter",
            asset_kind="lora_adapter_config",
            revision_identity=_require_string(adapter_payload, "adapter_version_id"),
            format_name="json",
            shape={
                "rank": int(adapter_payload["rank"]),
                "alpha": float(adapter_payload["alpha"]),
                "target_modules": list(adapter_payload["target_modules"]),
            },
            payload=adapter_payload,
            storage_uri=f"file://{artifact_root / 'exports' / 'adapter.json'}",
        )
    normalized["manifest"] = _manifest_contract(
        runtime_family="sft",
        model_version_id=job_model_version_id,
        adapter_version_id=_require_optional_string(job, "adapter_version_id"),
        execution={
            "backend": "pytorch",
            "precision": precision,
            "max_sequence_length": max_sequence_length,
            "artifact_root": str(artifact_root),
            "update_mode": update_mode,
            "model_family": "decoder_only_transformer_v1",
        },
        assets=manifest_assets,
    )
    normalized["inventory"] = {
        "validated": True,
        "manifest_identity": normalized["manifest"]["revision_identity"],
        "assets": manifest_assets,
    }
    return normalized


def _normalize_hf_causal_lm_sft_assets(
    *,
    normalized: JsonDict,
    job: JsonDict,
    update_mode: str,
    precision: str,
    artifact_root: Path,
) -> JsonDict:
    if update_mode != "adapter":
        raise ValueError("hf causal lm sft requires update_mode adapter")
    hf_model = _require_json_dict(normalized, "hf_model")
    adapter = _require_json_dict(normalized, "adapter")
    job_model_version_id = _require_string(job, "model_version_id")
    model_version_id = _require_optional_string(hf_model, "model_version_id")
    if model_version_id is not None and model_version_id != job_model_version_id:
        raise ValueError("hf_model asset does not match job model_version_id")
    adapter_version_id = _require_string(job, "adapter_version_id")
    if _require_string(adapter, "adapter_version_id") != adapter_version_id:
        raise ValueError("hf adapter asset does not match job adapter_version_id")
    model_ref = _require_string(hf_model, "pretrained_model_name_or_path")
    model_family = _require_string(hf_model, "model_family")
    if model_family != "hf_causal_lm":
        raise ValueError(f"unsupported hf_model model_family {model_family!r}")
    adapter_kind = _require_string(adapter, "adapter_kind").lower()
    if adapter_kind != "lora":
        raise ValueError(f"unsupported hf adapter_kind {adapter_kind!r}")
    rank = _require_positive_int(adapter, "rank")
    alpha = _require_positive_float(adapter, "alpha")
    target_modules_value = adapter.get("target_modules")
    if not isinstance(target_modules_value, list) or not target_modules_value:
        raise ValueError("hf adapter target_modules must be a non-empty list")
    target_modules = [str(module).strip() for module in target_modules_value]
    if any(not module for module in target_modules):
        raise ValueError("hf adapter target_modules cannot contain blanks")
    adapter["adapter_kind"] = adapter_kind
    adapter["rank"] = rank
    adapter["alpha"] = alpha
    adapter["target_modules"] = target_modules
    max_sequence_length = _require_positive_int(hf_model, "max_sequence_length")
    quantization = _normalize_hf_quantization(hf_model)
    tokenizer_revision = _require_optional_string(hf_model, "tokenizer_revision") or "unknown"
    model_revision = _require_optional_string(hf_model, "revision") or "unknown"
    hf_model_shape: JsonDict = {
        "model_family": model_family,
        "max_sequence_length": max_sequence_length,
        "parameter_count": _require_positive_int(hf_model, "parameter_count"),
    }
    if quantization is not None:
        hf_model_shape["quantization"] = quantization
    manifest_assets: JsonDict = {
        "hf_model": _component_contract(
            logical_name="hf_model",
            asset_kind="hf_causal_lm",
            revision_identity=model_revision,
            format_name="huggingface",
            shape=hf_model_shape,
            payload=hf_model,
            storage_uri=model_ref,
        ),
        "tokenizer": _component_contract(
            logical_name="tokenizer",
            asset_kind="hf_tokenizer",
            revision_identity=tokenizer_revision,
            format_name="huggingface",
            shape={"max_sequence_length": max_sequence_length},
            payload={"pretrained_model_name_or_path": model_ref},
            storage_uri=model_ref,
        ),
        "adapter": _component_contract(
            logical_name="adapter",
            asset_kind="lora_adapter_config",
            revision_identity=adapter_version_id,
            format_name="json",
            shape={
                "rank": rank,
                "alpha": alpha,
                "target_modules": target_modules,
            },
            payload=adapter,
            storage_uri=f"file://{artifact_root / 'exports' / 'adapter.json'}",
        ),
    }
    normalized["manifest"] = _manifest_contract(
        runtime_family="sft",
        model_version_id=job_model_version_id,
        adapter_version_id=adapter_version_id,
        execution={
            "backend": "pytorch",
            "precision": precision,
            "max_sequence_length": max_sequence_length,
            "artifact_root": str(artifact_root),
            "update_mode": update_mode,
            "model_family": model_family,
            **({"quantization": quantization} if quantization is not None else {}),
        },
        assets=manifest_assets,
    )
    normalized["inventory"] = {
        "validated": True,
        "manifest_identity": normalized["manifest"]["revision_identity"],
        "assets": manifest_assets,
    }
    return normalized


def _normalize_hf_quantization(hf_model: JsonDict) -> JsonDict | None:
    raw = hf_model.get("quantization")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("hf_model quantization must be an object when provided")
    quantization = cast(JsonDict, raw)
    scheme = _require_string(quantization, "scheme").lower()
    if scheme not in _HF_QUANTIZATION_SCHEMES:
        raise ValueError(f"unsupported hf_model quantization scheme {scheme!r}")
    bits = _require_positive_int(quantization, "bits")
    if scheme == "bitsandbytes_4bit" and bits != 4:
        raise ValueError("bitsandbytes_4bit quantization must declare bits=4")
    if scheme in {"bitsandbytes_8bit", "fp8"} and bits != 8:
        raise ValueError(f"{scheme} quantization must declare bits=8")
    if scheme in {"gptq", "awq"} and bits > 8:
        raise ValueError("GPTQ/AWQ quantization bits must be in 1..=8")
    normalized: JsonDict = {
        "scheme": scheme,
        "bits": bits,
    }
    group_size = quantization.get("group_size")
    if group_size is not None:
        if not isinstance(group_size, int) or group_size <= 0:
            raise ValueError("hf_model quantization group_size must be positive when provided")
        normalized["group_size"] = int(group_size)
    compute_dtype = _require_optional_string(quantization, "compute_dtype")
    if compute_dtype is not None:
        normalized["compute_dtype"] = compute_dtype
    quant_type = _require_optional_string(quantization, "quant_type")
    if quant_type is not None:
        if scheme != "bitsandbytes_4bit":
            raise ValueError("hf_model quantization quant_type is only valid for bitsandbytes_4bit")
        normalized["quant_type"] = quant_type.lower()
    double_quant = quantization.get("double_quant")
    if double_quant is not None:
        if scheme != "bitsandbytes_4bit":
            raise ValueError(
                "hf_model quantization double_quant is only valid for bitsandbytes_4bit"
            )
        if not isinstance(double_quant, bool):
            raise ValueError("hf_model quantization double_quant must be boolean when provided")
        normalized["double_quant"] = bool(double_quant)
    hf_model["quantization"] = normalized
    return normalized


def normalize_rl_assets(request: JsonDict, assets: JsonDict, config: JsonDict) -> JsonDict:
    normalized = copy.deepcopy(assets)
    identity = _require_json_dict(request, "identity")
    job = _require_json_dict(identity, "job")
    algorithm = _require_string(config, "algorithm").lower()
    if algorithm not in _RL_ALGORITHMS:
        raise ValueError(f"unsupported rl algorithm {algorithm!r}")
    artifact_root = _artifact_root(config)
    for name in (
        "learning_rate_micros",
        "clip_range_micros",
        "value_loss_coef_micros",
        "kl_coef_micros",
        "entropy_coef_micros",
        "max_grad_norm_micros",
        "minibatch_target_samples",
        "gradient_accumulation_steps",
        "reward_normalization_epsilon_micros",
        "off_policy_clip_micros",
    ):
        _require_non_negative_int(config, name)
    if _require_positive_float(config, "initial_loss_scale") <= 0.0:
        raise ValueError("rl initial_loss_scale must be positive")
    precision = _normalize_precision(_require_string(config, "precision"))
    if isinstance(normalized.get("hf_model"), dict):
        return _normalize_hf_causal_lm_rl_assets(
            normalized=normalized,
            job=job,
            algorithm=algorithm,
            precision=precision,
            artifact_root=artifact_root,
            config=config,
        )

    tokenizer = _require_json_dict(normalized, "tokenizer")
    model_config = _require_json_dict(normalized, "model_config")
    policy_model = _require_json_dict(normalized, "policy_model")
    reference_model = _require_json_dict(normalized, "reference_model")

    vocab_value = tokenizer.get("vocab")
    if not isinstance(vocab_value, list) or not vocab_value:
        raise ValueError("rl tokenizer vocab must be a non-empty list")
    vocab = cast(list[object], vocab_value)
    token_list = [str(token) for token in vocab]
    if len(set(token_list)) != len(token_list):
        raise ValueError("rl tokenizer vocab contains duplicate tokens")
    _validate_special_token(tokenizer, "pad_token_id", len(token_list))
    _validate_special_token(tokenizer, "bos_token_id", len(token_list))
    _validate_special_token(tokenizer, "eos_token_id", len(token_list))
    _validate_special_token(tokenizer, "unk_token_id", len(token_list))

    model_config_path = _require_existing_file(model_config, "path")
    policy_model_path = _require_existing_file(policy_model, "path")
    reference_model_path = _require_existing_file(reference_model, "path")
    model_config_payload = _load_json_object(model_config_path, "rl model_config")
    if _require_string(model_config_payload, "model_family") != "decoder_only_transformer_v1":
        raise ValueError("rl model_config model_family must be decoder_only_transformer_v1")
    max_sequence_length = _require_positive_int(model_config_payload, "max_sequence_length")
    vocab_size = _require_positive_int(model_config_payload, "vocab_size")
    if vocab_size != len(token_list):
        raise ValueError("rl model_config vocab size must equal tokenizer vocab size")

    policy_model_payload = _load_json_object(policy_model_path, "rl policy_model")
    reference_model_payload = _load_json_object(reference_model_path, "rl reference_model")
    policy_state = _require_json_dict(policy_model_payload, "state")
    reference_state = _require_json_dict(reference_model_payload, "state")
    if not policy_state:
        raise ValueError("rl policy_model state must be a non-empty object")
    if not reference_state:
        raise ValueError("rl reference_model state must be a non-empty object")

    model_version_id = _require_string(job, "model_version_id")
    reference_model_version_id = _require_string(job, "reference_model_version_id")
    policy_model_version_id = _require_optional_string(policy_model, "model_version_id")
    reference_asset_model_version_id = _require_optional_string(
        reference_model, "model_version_id"
    )
    if policy_model_version_id is not None and policy_model_version_id != model_version_id:
        raise ValueError("rl policy_model asset does not match job model_version_id")
    if (
        reference_asset_model_version_id is not None
        and reference_asset_model_version_id != reference_model_version_id
    ):
        raise ValueError(
            "rl reference_model asset does not match job reference_model_version_id"
        )

    reward_model_version_id = _require_optional_string(job, "reward_model_version_id")
    verifier_model_version_id = _require_optional_string(job, "verifier_model_version_id")

    tokenizer_revision = _require_optional_string(model_config, "tokenizer_revision") or sha256_json(
        tokenizer
    )
    manifest_assets: JsonDict = {
        "tokenizer": _component_contract(
            logical_name="tokenizer",
            asset_kind="tokenizer",
            revision_identity=tokenizer_revision,
            format_name="json",
            shape={"vocab_size": len(token_list)},
            payload=tokenizer,
            storage_uri="inline://tokenizer",
        ),
        "model_config": _component_contract(
            logical_name="model_config",
            asset_kind="model_config",
            revision_identity=_require_optional_string(model_config, "revision_identity")
            or sha256_hex(model_config_path),
            format_name="json",
            shape={
                "model_family": _require_string(model_config_payload, "model_family"),
                "vocab_size": vocab_size,
                "hidden_size": _require_positive_int(model_config_payload, "hidden_size"),
                "num_hidden_layers": _require_positive_int(
                    model_config_payload, "num_hidden_layers"
                ),
                "num_attention_heads": _require_positive_int(
                    model_config_payload, "num_attention_heads"
                ),
                "max_sequence_length": max_sequence_length,
            },
            payload=model_config_payload,
            storage_uri=f"file://{model_config_path}",
        ),
        "policy_model": _component_contract(
            logical_name="policy_model",
            asset_kind="policy_model",
            revision_identity=_require_optional_string(policy_model, "revision_identity")
            or sha256_hex(policy_model_path),
            format_name="json",
            shape={
                "state_tensors": len(policy_state),
                "max_sequence_length": max_sequence_length,
            },
            payload=policy_model,
            storage_uri=f"file://{policy_model_path}",
        ),
        "reference_model": _component_contract(
            logical_name="reference_model",
            asset_kind="reference_model",
            revision_identity=_require_optional_string(reference_model, "revision_identity")
            or sha256_hex(reference_model_path),
            format_name="json",
            shape={
                "state_tensors": len(reference_state),
                "max_sequence_length": max_sequence_length,
            },
            payload=reference_model,
            storage_uri=f"file://{reference_model_path}",
        ),
    }
    if reward_model_version_id is not None:
        manifest_assets["reward_model"] = _identity_component(
            logical_name="reward_model",
            asset_kind="reward_model",
            revision_identity=reward_model_version_id,
            payload={"reward_model_version_id": reward_model_version_id},
            storage_uri=f"file://{artifact_root / 'publications' / 'reward_model.json'}",
        )
    if verifier_model_version_id is not None:
        manifest_assets["verifier_model"] = _identity_component(
            logical_name="verifier_model",
            asset_kind="verifier_model",
            revision_identity=verifier_model_version_id,
            payload={"verifier_model_version_id": verifier_model_version_id},
            storage_uri=f"file://{artifact_root / 'publications' / 'verifier_model.json'}",
        )

    normalized["manifest"] = _manifest_contract(
        runtime_family="rl",
        model_version_id=model_version_id,
        adapter_version_id=None,
        execution={
            "backend": "pytorch",
            "algorithm": algorithm,
            "artifact_root": str(artifact_root),
            "minibatch_target_samples": int(config["minibatch_target_samples"]),
            "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
            "precision": precision,
            "max_sequence_length": max_sequence_length,
            "model_family": "decoder_only_transformer_v1",
        },
        assets=manifest_assets,
    )
    normalized["inventory"] = {
        "validated": True,
        "manifest_identity": normalized["manifest"]["revision_identity"],
        "assets": manifest_assets,
    }
    return normalized


def _normalize_hf_causal_lm_rl_assets(
    *,
    normalized: JsonDict,
    job: JsonDict,
    algorithm: str,
    precision: str,
    artifact_root: Path,
    config: JsonDict,
) -> JsonDict:
    hf_model = _require_json_dict(normalized, "hf_model")
    adapter = _require_json_dict(normalized, "adapter")
    job_model_version_id = _require_string(job, "model_version_id")
    model_version_id = _require_optional_string(hf_model, "model_version_id")
    if model_version_id is not None and model_version_id != job_model_version_id:
        raise ValueError("rl hf_model asset does not match job model_version_id")
    adapter_version_id = _require_string(job, "adapter_version_id")
    if _require_string(adapter, "adapter_version_id") != adapter_version_id:
        raise ValueError("rl hf adapter asset does not match job adapter_version_id")
    reference_model_version_id = _require_string(job, "reference_model_version_id")
    reference_hf_model = None
    if normalized.get("reference_hf_model") is not None:
        reference_hf_model = _require_json_dict(normalized, "reference_hf_model")
        reference_asset_model_version_id = _require_optional_string(
            reference_hf_model, "model_version_id"
        )
        if (
            reference_asset_model_version_id is not None
            and reference_asset_model_version_id != reference_model_version_id
        ):
            raise ValueError(
                "rl reference_hf_model asset does not match job reference_model_version_id"
            )
    model_ref = _require_string(hf_model, "pretrained_model_name_or_path")
    model_family = _require_string(hf_model, "model_family")
    if model_family != "hf_causal_lm":
        raise ValueError(f"unsupported rl hf_model model_family {model_family!r}")
    adapter_kind = _require_string(adapter, "adapter_kind").lower()
    if adapter_kind != "lora":
        raise ValueError(f"unsupported rl hf adapter_kind {adapter_kind!r}")
    rank = _require_positive_int(adapter, "rank")
    alpha = _require_positive_float(adapter, "alpha")
    target_modules_value = adapter.get("target_modules")
    if not isinstance(target_modules_value, list) or not target_modules_value:
        raise ValueError("rl hf adapter target_modules must be a non-empty list")
    target_modules = [str(module).strip() for module in target_modules_value]
    if any(not module for module in target_modules):
        raise ValueError("rl hf adapter target_modules cannot contain blanks")
    reference_model_mode = str(config.get("reference_model_mode") or "separate").strip().lower()
    if reference_model_mode not in {"separate", "replay_logprob", "sft_adapter"}:
        raise ValueError(f"unsupported rl hf reference_model_mode {reference_model_mode!r}")
    if reference_model_mode == "sft_adapter" and config.get("initial_adapter_state_path") is None:
        raise ValueError("rl hf reference_model_mode sft_adapter requires initial_adapter_state_path")
    logprob_batch_size = config.get("logprob_batch_size")
    if logprob_batch_size is not None:
        _require_positive_int(config, "logprob_batch_size")
    adapter["adapter_kind"] = adapter_kind
    adapter["rank"] = rank
    adapter["alpha"] = alpha
    adapter["target_modules"] = target_modules
    max_sequence_length = _require_positive_int(hf_model, "max_sequence_length")
    quantization = _normalize_hf_quantization(hf_model)
    tokenizer_revision = _require_optional_string(hf_model, "tokenizer_revision") or "unknown"
    model_revision = _require_optional_string(hf_model, "revision") or "unknown"
    hf_model_shape: JsonDict = {
        "model_family": model_family,
        "max_sequence_length": max_sequence_length,
        "parameter_count": _require_positive_int(hf_model, "parameter_count"),
    }
    if quantization is not None:
        hf_model_shape["quantization"] = quantization
    manifest_assets: JsonDict = {
        "hf_model": _component_contract(
            logical_name="hf_model",
            asset_kind="hf_causal_lm",
            revision_identity=model_revision,
            format_name="huggingface",
            shape=hf_model_shape,
            payload=hf_model,
            storage_uri=model_ref,
        ),
        "tokenizer": _component_contract(
            logical_name="tokenizer",
            asset_kind="hf_tokenizer",
            revision_identity=tokenizer_revision,
            format_name="huggingface",
            shape={"max_sequence_length": max_sequence_length},
            payload={"pretrained_model_name_or_path": model_ref},
            storage_uri=model_ref,
        ),
        "adapter": _component_contract(
            logical_name="adapter",
            asset_kind="lora_adapter_config",
            revision_identity=adapter_version_id,
            format_name="json",
            shape={
                "rank": rank,
                "alpha": alpha,
                "target_modules": target_modules,
            },
            payload=adapter,
            storage_uri=f"file://{artifact_root / 'publications' / 'adapter.json'}",
        ),
    }
    if reference_hf_model is not None:
        reference_model_ref = _require_string(
            reference_hf_model, "pretrained_model_name_or_path"
        )
        manifest_assets["reference_hf_model"] = _component_contract(
            logical_name="reference_hf_model",
            asset_kind="hf_causal_lm",
            revision_identity=_require_optional_string(reference_hf_model, "revision")
            or "unknown",
            format_name="huggingface",
            shape={
                "model_family": _require_string(reference_hf_model, "model_family"),
                "max_sequence_length": _require_positive_int(
                    reference_hf_model, "max_sequence_length"
                ),
                "parameter_count": _require_positive_int(
                    reference_hf_model, "parameter_count"
                ),
            },
            payload=reference_hf_model,
            storage_uri=reference_model_ref,
        )
    reward_model_version_id = _require_optional_string(job, "reward_model_version_id")
    verifier_model_version_id = _require_optional_string(job, "verifier_model_version_id")
    if reward_model_version_id is not None:
        manifest_assets["reward_model"] = _identity_component(
            logical_name="reward_model",
            asset_kind="reward_model",
            revision_identity=reward_model_version_id,
            payload={"reward_model_version_id": reward_model_version_id},
            storage_uri=f"file://{artifact_root / 'publications' / 'reward_model.json'}",
        )
    if verifier_model_version_id is not None:
        manifest_assets["verifier_model"] = _identity_component(
            logical_name="verifier_model",
            asset_kind="verifier_model",
            revision_identity=verifier_model_version_id,
            payload={"verifier_model_version_id": verifier_model_version_id},
            storage_uri=f"file://{artifact_root / 'publications' / 'verifier_model.json'}",
        )
    normalized["manifest"] = _manifest_contract(
        runtime_family="rl",
        model_version_id=job_model_version_id,
        adapter_version_id=adapter_version_id,
        execution={
            "backend": "pytorch",
            "algorithm": algorithm,
            "artifact_root": str(artifact_root),
            "minibatch_target_samples": int(config["minibatch_target_samples"]),
            "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
            "precision": precision,
            "max_sequence_length": max_sequence_length,
            "model_family": model_family,
            "reference_model_mode": reference_model_mode,
            **(
                {"logprob_batch_size": int(logprob_batch_size)}
                if logprob_batch_size is not None
                else {}
            ),
            **({"quantization": quantization} if quantization is not None else {}),
        },
        assets=manifest_assets,
    )
    normalized["inventory"] = {
        "validated": True,
        "manifest_identity": normalized["manifest"]["revision_identity"],
        "assets": manifest_assets,
    }
    return normalized


def persist_asset_contract(root: Path, assets: JsonDict) -> None:
    manifest = _require_json_dict(assets, "manifest")
    inventory = _require_json_dict(assets, "inventory")
    atomic_json_write(root / "asset_manifest.json", manifest)
    atomic_json_write(root / "asset_inventory.json", inventory)


def _manifest_contract(
    *,
    runtime_family: str,
    model_version_id: str,
    adapter_version_id: str | None,
    execution: JsonDict,
    assets: JsonDict,
) -> JsonDict:
    manifest_assets = {name: copy.deepcopy(spec) for name, spec in assets.items()}
    basis = {
        "runtime_family": runtime_family,
        "model_version_id": model_version_id,
        "adapter_version_id": adapter_version_id,
        "execution": execution,
        "assets": manifest_assets,
    }
    return {
        "schema": "zipml_trainer_asset_manifest_v1",
        "runtime_family": runtime_family,
        "model_version_id": model_version_id,
        "adapter_version_id": adapter_version_id,
        "revision_identity": sha256_json(basis),
        "execution": copy.deepcopy(execution),
        "assets": manifest_assets,
    }


def _component_contract(
    *,
    logical_name: str,
    asset_kind: str,
    revision_identity: str,
    format_name: str,
    shape: JsonDict,
    payload: JsonDict,
    storage_uri: str,
) -> JsonDict:
    return {
        "logical_name": logical_name,
        "asset_kind": asset_kind,
        "revision_identity": revision_identity,
        "format": format_name,
        "content_hash": sha256_json(payload),
        "shape": copy.deepcopy(shape),
        "storage_uri": storage_uri,
    }


def _identity_component(
    *,
    logical_name: str,
    asset_kind: str,
    revision_identity: str,
    payload: JsonDict,
    storage_uri: str,
) -> JsonDict:
    return _component_contract(
        logical_name=logical_name,
        asset_kind=asset_kind,
        revision_identity=revision_identity,
        format_name="identity",
        shape={},
        payload=payload,
        storage_uri=storage_uri,
    )


def _artifact_root(config: JsonDict) -> Path:
    return Path(_require_string(config, "artifact_root"))


def _require_existing_file(payload: JsonDict, key: str) -> Path:
    raw_value = _require_string(payload, key)
    path = Path(raw_value.removeprefix("file://")) if raw_value.startswith("file://") else Path(raw_value)
    if not path.exists() or not path.is_file():
        raise ValueError(f"{key} must reference an existing file")
    return path


def _load_json_object(path: Path, label: str) -> JsonDict:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{label} must be a JSON object")
    return cast(JsonDict, loaded)


def _normalize_precision(precision: str) -> str:
    normalized = precision.strip().lower()
    if normalized not in _PRECISIONS:
        raise ValueError(f"unsupported precision {precision!r}")
    return {
        "fp32": "float32",
        "fp16": "float16",
        "bf16": "bfloat16",
    }.get(normalized, normalized)


def _validate_special_token(tokenizer: JsonDict, field_name: str, vocab_size: int) -> None:
    token_id = _require_non_negative_int(tokenizer, field_name)
    if token_id >= vocab_size:
        raise ValueError(f"sft tokenizer {field_name} must be within vocab range")


def _require_json_dict(payload: JsonDict, key: str) -> JsonDict:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return cast(JsonDict, value)


def _require_string(payload: JsonDict, key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _require_optional_string(payload: JsonDict, key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string when provided")
    return value.strip()


def _require_positive_int(payload: JsonDict, key: str) -> int:
    value = _require_non_negative_int(payload, key)
    if value <= 0:
        raise ValueError(f"{key} must be positive")
    return value


def _require_non_negative_int(payload: JsonDict, key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    if value < 0:
        raise ValueError(f"{key} must be non-negative")
    return value


def _require_positive_float(payload: JsonDict, key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be numeric")
    result = float(value)
    if result <= 0.0:
        raise ValueError(f"{key} must be positive")
    return result


def sha256_hex(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
