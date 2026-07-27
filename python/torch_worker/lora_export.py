from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import atomic_json_write, require_torch
from .models import JsonDict


def write_peft_lora_export(
    directory: Path,
    *,
    adapter_state: dict[str, Any],
    adapter_config: JsonDict,
    base_model_name_or_path: str,
) -> JsonDict:
    """Write a PEFT/vLLM-compatible LoRA view of a ZipML adapter export."""
    peft_state = _peft_lora_state(adapter_state)
    peft_config = _peft_lora_config(
        adapter_config,
        base_model_name_or_path=base_model_name_or_path,
    )
    atomic_json_write(directory / "adapter_config.json", peft_config)
    try:
        from safetensors.torch import save_file

        save_file(peft_state, str(directory / "adapter_model.safetensors"))
        weight_format = "safetensors"
    except Exception:
        require_torch().save(peft_state, directory / "adapter_model.bin")
        weight_format = "torch_bin"
    return {
        "model_format": "peft_lora_adapter",
        "weight_format": weight_format,
        "adapter_config_path": str(directory / "adapter_config.json"),
        "adapter_weights_path": str(
            directory
            / (
                "adapter_model.safetensors"
                if weight_format == "safetensors"
                else "adapter_model.bin"
            )
        ),
    }


def _peft_lora_state(adapter_state: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, tensor in adapter_state.items():
        if name.endswith(".lora_a"):
            peft_name = f"base_model.model.{name[:-7]}.lora_A.weight"
        elif name.endswith(".lora_b"):
            peft_name = f"base_model.model.{name[:-7]}.lora_B.weight"
        else:
            continue
        output[peft_name] = tensor.detach().cpu()
    if not output:
        raise ValueError("LoRA export found no adapter tensors")
    return output


def _peft_lora_config(
    adapter_config: JsonDict,
    *,
    base_model_name_or_path: str,
) -> JsonDict:
    target_modules = [str(module) for module in adapter_config["target_modules"]]
    return {
        "base_model_name_or_path": base_model_name_or_path,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": float(adapter_config["alpha"]),
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": int(adapter_config["rank"]),
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }
