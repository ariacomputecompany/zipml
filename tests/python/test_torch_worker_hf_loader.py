from __future__ import annotations

import sys
import types
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from torch_worker import sft  # noqa: E402


class FakeCuda:
    @staticmethod
    def current_device() -> int:
        return 0


class FakeTorch:
    bfloat16 = object()
    cuda = FakeCuda()


def test_non_quantized_rocm_loads_directly_to_cuda_device_map() -> None:
    kwargs = sft._hf_model_load_kwargs(
        transformers=object(),
        torch_module=FakeTorch,
        local_files_only=True,
        trust_remote_code=False,
        dtype=FakeTorch.bfloat16,
        device=types.SimpleNamespace(index=0),
        device_kind="rocm",
        quantization=None,
    )

    assert kwargs["dtype"] is FakeTorch.bfloat16
    assert kwargs["device_map"] == {"": "cuda:0"}
    assert kwargs["attn_implementation"] == "eager"


def test_non_quantized_cpu_keeps_plain_loader() -> None:
    kwargs = sft._hf_model_load_kwargs(
        transformers=object(),
        torch_module=FakeTorch,
        local_files_only=True,
        trust_remote_code=False,
        dtype=FakeTorch.bfloat16,
        device=types.SimpleNamespace(index=None),
        device_kind="cpu",
        quantization=None,
    )

    assert "device_map" not in kwargs
