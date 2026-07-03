from __future__ import annotations

from functools import lru_cache
from typing import Any, TypeAlias

from .common import require_torch

TorchTensor: TypeAlias = Any


@lru_cache(maxsize=1)
def torch_module() -> Any:
    return require_torch()


def tensor(value: Any) -> TorchTensor:
    return torch_module().tensor(value, dtype=torch_module().float32)


def zeros(shape: tuple[int, int]) -> TorchTensor:
    return torch_module().zeros(shape, dtype=torch_module().float32)


def int64_tensor(values: list[int]) -> TorchTensor:
    return torch_module().tensor(values, dtype=torch_module().int64)


def arange(length: int) -> TorchTensor:
    return torch_module().arange(length, dtype=torch_module().int64)


def softmax(logits: TorchTensor, dim: int) -> TorchTensor:
    return torch_module().softmax(logits, dim=dim)


def stack(pieces: list[TorchTensor]) -> TorchTensor:
    return torch_module().stack(pieces)


def torch_version() -> str | None:
    return getattr(torch_module(), "__version__", None)


def cuda_available() -> bool:
    return bool(torch_module().cuda.is_available())


def mps_available() -> bool:
    torch = torch_module()
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def rocm_available() -> bool:
    torch = torch_module()
    return bool(getattr(getattr(torch, "version", None), "hip", None)) and bool(
        torch.cuda.is_available()
    )


def available_execution_targets() -> list[str]:
    targets = ["cpu"]
    if rocm_available():
        targets.append("rocm")
    elif cuda_available():
        targets.append("cuda")
    if mps_available():
        targets.append("mps")
    return targets
