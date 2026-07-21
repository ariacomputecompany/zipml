from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from .vendored_pytorch import require_torch, torch_is_available


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def atomic_text_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def atomic_json_write(path: Path, payload: Any) -> None:
    atomic_text_write(path, json.dumps(payload, indent=2, sort_keys=True))


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def sha256_json(payload: Any) -> str:
    return sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing required environment variable {name}")
    return value


def optional_env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def materialize_state_tensor(
    value: Any,
    torch_module: Any,
    device: Any,
    dtype: Any,
    *,
    requires_grad: bool = True,
) -> Any:
    if torch_module.is_tensor(value):
        tensor_value = value.detach().clone().to(device=device, dtype=dtype)
    else:
        tensor_value = torch_module.as_tensor(value, dtype=dtype, device=device).clone()
    if tensor_value.is_floating_point():
        tensor_value.requires_grad_(requires_grad)
    return tensor_value
