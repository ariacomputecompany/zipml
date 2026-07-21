from __future__ import annotations

import importlib.util
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class VendoredPytorchRuntime:
    source_root: Path
    importable_from_source: bool
    imported_from: str | None
    source_revision: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "source_root": str(self.source_root),
            "importable_from_source": self.importable_from_source,
            "imported_from": self.imported_from,
            "source_revision": self.source_revision,
        }


def vendored_pytorch_source_root() -> Path:
    configured = os.environ.get("ZIPML_PYTORCH_SOURCE_ROOT", "").strip()
    return Path(configured).expanduser().resolve() if configured else _repo_root() / "pytorch"


def vendored_pytorch_runtime() -> VendoredPytorchRuntime:
    source_root = vendored_pytorch_source_root()
    source_revision = _source_revision(source_root)
    return VendoredPytorchRuntime(
        source_root=source_root,
        importable_from_source=_source_tree_has_built_extension(source_root),
        imported_from=_torch_import_origin(),
        source_revision=source_revision,
    )


def torch_is_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def require_torch() -> Any:
    if not torch_is_available():
        raise RuntimeError("torch is required for pytorch worker execution")
    import torch  # type: ignore

    return torch


def _torch_import_origin() -> str | None:
    spec = importlib.util.find_spec("torch")
    return None if spec is None else spec.origin


def _source_tree_has_built_extension(source_root: Path) -> bool:
    if not source_root.exists():
        return False
    return any((source_root / "torch").glob("_C*.so"))


def _source_revision(source_root: Path) -> str | None:
    if not source_root.exists():
        return None
    git_dir = source_root / ".git"
    if git_dir.exists():
        try:
            return subprocess.check_output(
                ["git", "-C", str(source_root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            return None
    revision_file = source_root / "ZIPML_VENDOR_REVISION"
    if revision_file.exists():
        value = revision_file.read_text(encoding="utf-8").strip()
        return value or None
    return None
