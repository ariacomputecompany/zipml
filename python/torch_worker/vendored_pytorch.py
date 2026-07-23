from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class VendoredPytorchRuntime:
    source_root: Path
    runtime_root: Path
    site_packages: Path
    built_extension: bool
    active: bool
    imported_from: str | None
    source_revision: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "source_root": str(self.source_root),
            "runtime_root": str(self.runtime_root),
            "site_packages": str(self.site_packages),
            "built_extension": self.built_extension,
            "active": self.active,
            "imported_from": self.imported_from,
            "source_revision": self.source_revision,
        }


def vendored_pytorch_source_root() -> Path:
    configured = os.environ.get("ZIPML_PYTORCH_SOURCE_ROOT", "").strip()
    return Path(configured).expanduser().resolve() if configured else _repo_root() / "pytorch"


def vendored_pytorch_runtime_root() -> Path:
    configured = os.environ.get("ZIPML_PYTORCH_RUNTIME_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return _repo_root() / ".zipml" / "pytorch-runtime"


def vendored_pytorch_site_packages() -> Path:
    configured = os.environ.get("ZIPML_PYTORCH_SITE_PACKAGES", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return vendored_pytorch_runtime_root() / "site-packages"


def vendored_pytorch_runtime() -> VendoredPytorchRuntime:
    source_root = vendored_pytorch_source_root()
    runtime_root = vendored_pytorch_runtime_root()
    site_packages = vendored_pytorch_site_packages()
    source_revision = _source_revision(source_root)
    _prepend_activation_paths(source_root, site_packages)
    detected_origin = _torch_import_origin()
    active = detected_origin is not None and _is_vendored_path(
        detected_origin, source_root, site_packages
    )
    return VendoredPytorchRuntime(
        source_root=source_root,
        runtime_root=runtime_root,
        site_packages=site_packages,
        built_extension=_has_built_extension(site_packages) or _has_built_extension(source_root),
        active=active,
        imported_from=detected_origin if active else None,
        source_revision=source_revision,
    )


def torch_is_available() -> bool:
    runtime = vendored_pytorch_runtime()
    return runtime.active and runtime.built_extension


def activate_vendored_pytorch() -> VendoredPytorchRuntime:
    runtime = vendored_pytorch_runtime()
    existing = sys.modules.get("torch")
    if existing is not None:
        origin = getattr(existing, "__file__", None)
        if origin is None or not _is_vendored_path(
            origin, runtime.source_root, runtime.site_packages
        ):
            raise RuntimeError(f"non-vendored torch was imported before ZipML activation: {origin}")
    if not runtime.built_extension:
        raise RuntimeError(
            "ZipML requires the vendored PyTorch runtime. Run `zipml pytorch build` "
            f"from {_repo_root()} and ensure {runtime.site_packages} contains a built torch package."
        )
    if not runtime.active:
        raise RuntimeError(
            "ZipML refused to import system PyTorch; torch must resolve from the vendored "
            f"runtime at {runtime.site_packages} or source tree at {runtime.source_root}."
        )
    return runtime


def require_torch() -> Any:
    runtime = activate_vendored_pytorch()
    import torch  # type: ignore
    origin = getattr(torch, "__file__", None)
    if origin is None or not _is_vendored_path(origin, runtime.source_root, runtime.site_packages):
        raise RuntimeError(f"torch resolved outside the vendored ZipML runtime: {origin}")

    return torch


def _torch_import_origin() -> str | None:
    spec = importlib.util.find_spec("torch")
    return None if spec is None else spec.origin


def _prepend_activation_paths(source_root: Path, site_packages: Path) -> None:
    paths: list[Path] = []
    if site_packages.exists():
        paths.append(site_packages)
    if _has_built_extension(source_root):
        paths.append(source_root)
    for path in reversed(paths):
        rendered = str(path)
        if rendered not in sys.path:
            sys.path.insert(0, rendered)


def _has_built_extension(root: Path) -> bool:
    if not root.exists():
        return False
    return any((root / "torch").glob("_C*.so"))


def _is_vendored_path(path: str | os.PathLike[str], source_root: Path, site_packages: Path) -> bool:
    resolved = Path(path).resolve()
    roots = [site_packages.resolve(), source_root.resolve()]
    return any(resolved == root or root in resolved.parents for root in roots)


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
