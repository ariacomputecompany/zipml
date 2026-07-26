#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


TRAINER_REQUIREMENTS = [
    "accelerate>=1.11,<2",
    "certifi>=2024.6",
    "charset-normalizer>=3.3",
    "filelock>=3.15",
    "fsspec>=2024.6",
    "huggingface-hub>=0.34,<1.0",
    "idna>=3.7",
    "numpy>=1.26",
    "packaging>=24.0",
    "psutil>=5.9",
    "pyyaml>=6.0",
    "regex>=2024.5",
    "requests>=2.32",
    "safetensors>=0.4.3",
    "tokenizers>=0.22,<=0.23.0",
    "tqdm>=4.66",
    "transformers>=4.45,<5",
    "typing-extensions>=4.12",
    "urllib3>=2.2",
]

TRAINER_QUANTIZED_REQUIREMENTS = [
    "bitsandbytes>=0.46",
]

MANAGED_PACKAGE_ROOTS = [
    "accelerate",
    "bitsandbytes",
    "certifi",
    "charset_normalizer",
    "filelock",
    "fsspec",
    "hf_xet",
    "huggingface_hub",
    "idna",
    "numpy",
    "packaging",
    "pyyaml",
    "PyYAML",
    "regex",
    "requests",
    "safetensors",
    "tokenizers",
    "tqdm",
    "transformers",
    "typing_extensions",
    "urllib3",
    "yaml",
]


def runtime_paths(repo_root: Path) -> tuple[Path, Path, Path]:
    runtime_root = repo_root / ".zipml" / "pytorch-runtime"
    site_packages = runtime_root / "site-packages"
    source_root = repo_root / "pytorch"
    return runtime_root, site_packages, source_root


def install_requirements(site_packages: Path, *, with_quantized: bool) -> list[str]:
    site_packages.mkdir(parents=True, exist_ok=True)
    clean_managed_packages(site_packages)
    requirements = [
        *TRAINER_REQUIREMENTS,
        *(TRAINER_QUANTIZED_REQUIREMENTS if with_quantized else []),
    ]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--target",
            str(site_packages),
            "--no-deps",
            *requirements,
        ],
        check=True,
        stdout=sys.stderr,
    )
    return requirements


def clean_managed_packages(site_packages: Path) -> None:
    site_root = site_packages.resolve()
    for root in MANAGED_PACKAGE_ROOTS:
        for path in site_packages.glob(f"{root}*"):
            resolved = path.resolve()
            if resolved == site_root or site_root not in resolved.parents:
                raise RuntimeError(f"refusing to clean path outside vendored runtime: {resolved}")
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def validate(
    repo_root: Path,
    runtime_root: Path,
    site_packages: Path,
    source_root: Path,
    *,
    with_quantized: bool,
) -> dict[str, Any]:
    script = """
import importlib.util
import json
import pathlib
import sys

from torch_worker.vendored_pytorch import require_torch, vendored_pytorch_runtime

torch = require_torch()
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
with_quantized = sys.argv[1] == "1"
bitsandbytes_spec = importlib.util.find_spec("bitsandbytes")
if with_quantized and bitsandbytes_spec is None:
    raise RuntimeError("quantized trainer dependencies requested but bitsandbytes is unavailable")
if with_quantized:
    import bitsandbytes

runtime = vendored_pytorch_runtime().to_json()
torch_origin = pathlib.Path(torch.__file__).resolve()
transformers_origin = pathlib.Path(transformers.__file__).resolve()
payload = {
    "runtime": runtime,
    "torch_version": getattr(torch, "__version__", None),
    "torch_imported_from": str(torch_origin),
    "transformers_version": getattr(transformers, "__version__", None),
    "transformers_imported_from": str(transformers_origin),
    "automodel_available": AutoModelForCausalLM is not None,
    "autotokenizer_available": AutoTokenizer is not None,
    "bitsandbytes_available": bitsandbytes_spec is not None,
    "bitsandbytes_version": getattr(bitsandbytes, "__version__", None) if with_quantized else None,
    "cuda_available": bool(torch.cuda.is_available()),
    "hip_version": getattr(getattr(torch, "version", None), "hip", None),
}
print(json.dumps(payload, sort_keys=True))
"""
    env = {
        **os.environ,
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": f"{site_packages}:{repo_root / 'python'}",
        "ZIPML_PYTORCH_RUNTIME_ROOT": str(runtime_root),
        "ZIPML_PYTORCH_SITE_PACKAGES": str(site_packages),
        "ZIPML_PYTORCH_SOURCE_ROOT": str(source_root),
    }
    output = subprocess.check_output(
        [sys.executable, "-S", "-c", script, "1" if with_quantized else "0"],
        env=env,
        text=True,
    )
    payload = json.loads(output)
    site_root = site_packages.resolve()
    source_root_resolved = source_root.resolve()
    torch_origin = Path(payload["torch_imported_from"]).resolve()
    if not is_inside(torch_origin, site_root) and not is_inside(torch_origin, source_root_resolved):
        raise RuntimeError(f"torch_imported_from resolved outside vendored PyTorch roots: {torch_origin}")
    transformers_origin = Path(payload["transformers_imported_from"]).resolve()
    if not is_inside(transformers_origin, site_root):
        raise RuntimeError(
            f"transformers_imported_from resolved outside vendored runtime: {transformers_origin}"
        )
    return payload


def is_inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def main() -> int:
    parser = argparse.ArgumentParser(prog="zipml-pytorch-trainer-deps")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--with-quantized",
        action="store_true",
        help="install and validate quantized trainer dependencies such as bitsandbytes",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    runtime_root, site_packages, source_root = runtime_paths(repo_root)
    torch_root = site_packages / "torch"
    if not torch_root.exists():
        raise RuntimeError(
            "vendored PyTorch runtime is not active; run `zipml pytorch build` before trainer-deps"
        )

    requirements = install_requirements(site_packages, with_quantized=args.with_quantized)
    validation = validate(
        repo_root,
        runtime_root,
        site_packages,
        source_root,
        with_quantized=args.with_quantized,
    )
    payload = {
        "runtimeRoot": str(runtime_root),
        "sitePackages": str(site_packages),
        "requirements": requirements,
        "quantizedTrainerDepsRequested": args.with_quantized,
        **validation,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
