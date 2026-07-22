#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from typing import Any


def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def python_exe(venv_root: Path) -> Path:
    return venv_root / "bin" / "python"


def rocm_root() -> str:
    configured = os.environ.get("ROCM_HOME")
    if configured:
        return str(Path(configured).resolve())
    hipcc = shutil.which("hipcc")
    if hipcc:
        return str(Path(hipcc).resolve().parents[1])
    return "/opt/rocm"


def with_cmake_prefix(env: dict[str, str], root: str) -> dict[str, str]:
    existing = os.environ.get("CMAKE_PREFIX_PATH")
    prefix = root if not existing else f"{root}:{existing}"
    return {**env, "CMAKE_PREFIX_PATH": prefix}


def append_env_flags(name: str, *flags: str) -> str:
    existing = os.environ.get(name, "").strip()
    appended = " ".join(flag for flag in flags if flag)
    return f"{existing} {appended}".strip() if existing else appended


def rocm_wavefront_size(archs: str) -> int:
    first_arch = next((arch.strip() for arch in archs.split(";") if arch.strip()), "")
    if first_arch.startswith(("gfx10", "gfx11", "gfx12")):
        return 32
    return 64


def assert_single_rocm_header_root(root: str) -> None:
    root_include = (Path(root) / "include" / "hip").resolve()
    if not root_include.exists():
        raise RuntimeError(f"selected ROCm root does not contain HIP headers: {root_include}")

    system_include = Path("/usr/include/hip")
    if system_include.exists() and system_include.resolve() != root_include:
        raise RuntimeError(
            "conflicting system HIP headers found at /usr/include/hip; "
            f"vendored PyTorch ROCm builds must use the selected ROCm header root only ({root_include}). "
            "Remove the distro HIP development package before activation."
        )


def resolve_provider(provider: str) -> str:
    if provider == "auto":
        return "rocm" if shutil.which("hipcc") else "cuda" if shutil.which("nvcc") else "cpu"
    return provider


def provider_env(provider: str) -> dict[str, str]:
    provider = resolve_provider(provider)
    common = {
        "USE_NINJA": "1",
        "BUILD_TEST": "0",
        "PYTORCH_BUILD_VERSION": "2.13.0+zipml",
        "PYTORCH_BUILD_NUMBER": "1",
    }
    if provider == "cpu":
        return {**common, "USE_CUDA": "0", "USE_ROCM": "0"}
    if provider == "rocm":
        root = rocm_root()
        assert_single_rocm_header_root(root)
        archs = os.environ.get("PYTORCH_ROCM_ARCH", "gfx1151")
        wavefront_flag = f"-D__AMDGCN_WAVEFRONT_SIZE={rocm_wavefront_size(archs)}"
        return with_cmake_prefix(
            {
                **common,
                "USE_CUDA": "0",
                "USE_ROCM": "1",
                "ROCM_HOME": root,
                "HIP_PATH": root,
                "HIP_ROOT_DIR": root,
                "PYTORCH_ROCM_ARCH": archs,
                "AMDGPU_TARGETS": os.environ.get("AMDGPU_TARGETS", archs),
                "GLOO_ROCM_ARCH": os.environ.get("GLOO_ROCM_ARCH", archs),
                "CMAKE_HIP_FLAGS": append_env_flags("CMAKE_HIP_FLAGS", wavefront_flag),
                "HIPFLAGS": append_env_flags("HIPFLAGS", wavefront_flag),
                "GLOO_HIP_FLAGS": append_env_flags("GLOO_HIP_FLAGS", wavefront_flag),
            },
            root,
        )
    if provider == "cuda":
        return {**common, "USE_CUDA": "1", "USE_ROCM": "0"}
    raise ValueError(f"unsupported PyTorch provider {provider!r}")


def prepare_source(source_root: Path, provider: str, py: Path, env: dict[str, str]) -> None:
    if provider != "rocm":
        return
    amd_build = source_root / "tools" / "amd_build" / "build_amd.py"
    if not amd_build.exists():
        raise RuntimeError(f"vendored PyTorch ROCm prep script is missing: {amd_build}")
    run(
        [
            str(py),
            str(amd_build),
            "--project-directory",
            str(source_root),
        ],
        cwd=source_root,
        env=env,
    )


def newest_wheel(wheelhouse: Path) -> Path:
    wheels = sorted(wheelhouse.glob("torch-*.whl"), key=lambda path: path.stat().st_mtime)
    if not wheels:
        raise RuntimeError(f"PyTorch build completed without producing a torch wheel in {wheelhouse}")
    return wheels[-1]


def runtime_requirements_path(runtime_root: Path) -> Path:
    path = runtime_root / "requirements-runtime.txt"
    path.write_text(
        "\n".join(
            [
                "filelock",
                "typing-extensions>=4.10.0",
                "setuptools>=77.0.3",
                "sympy>=1.13.3",
                "networkx>=2.5.1",
                "jinja2",
                "fsspec>=0.8.5",
                "numpy",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def validate(site_packages: Path, env: dict[str, str]) -> dict[str, Any]:
    script = """
import json
import pathlib
import numpy
import torch

origin = pathlib.Path(torch.__file__).resolve()
payload = {
    "torch_version": getattr(torch, "__version__", None),
    "torch_imported_from": str(origin),
    "numpy_version": getattr(numpy, "__version__", None),
    "cuda_available": bool(torch.cuda.is_available()),
    "hip_version": getattr(getattr(torch, "version", None), "hip", None),
}
print(json.dumps(payload, sort_keys=True))
"""
    validation_env = {
        **env,
        "PYTHONPATH": str(site_packages),
    }
    output = subprocess.check_output([sys.executable, "-S", "-c", script], env=validation_env, text=True)
    payload = json.loads(output)
    origin = Path(payload["torch_imported_from"]).resolve()
    site_root = site_packages.resolve()
    if origin != site_root and site_root not in origin.parents:
        raise RuntimeError(f"built torch imported outside vendored runtime: {origin}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(prog="zipml-pytorch-build")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--provider", choices=["auto", "cpu", "rocm", "cuda"], default="auto")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    source_root = repo_root / "pytorch"
    runtime_root = repo_root / ".zipml" / "pytorch-runtime"
    build_venv = runtime_root / "build-venv"
    wheelhouse = runtime_root / "wheelhouse"
    site_packages = runtime_root / "site-packages"
    manifest_path = runtime_root / "runtime.json"

    if not (source_root / "setup.py").exists():
        raise RuntimeError(f"vendored PyTorch source tree is missing setup.py: {source_root}")

    runtime_root.mkdir(parents=True, exist_ok=True)
    wheelhouse.mkdir(parents=True, exist_ok=True)
    if not python_exe(build_venv).exists():
        venv.EnvBuilder(with_pip=True, clear=False).create(build_venv)

    provider = resolve_provider(args.provider)
    py = python_exe(build_venv)
    env = {
        **os.environ,
        **provider_env(provider),
        "MAX_JOBS": str(max(1, args.jobs)),
        "PYTHONNOUSERSITE": "1",
    }
    run([str(py), "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"], cwd=repo_root, env=env)
    run([str(py), "-m", "pip", "install", "-r", str(source_root / "requirements-build.txt")], cwd=repo_root, env=env)
    run([str(py), "-m", "pip", "install", "-r", str(source_root / "requirements.txt")], cwd=repo_root, env=env)
    prepare_source(source_root, provider, py, env)
    run(
        [
            str(py),
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--wheel-dir",
            str(wheelhouse),
            str(source_root),
        ],
        cwd=repo_root,
        env=env,
    )

    wheel = newest_wheel(wheelhouse)
    if site_packages.exists():
        shutil.rmtree(site_packages)
    site_packages.mkdir(parents=True, exist_ok=True)
    run(
        [
            str(py),
            "-m",
            "pip",
            "install",
            "--target",
            str(site_packages),
            "-r",
            str(runtime_requirements_path(runtime_root)),
        ],
        cwd=repo_root,
        env=env,
    )
    run(
        [str(py), "-m", "pip", "install", "--no-deps", "--target", str(site_packages), str(wheel)],
        cwd=repo_root,
        env=env,
    )
    validation = validate(site_packages, env)
    manifest = {
        "schemaVersion": "zipml.vendor.pytorch.runtime.v0",
        "sourceRoot": str(source_root),
        "runtimeRoot": str(runtime_root),
        "sitePackages": str(site_packages),
        "wheel": str(wheel),
        "provider": provider,
        "jobs": max(1, args.jobs),
        **validation,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
