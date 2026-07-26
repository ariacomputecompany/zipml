from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Materialize a Qwen growth manifest as HF safetensors shards")
    parser.add_argument("--seed-model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-size-gb", type=float, default=1.0)
    parser.add_argument(
        "--new-capacity-init",
        choices=["zero", "normal"],
        default="zero",
        help="initialize dimensions outside the seed overlap; zero preserves the seed subspace",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    torch, safe_open, save_file = require_tensor_runtime()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seed_model = args.seed_model
    seed_dir = seed_model.parent
    out_dir = args.out_dir.resolve()
    max_shard_bytes = max(1, int(args.shard_size_gb * 1024**3))

    plan = materialization_plan(manifest, max_shard_bytes=max_shard_bytes)
    if args.dry_run:
        result = {"schema": "zipml.qwen_growth_materialization.v1", "dry_run": True, **plan}
        print_result(result, args.format)
        return 0

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    copy_hf_sidecars(seed_dir, out_dir)
    (out_dir / "config.json").write_text(
        json.dumps(manifest["target_config_full"], indent=2, sort_keys=True) + "\n"
        if "target_config_full" in manifest
        else json.dumps(manifest["target_config"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "growth_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    weight_map: dict[str, str] = {}
    total_bytes = 0
    written_tensors = 0
    with safe_open(str(seed_model), framework="pt", device="cpu") as source:
        source_keys = set(source.keys())
        for shard_index, shard_rows in enumerate(plan["shards"], start=1):
            tensors: dict[str, Any] = {}
            shard_name = f"model-{shard_index:05d}-of-{len(plan['shards']):05d}.safetensors"
            for row in shard_rows["tensors"]:
                source_name = row["source"]
                target_name = row["target"]
                if source_name not in source_keys:
                    raise KeyError(f"source tensor missing: {source_name}")
                source_tensor = source.get_tensor(source_name)
                target_tensor = grow_tensor(
                    torch,
                    row,
                    source_tensor,
                    new_capacity_init=args.new_capacity_init,
                )
                tensors[target_name] = target_tensor
                weight_map[target_name] = shard_name
                total_bytes += int(target_tensor.numel() * target_tensor.element_size())
                written_tensors += 1
            save_file(tensors, out_dir / shard_name, metadata={"format": "pt"})
            del tensors

    index = {
        "metadata": {
            "total_size": total_bytes,
            "zipml_growth_schema": manifest["schema"],
            "zipml_growth_position": manifest["position"],
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result = {
        "schema": "zipml.qwen_growth_materialization.v1",
        "dry_run": False,
        "out_dir": str(out_dir),
        "seed_model": str(seed_model.resolve()),
        "shards": len(plan["shards"]),
        "tensors": written_tensors,
        "total_size": total_bytes,
        "new_capacity_init": args.new_capacity_init,
        "index": str(out_dir / "model.safetensors.index.json"),
    }
    (out_dir / "materialization_report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print_result(result, args.format)
    return 0


def require_tensor_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch  # type: ignore
        from safetensors import safe_open  # type: ignore
        from safetensors.torch import save_file  # type: ignore
    except Exception as exc:  # pragma: no cover - exercised by operator env
        raise RuntimeError(
            "materialization requires torch and safetensors; run with "
            "PYTHONPATH=python:.zipml/pytorch-runtime/site-packages"
        ) from exc
    return torch, safe_open, save_file


def materialization_plan(manifest: dict[str, Any], *, max_shard_bytes: int) -> dict[str, Any]:
    rows = list(manifest["tensor_mapping"])
    shards: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    current_bytes = 0
    for row in rows:
        tensor_bytes = tensor_nbytes(row["target_shape"])
        if current and current_bytes + tensor_bytes > max_shard_bytes:
            shards.append({"bytes": current_bytes, "tensors": current})
            current = []
            current_bytes = 0
        current.append(row)
        current_bytes += tensor_bytes
    if current:
        shards.append({"bytes": current_bytes, "tensors": current})
    return {
        "planned_tensors": len(rows),
        "planned_total_size": sum(tensor_nbytes(row["target_shape"]) for row in rows),
        "max_shard_bytes": max_shard_bytes,
        "shards": shards,
    }


def tensor_nbytes(shape: list[int], *, dtype_bytes: int = 2) -> int:
    return math.prod(int(dim) for dim in shape) * dtype_bytes


def grow_tensor(
    torch: Any,
    row: dict[str, Any],
    source: Any,
    *,
    new_capacity_init: str = "zero",
) -> Any:
    target_shape = tuple(int(dim) for dim in row["target_shape"])
    target = initial_tensor(
        torch,
        row["target"],
        target_shape,
        source.dtype,
        new_capacity_init=new_capacity_init,
    )
    slices = tuple(slice(0, int(dim)) for dim in row["overlap_copy_shape"])
    target[slices] = source[slices].to(dtype=target.dtype)
    if is_extra_transformer_layer(row):
        target.zero_()
        if row["target"].endswith("norm.weight") or "layernorm.weight" in row["target"]:
            target.fill_(1)
    return target.contiguous()


def initial_tensor(
    torch: Any,
    name: str,
    shape: tuple[int, ...],
    dtype: Any,
    *,
    new_capacity_init: str = "zero",
) -> Any:
    if name.endswith("norm.weight") or "layernorm.weight" in name:
        return torch.ones(shape, dtype=dtype)
    if name.endswith(".bias") or new_capacity_init == "zero":
        return torch.zeros(shape, dtype=dtype)
    if new_capacity_init != "normal":
        raise ValueError(f"unsupported new capacity initializer: {new_capacity_init}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(stable_seed(name))
    tensor = torch.empty(shape, dtype=torch.float32)
    tensor.normal_(mean=0.0, std=0.02, generator=generator)
    return tensor.to(dtype=dtype)


def is_extra_transformer_layer(row: dict[str, Any]) -> bool:
    target = str(row["target"])
    source = str(row["source"])
    target_prefix = ".".join(target.split(".")[:3])
    source_prefix = ".".join(source.split(".")[:3])
    return target.startswith("model.layers.") and source.startswith("model.layers.") and target_prefix != source_prefix


def stable_seed(name: str) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def copy_hf_sidecars(seed_dir: Path, out_dir: Path) -> None:
    for path in seed_dir.iterdir():
        if path.name in {"config.json", "model.safetensors", "model.safetensors.index.json"}:
            continue
        if path.name.startswith("model-") and path.suffix == ".safetensors":
            continue
        if path.is_file() or path.is_symlink():
            shutil.copy2(path, out_dir / path.name, follow_symlinks=True)


def print_result(result: dict[str, Any], output_format: str) -> None:
    if output_format == "json":
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print("Qwen growth materialization")
    for key, value in result.items():
        if key != "shards" or isinstance(value, int):
            print(f"{key}: {value}")


if __name__ == "__main__":
    raise SystemExit(main())
