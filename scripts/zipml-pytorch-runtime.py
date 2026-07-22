#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(prog="zipml-pytorch-runtime")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--site-packages", type=Path)
    args = parser.parse_args()
    if args.source_root is not None:
        os.environ["ZIPML_PYTORCH_SOURCE_ROOT"] = str(args.source_root.resolve())
    if args.runtime_root is not None:
        os.environ["ZIPML_PYTORCH_RUNTIME_ROOT"] = str(args.runtime_root.resolve())
    if args.site_packages is not None:
        os.environ["ZIPML_PYTORCH_SITE_PACKAGES"] = str(args.site_packages.resolve())
    sys.path.insert(0, str(repo_root / "python"))
    from torch_worker.vendored_pytorch import require_torch, vendored_pytorch_runtime  # noqa: PLC0415

    runtime = vendored_pytorch_runtime()
    payload = runtime.to_json()
    payload["torch_available"] = bool(payload["active"] and payload["built_extension"])
    if payload["torch_available"]:
        torch = require_torch()
        payload["torch_version"] = getattr(torch, "__version__", None)
        payload["cuda_available"] = bool(torch.cuda.is_available())
        payload["hip_version"] = getattr(getattr(torch, "version", None), "hip", None)
    else:
        payload["cuda_available"] = False
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
