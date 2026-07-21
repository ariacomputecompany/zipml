#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "python"))
    from torch_worker.vendored_pytorch import (  # noqa: PLC0415
        torch_is_available,
        vendored_pytorch_runtime,
    )

    runtime = vendored_pytorch_runtime()
    payload = runtime.to_json()
    payload["torch_available"] = torch_is_available()
    if torch_is_available():
        import torch  # type: ignore  # noqa: PLC0415

        payload["torch_version"] = getattr(torch, "__version__", None)
        payload["cuda_available"] = bool(torch.cuda.is_available())
        payload["hip_version"] = getattr(getattr(torch, "version", None), "hip", None)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
