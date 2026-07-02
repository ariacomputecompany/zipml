from __future__ import annotations

import argparse
import sys

from .common import required_env
from .models import WorkerPaths
from .runtime import TrainerWorkerRuntime


def build_runtime() -> TrainerWorkerRuntime:
    paths = WorkerPaths.from_env()
    return TrainerWorkerRuntime(
        worker_id=required_env("ZIPML_WORKER_ID"),
        runtime_family=required_env("ZIPML_RUNTIME_FAMILY"),
        protocol=required_env("ZIPML_TRAINER_PROTOCOL"),
        runtime_generation=required_env("ZIPML_RUNTIME_GENERATION"),
        worker_version=required_env("ZIPML_RUNTIME_VERSION"),
        paths=paths,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="torch_worker")
    parser.add_argument("--poll-interval-ms", type=int, default=100)
    args = parser.parse_args(argv)
    try:
        runtime = build_runtime()
        return runtime.run(args.poll_interval_ms)
    except Exception as exc:
        print(f"torch_worker failed: {exc}", file=sys.stderr)
        return 1
