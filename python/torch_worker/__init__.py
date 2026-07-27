from .models import WorkerPaths, WorkerSession
from .runtime import TrainerWorkerRuntime

__all__ = [
    "TrainerWorkerRuntime",
    "WorkerPaths",
    "WorkerSession",
    "build_runtime",
    "main",
]


def __getattr__(name: str):
    if name in {"build_runtime", "main"}:
        from . import cli

        return getattr(cli, name)
    raise AttributeError(name)
