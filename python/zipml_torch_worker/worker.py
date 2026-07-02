from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


@dataclass(slots=True)
class WorkerPaths:
    home: Path
    control_dir: Path
    requests_dir: Path
    responses_dir: Path
    heartbeat_path: Path
    health_path: Path
    metrics_path: Path
    checkpoints_dir: Path

    @classmethod
    def from_env(cls) -> "WorkerPaths":
        return cls(
            home=Path(required_env("ZIPML_HOME")),
            control_dir=Path(required_env("ZIPML_WORKER_CONTROL_DIR")),
            requests_dir=Path(required_env("ZIPML_WORKER_REQUESTS_DIR")),
            responses_dir=Path(required_env("ZIPML_WORKER_RESPONSES_DIR")),
            heartbeat_path=Path(required_env("ZIPML_WORKER_HEARTBEAT_PATH")),
            health_path=Path(required_env("ZIPML_WORKER_HEALTH_PATH")),
            metrics_path=Path(required_env("ZIPML_WORKER_METRICS_PATH")),
            checkpoints_dir=Path(required_env("ZIPML_WORKER_CHECKPOINTS_DIR")),
        )

    def ensure(self) -> None:
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.responses_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class WorkerSession:
    session_id: str
    runtime_family: str
    model_ref: str | None = None
    checkpoint_path: str | None = None
    optimizer_step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing required environment variable {name}")
    return value


class TrainerWorkerRuntime:
    def __init__(
        self,
        *,
        worker_id: str,
        runtime_family: str,
        protocol: str,
        paths: WorkerPaths,
    ) -> None:
        self.worker_id = worker_id
        self.runtime_family = runtime_family
        self.protocol = protocol
        self.paths = paths
        self.sessions: dict[str, WorkerSession] = {}
        self.should_exit = False

    def write_heartbeat(self) -> None:
        atomic_json_write(
            self.paths.heartbeat_path,
            {
                "observed_at": utc_now(),
                "queue_depth": 0,
                "inflight_samples": len(self.sessions),
                "drained": False,
            },
        )

    def health_payload(self) -> dict[str, Any]:
        status = "ready"
        try:
            import torch  # type: ignore
        except Exception:
            torch_version = None
            cuda_available = False
            status = "degraded_missing_torch"
        else:
            torch_version = getattr(torch, "__version__", None)
            cuda_available = bool(torch.cuda.is_available())
        payload = {
            "backend": "pytorch_worker",
            "runtime_family": self.runtime_family,
            "framework": "pytorch",
            "runtime_manager": "uv",
            "protocol": self.protocol,
            "status": status,
            "torch_version": torch_version,
            "cuda_available": cuda_available,
        }
        atomic_json_write(self.paths.health_path, payload)
        return payload

    def run(self, poll_interval_ms: int) -> int:
        self.paths.ensure()
        self.health_payload()
        self.write_heartbeat()
        while not self.should_exit:
            self.process_pending_requests()
            self.write_heartbeat()
            time.sleep(max(poll_interval_ms, 10) / 1000.0)
        return 0

    def process_pending_requests(self) -> None:
        for request_path in sorted(self.paths.requests_dir.glob("*.json")):
            response_path = self.paths.responses_dir / request_path.name
            if response_path.exists():
                continue
            request = json.loads(request_path.read_text(encoding="utf-8"))
            response = self.handle_request(request)
            atomic_json_write(response_path, response)

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        request_id = str(request["request_id"])
        method = str(request["method"])
        session_id = request.get("session_id")
        payload = request.get("payload") or {}

        try:
            if method == "health_check":
                return self._ok(request_id, self.health_payload())
            if method == "start_session":
                return self._ok(request_id, self._start_session(session_id, payload))
            if method == "restore_checkpoint":
                return self._ok(request_id, self._restore_checkpoint(session_id, payload))
            if method == "finish_optimizer_step":
                return self._ok(request_id, self._finish_optimizer_step(session_id, payload))
            if method == "write_checkpoint":
                return self._ok(request_id, self._write_checkpoint(session_id, payload))
            if method == "publish_metrics":
                return self._ok(request_id, self._publish_metrics(session_id, payload))
            if method == "shutdown":
                self.should_exit = True
                return self._ok(request_id, {"status": "shutting_down"})
            return self._error(
                request_id,
                code="method_not_implemented",
                message=f"{method} is not implemented in the internal PyTorch worker yet",
                retriable=False,
            )
        except Exception as exc:
            return self._error(
                request_id,
                code="worker_request_failed",
                message=str(exc),
                retriable=False,
            )

    def _start_session(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        resolved_session_id = session_id or payload.get("session_id")
        if not resolved_session_id:
            raise ValueError("start_session requires session_id")
        session = WorkerSession(
            session_id=str(resolved_session_id),
            runtime_family=str(payload.get("runtime_family") or self.runtime_family),
            model_ref=payload.get("model_ref"),
            metadata=dict(payload.get("metadata") or {}),
        )
        self.sessions[session.session_id] = session
        return {
            "session_id": session.session_id,
            "runtime_family": session.runtime_family,
            "model_ref": session.model_ref,
        }

    def _restore_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        session = self._require_session(session_id)
        checkpoint_path = Path(str(payload.get("checkpoint_path") or "")).expanduser()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint_path does not exist: {checkpoint_path}")
        session.checkpoint_path = str(checkpoint_path)
        session.metadata["restore_target"] = payload.get("restore_target")
        return {
            "session_id": session.session_id,
            "checkpoint_path": session.checkpoint_path,
        }

    def _finish_optimizer_step(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        session = self._require_session(session_id)
        increment = int(payload.get("steps", 1))
        if increment <= 0:
            raise ValueError("steps must be positive")
        session.optimizer_step += increment
        return {
            "session_id": session.session_id,
            "optimizer_step": session.optimizer_step,
        }

    def _write_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        session = self._require_session(session_id)
        checkpoint_id = str(payload.get("checkpoint_id") or "").strip()
        if not checkpoint_id:
            raise ValueError("write_checkpoint requires checkpoint_id")
        checkpoint_path = self.paths.checkpoints_dir / f"{checkpoint_id}.json"
        checkpoint_payload = {
            "checkpoint_id": checkpoint_id,
            "session_id": session.session_id,
            "runtime_family": session.runtime_family,
            "model_ref": session.model_ref,
            "optimizer_step": session.optimizer_step,
            "saved_at": utc_now(),
            "metadata": dict(payload.get("metadata") or {}),
        }
        atomic_json_write(checkpoint_path, checkpoint_payload)
        session.checkpoint_path = str(checkpoint_path)
        return {
            "session_id": session.session_id,
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": str(checkpoint_path),
        }

    def _publish_metrics(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        session = self._require_session(session_id)
        metrics_payload = {
            "session_id": session.session_id,
            "published_at": utc_now(),
            "metrics": payload.get("metrics") or {},
        }
        atomic_json_write(self.paths.metrics_path, metrics_payload)
        return metrics_payload

    def _require_session(self, session_id: str | None) -> WorkerSession:
        if not session_id:
            raise ValueError("request requires session_id")
        try:
            return self.sessions[session_id]
        except KeyError as exc:
            raise ValueError(f"unknown session_id {session_id}") from exc

    @staticmethod
    def _ok(request_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "success": True,
            "payload": payload,
            "error": None,
        }

    @staticmethod
    def _error(
        request_id: str, *, code: str, message: str, retriable: bool
    ) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "success": False,
            "payload": None,
            "error": {
                "code": code,
                "message": message,
                "retriable": retriable,
            },
        }


def build_runtime() -> TrainerWorkerRuntime:
    paths = WorkerPaths.from_env()
    return TrainerWorkerRuntime(
        worker_id=required_env("ZIPML_WORKER_ID"),
        runtime_family=required_env("ZIPML_RUNTIME_FAMILY"),
        protocol=required_env("ZIPML_TRAINER_PROTOCOL"),
        paths=paths,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="zipml_torch_worker")
    parser.add_argument("--poll-interval-ms", type=int, default=100)
    args = parser.parse_args(argv)
    try:
        runtime = build_runtime()
        return runtime.run(args.poll_interval_ms)
    except Exception as exc:
        print(f"zipml_torch_worker failed: {exc}", file=sys.stderr)
        return 1

