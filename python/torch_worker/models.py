from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

from .common import optional_env, required_env

JsonDict: TypeAlias = dict[str, Any]


@dataclass(slots=True)
class WorkerPaths:
    home: Path
    control_dir: Path
    requests_dir: Path
    responses_dir: Path
    heartbeat_path: Path
    health_path: Path
    metrics_path: Path
    terminal_state_path: Path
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
            terminal_state_path=Path(required_env("ZIPML_WORKER_TERMINAL_STATE_PATH")),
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
    processed_items: int = 0
    started_at: str | None = None
    metadata: JsonDict = field(default_factory=dict)


@dataclass(slots=True)
class TrainingAssignmentBootstrap:
    worker_id: str
    job: JsonDict
    lease: JsonDict
    artifact_root: Path
    startup_request: JsonDict | None = None

    @classmethod
    def from_env(cls) -> "TrainingAssignmentBootstrap | None":
        path = optional_env("ZIPML_TRAINER_BOOTSTRAP_PATH")
        if path is None:
            return None
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            worker_id=str(payload["worker_id"]),
            job=dict(payload["job"]),
            lease=dict(payload["lease"]),
            artifact_root=Path(payload["artifact_root"]),
            startup_request=(
                dict(payload["startup_request"])
                if payload.get("startup_request") is not None
                else None
            ),
        )


@dataclass(slots=True)
class WorkerRpcRequest:
    request_id: str
    method: str
    session_id: str | None
    payload: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> "WorkerRpcRequest":
        return cls(
            request_id=str(payload["request_id"]),
            method=str(payload["method"]),
            session_id=(
                None
                if payload.get("session_id") is None
                else str(payload["session_id"])
            ),
            payload=dict(payload.get("payload") or {}),
        )


@dataclass(slots=True)
class WorkerRpcError:
    code: str
    message: str
    retriable: bool

    def to_json(self) -> JsonDict:
        return {
            "code": self.code,
            "message": self.message,
            "retriable": self.retriable,
        }


@dataclass(slots=True)
class WorkerRpcResponse:
    request_id: str
    success: bool
    payload: JsonDict | None
    error: WorkerRpcError | None

    def to_json(self) -> JsonDict:
        return {
            "request_id": self.request_id,
            "success": self.success,
            "payload": self.payload,
            "error": None if self.error is None else self.error.to_json(),
        }


@dataclass(slots=True)
class SftSessionState:
    session: WorkerSession
    assets: JsonDict
    config: JsonDict
    trainer_state: JsonDict
    gradients: JsonDict
    token_to_id: dict[str, int]
    base_weights: Any
    dataset_cache: dict[Path, list[dict[str, str]]] = field(default_factory=dict)


@dataclass(slots=True)
class PreferenceSessionState:
    session: WorkerSession
    artifact_root: Path
    method: str
    optimizer_steps: int = 0
    policy_bias: float = 0.0
    first_moment: float = 0.0
    second_moment: float = 0.0
    pending_gradient: float = 0.0
    windows_processed: int = 0
    checkpoint_registry: dict[str, JsonDict] = field(default_factory=dict)


@dataclass(slots=True)
class RlSessionState:
    session: WorkerSession
    assets: JsonDict
    config: JsonDict
    snapshot: JsonDict
    checkpoints: dict[str, JsonDict] = field(default_factory=dict)
