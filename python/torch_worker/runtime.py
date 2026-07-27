from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from .common import atomic_json_write, require_torch, utc_now
from .models import (
    JsonDict,
    PreferencePublishMetricsPayload,
    PreferenceRestoreCheckpointPayload,
    PreferenceRunWindowPayload,
    PreferenceSessionState,
    PreferenceStartSessionPayload,
    PreferenceWriteCheckpointPayload,
    RlPublishExportPayload,
    RlPublishPolicyPayload,
    RlRestoreCheckpointPayload,
    RlRunUpdatePayload,
    RlSessionState,
    RlStartSessionPayload,
    RlWriteCheckpointPayload,
    RolloutActivatePolicyPayload,
    RolloutBuildLearnerHandoffPayload,
    RolloutGenerateBatchPayload,
    RolloutRefreshWeightsPayload,
    RolloutRewardBatchPayload,
    RolloutSessionState,
    RolloutStartSessionPayload,
    RolloutVerifyBatchPayload,
    SftEvaluateWindowPayload,
    SftPublishExportPayload,
    SftRestoreCheckpointPayload,
    SftRunWindowPayload,
    SftSessionState,
    SftStartSessionPayload,
    SftWriteCheckpointPayload,
    TrainerWorkerEnvelope,
    TrainerWorkerKind,
    TrainingAssignmentBootstrap,
    WorkerPaths,
    WorkerRpcError,
    WorkerRpcRequest,
    WorkerRpcResponse,
    WorkerSession,
)
from .preference import PreferenceBackend
from .rl import RlBackend
from .rollout import RolloutBackend
from .sft import SftBackend
from .torch_ops import available_execution_targets, cuda_available, torch_version
from .vendored_pytorch import vendored_pytorch_runtime


class TrainerWorkerRuntime:
    def __init__(
        self,
        *,
        worker_id: str,
        runtime_family: str,
        protocol: str,
        runtime_generation: str,
        worker_version: str,
        paths: WorkerPaths,
    ) -> None:
        self.worker_id = worker_id
        self.runtime_family = runtime_family
        self.protocol = protocol
        self.runtime_generation = runtime_generation
        self.worker_version = worker_version
        self.paths = paths
        self.sessions: dict[str, WorkerSession] = {}
        self.sft_sessions: dict[str, SftSessionState] = {}
        self.preference_sessions: dict[str, PreferenceSessionState] = {}
        self.rl_sessions: dict[str, RlSessionState] = {}
        self.rollout_sessions: dict[str, RolloutSessionState] = {}
        self.should_exit = False
        self.bootstrap = TrainingAssignmentBootstrap.from_env()
        self.sft = SftBackend(self)
        self.preference = PreferenceBackend(self)
        self.rl = RlBackend(self)
        self.rollout = RolloutBackend(self)

    def write_heartbeat(self) -> None:
        atomic_json_write(
            self.paths.heartbeat_path,
            {
                "observed_at": utc_now(),
                "runtime_generation": self.runtime_generation,
                "queue_depth": 0,
                "inflight_samples": len(self.sessions),
                "drained": False,
            },
        )

    def health_payload(self) -> JsonDict:
        status = "ready"
        require_torch()
        resolved_torch_version = torch_version()
        resolved_cuda_available = cuda_available()
        execution_payload: JsonDict | None = None
        rollout_runtime_payload: JsonDict | None = None
        pytorch_runtime = vendored_pytorch_runtime()
        payload: JsonDict = {
            "worker_id": self.worker_id,
            "backend": "pytorch_worker",
            "runtime_family": self.runtime_family,
            "framework": "pytorch",
            "runtime_manager": "uv",
            "protocol": self.protocol,
            "runtime_generation": self.runtime_generation,
            "worker_version": self.worker_version,
            "status": status,
            "torch_version": resolved_torch_version,
            "cuda_available": resolved_cuda_available,
            "pytorch_runtime": pytorch_runtime.to_json(),
            "capabilities": self._capabilities_payload(),
        }
        if self.runtime_family == "rollout":
            session_id = self.current_session_id()
            if session_id is not None and session_id in self.rollout_sessions:
                rollout_runtime_payload = self.rollout.inspect_runtime(session_id)
                execution_payload = dict(
                    cast(
                        JsonDict,
                        rollout_runtime_payload.get("execution_surface") or {},
                    )
                )
        if execution_payload is not None:
            payload["execution"] = execution_payload
        if rollout_runtime_payload is not None:
            payload["rollout_runtime"] = rollout_runtime_payload
        atomic_json_write(self.paths.health_path, payload)
        return payload

    def _capabilities_payload(self) -> JsonDict:
        execution_targets = self._supported_execution_targets()
        runtime_family = self.runtime_family
        payload: JsonDict = {
            "supported_runtime_families": [runtime_family],
            "supported_worker_kinds": [runtime_family],
            "supported_execution_targets": execution_targets,
            "supported_precisions": self._supported_precisions(runtime_family),
            "supported_precision_recipes": self._supported_precision_recipes(runtime_family),
            "supported_dtypes": self._supported_precisions(runtime_family),
            "supported_model_families": self._supported_model_families(runtime_family),
            "supports_generation": runtime_family == "rollout",
            "supports_training": runtime_family in {"sft", "preference", "rl"},
            "supports_hot_refit": runtime_family == "rollout",
            "supports_checkpoint_import": runtime_family in {"sft", "preference", "rl"},
            "supports_checkpoint_export": runtime_family in {"sft", "preference", "rl"},
            "max_tested_context_length": (
                64 if runtime_family == "rollout" else None
            ),
            "process_model": "separate_supervised_process",
        }
        return payload

    @staticmethod
    def _supported_precisions(runtime_family: str) -> list[str]:
        if runtime_family in {"rollout", "sft", "rl"}:
            return ["float32", "float16", "bfloat16"]
        return ["float32"]

    @staticmethod
    def _supported_precision_recipes(runtime_family: str) -> list[str]:
        if runtime_family in {"rollout", "sft", "rl"}:
            return ["float32", "fp16", "bf16"]
        return ["float32"]

    @staticmethod
    def _supported_model_families(runtime_family: str) -> list[str]:
        if runtime_family in {"sft", "rl"}:
            return ["decoder_only_transformer_v1", "hf_causal_lm"]
        if runtime_family in {"rollout", "preference"}:
            return ["decoder_only_transformer_v1"]
        return []

    def _supported_execution_targets(self) -> list[str]:
        if self.runtime_family == "rollout":
            require_torch()
            return available_execution_targets()
        if self.runtime_family in {"sft", "rl"}:
            require_torch()
            return available_execution_targets()
        return ["cpu"]

    def run(self, poll_interval_ms: int) -> int:
        self.paths.ensure()
        try:
            self.recover_persisted_rollout_state()
            self.initialize_from_bootstrap()
            self.health_payload()
            self.publish_runtime_metrics()
            self.write_heartbeat()
            while not self.should_exit:
                self.process_pending_requests()
                self.publish_runtime_metrics()
                self.write_heartbeat()
                time.sleep(max(poll_interval_ms, 10) / 1000.0)
            self.write_terminal_state(
                status="completed",
                message="trainer worker shutdown acknowledged",
            )
            return 0
        except Exception as exc:
            self.write_terminal_state(status="failed", error=str(exc))
            raise

    def current_session_id(self) -> str | None:
        if not self.sessions:
            return None
        return next(iter(self.sessions))

    def recover_persisted_rollout_state(self) -> None:
        if self.runtime_family != "rollout" or self.sessions:
            return
        path = self.paths.rollout_state_path
        if not path.exists():
            return
        payload = cast(
            JsonDict, json.loads(path.read_text(encoding="utf-8"))
        )
        if str(payload.get("runtime_family") or "") != "rollout":
            raise ValueError("persisted rollout state has incompatible runtime_family")
        persisted_worker_id = str(payload.get("worker_id") or "").strip()
        if persisted_worker_id and persisted_worker_id != self.worker_id:
            raise ValueError(
                "persisted rollout state belongs to a different worker_id "
                f"{persisted_worker_id}"
            )
        session_state = RolloutSessionState.from_json(dict(payload["rollout_session"]))
        session_state.session.metadata["recovered_from_persisted_state"] = True
        self.sessions[session_state.session.session_id] = session_state.session
        self.rollout_sessions[session_state.session.session_id] = session_state

    def initialize_from_bootstrap(self) -> None:
        if self.bootstrap is None or self.sessions:
            return
        if self.bootstrap.startup_request is not None:
            request = dict(self.bootstrap.startup_request)
            request.setdefault("request_id", "bootstrap-startup")
            if "payload" not in request:
                raise ValueError("bootstrap startup request must include payload")
            response = self.handle_request(request)
            if not response["success"]:
                error_payload = response.get("error")
                error_message = "unknown error"
                if isinstance(error_payload, dict) and "message" in error_payload:
                    message_value = cast(object, error_payload["message"])
                    error_message = f"{message_value}"
                raise ValueError(
                    f"bootstrap startup request failed: {error_message}"
                )
            return
        session_id = str(self.bootstrap.lease["session"]["session_id"])
        self._start_session(
            session_id,
            {
                "session_id": session_id,
                "runtime_family": self.runtime_family,
                "model_ref": self.bootstrap.job["model_version_id"],
                "metadata": {
                    "job_id": self.bootstrap.job["job_id"],
                    "network_id": self.bootstrap.job["network_id"],
                    "lease_id": self.bootstrap.lease["lease_id"],
                    "worker_id": self.bootstrap.worker_id,
                    "workload_kind": self.bootstrap.job["workload_kind"],
                    "role": self.bootstrap.lease["active_segment"]["role"],
                    "artifact_root": str(self.bootstrap.artifact_root),
                },
            },
        )

    def publish_runtime_metrics(self) -> None:
        session_id = self.current_session_id()
        if session_id is None:
            return
        session = self.sessions[session_id]
        elapsed_ms = 0
        if session.started_at is not None:
            started_at = datetime.fromisoformat(session.started_at.replace("Z", "+00:00"))
            elapsed_ms = max(
                0,
                int((datetime.now(UTC) - started_at).total_seconds() * 1000.0),
            )
        atomic_json_write(
            self.paths.metrics_path,
            {
                "session_id": session.session_id,
                "published_at": utc_now(),
                "metrics": {
                    "processed_items": session.processed_items,
                    "execution_time_ms": elapsed_ms,
                    "output": {
                        "state": "running",
                        "worker_id": self.worker_id,
                        "runtime_family": session.runtime_family,
                        "optimizer_step": session.optimizer_step,
                        "recovered_from_persisted_state": bool(
                            session.metadata.get("recovered_from_persisted_state")
                        ),
                    },
                },
            },
        )
        if session.runtime_family == "rollout" and session.session_id in self.rollout_sessions:
            metrics_payload = cast(
                JsonDict, json.loads(self.paths.metrics_path.read_text(encoding="utf-8"))
            )
            metrics_payload["metrics"]["output"]["rollout_runtime"] = (
                self.rollout.inspect_runtime(session.session_id)
            )
            atomic_json_write(self.paths.metrics_path, metrics_payload)

    def persist_rollout_state(self, session_id: str) -> None:
        if self.runtime_family != "rollout":
            return
        try:
            state = self.rollout_sessions[session_id]
        except KeyError as exc:
            raise ValueError(
                f"cannot persist unknown rollout session_id {session_id}"
            ) from exc
        atomic_json_write(
            self.paths.rollout_state_path,
            {
                "worker_id": self.worker_id,
                "runtime_family": "rollout",
                "runtime_generation": self.runtime_generation,
                "worker_version": self.worker_version,
                "persisted_at": utc_now(),
                "rollout_session": state.to_json(),
            },
        )

    def write_terminal_state(
        self,
        *,
        status: str,
        message: str | None = None,
        error: str | None = None,
    ) -> None:
        atomic_json_write(
            self.paths.terminal_state_path,
            {
                "status": status,
                "observed_at": utc_now(),
                "session_id": self.current_session_id(),
                "message": message,
                "error": error,
            },
        )

    def process_pending_requests(self) -> None:
        for request_path in sorted(self.paths.requests_dir.glob("*.json")):
            response_path = self.paths.responses_dir / request_path.name
            if response_path.exists():
                continue
            request = WorkerRpcRequest.from_json(
                json.loads(request_path.read_text(encoding="utf-8"))
            )
            response = self.dispatch_request(request)
            atomic_json_write(response_path, response.to_json())
            request_path.unlink(missing_ok=True)

    def handle_request(self, request: JsonDict) -> JsonDict:
        envelope = dict(request)
        envelope.setdefault("protocol", self.protocol)
        envelope.setdefault("runtime_generation", self.runtime_generation)
        return self.dispatch_request(WorkerRpcRequest.from_json(envelope)).to_json()

    def dispatch_request(self, request: WorkerRpcRequest) -> WorkerRpcResponse:
        if request.protocol != self.protocol:
            return self._error(
                request.request_id,
                code="protocol_mismatch",
                message=(
                    f"request protocol {request.protocol} does not match worker protocol "
                    f"{self.protocol}"
                ),
                retriable=False,
            )
        if request.runtime_generation != self.runtime_generation:
            return self._error(
                request.request_id,
                code="runtime_generation_mismatch",
                message=(
                    "request runtime_generation "
                    f"{request.runtime_generation} does not match worker runtime_generation "
                    f"{self.runtime_generation}"
                ),
                retriable=False,
            )
        handler = self._request_handlers().get(request.method)
        if handler is None:
            return self._error(
                request.request_id,
                code="method_not_implemented",
                message=(
                    f"{request.method} is not implemented in the internal PyTorch worker yet"
                ),
                retriable=False,
            )

        try:
            return self._ok(
                request.request_id,
                handler(request.session_id, request.payload),
            )
        except Exception as exc:
            return self._error(
                request.request_id,
                code="worker_request_failed",
                message=str(exc),
                retriable=False,
            )

    def _request_handlers(
        self,
    ) -> dict[str, Callable[[str | None, JsonDict], JsonDict]]:
        return {
            "health_check": self._health_request,
            "start_session": self._start_session,
            "activate_rollout_policy": self._activate_rollout_policy,
            "inspect_rollout_runtime": self._inspect_rollout_runtime,
            "release_rollout_memory": self._release_rollout_memory,
            "restore_checkpoint": self._restore_checkpoint,
            "resume_rollout_memory": self._resume_rollout_memory,
            "refresh_rollout_weights": self._refresh_rollout_weights,
            "run_sft_window": self._run_sft_window,
            "evaluate_sft_window": self._evaluate_sft_window,
            "generate_rollout_batch": self._generate_rollout_batch,
            "score_rollout_rewards": self._score_rollout_rewards,
            "verify_rollout_batch": self._verify_rollout_batch,
            "build_rollout_handoff": self._build_rollout_handoff,
            "run_preference_window": self._run_preference_window,
            "run_rl_update": self._run_rl_update,
            "write_checkpoint": self._write_checkpoint,
            "publish_export": self._publish_export,
            "publish_metrics": self._publish_metrics,
            "publish_policy": self._publish_policy,
            "shutdown": self._shutdown_request,
        }

    def _health_request(self, _session_id: str | None, _payload: JsonDict) -> JsonDict:
        return self.health_payload()

    def _shutdown_request(self, _session_id: str | None, _payload: JsonDict) -> JsonDict:
        self.should_exit = True
        self.write_terminal_state(
            status="completed",
            message="trainer worker shutdown acknowledged",
        )
        return {"status": "shutting_down"}

    def _start_session(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._trainer_payload(payload)
        if trainer_payload is not None:
            if trainer_payload.trainer_kind == "sft":
                return self.sft.start_session(
                    SftStartSessionPayload.from_json(trainer_payload.require_kind("sft"))
                )
            if trainer_payload.trainer_kind == "preference":
                return self.preference.start_session(
                    PreferenceStartSessionPayload.from_json(
                        trainer_payload.require_kind("preference")
                    )
                )
            if trainer_payload.trainer_kind == "rollout":
                return self.rollout.start_session(
                    RolloutStartSessionPayload.from_json(
                        trainer_payload.require_kind("rollout")
                    )
                )
            return self.rl.start_session(
                RlStartSessionPayload.from_json(trainer_payload.require_kind("rl"))
            )

        resolved_session_id = session_id or payload.get("session_id")
        if not resolved_session_id:
            raise ValueError("start_session requires session_id")
        session = WorkerSession(
            session_id=str(resolved_session_id),
            runtime_family=str(payload.get("runtime_family") or self.runtime_family),
            model_ref=payload.get("model_ref"),
            started_at=utc_now(),
            metadata=dict(payload.get("metadata") or {}),
        )
        self.sessions[session.session_id] = session
        return {
            "session_id": session.session_id,
            "runtime_family": session.runtime_family,
            "model_ref": session.model_ref,
        }

    def _restore_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._trainer_payload(payload)
        if trainer_payload is not None:
            if trainer_payload.trainer_kind == "sft":
                return self.sft.restore_checkpoint(
                    session_id,
                    SftRestoreCheckpointPayload.from_json(trainer_payload.require_kind("sft")),
                )
            if trainer_payload.trainer_kind == "preference":
                return self.preference.restore_checkpoint(
                    session_id,
                    PreferenceRestoreCheckpointPayload.from_json(
                        trainer_payload.require_kind("preference")
                    ),
                )
            return self.rl.restore_checkpoint(
                session_id,
                RlRestoreCheckpointPayload.from_json(trainer_payload.require_kind("rl")),
            )

        session = self.require_session(session_id)
        checkpoint_path = Path(str(payload.get("checkpoint_path") or "")).expanduser()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint_path does not exist: {checkpoint_path}")
        session.checkpoint_path = str(checkpoint_path)
        session.metadata["restore_target"] = payload.get("restore_target")
        return {
            "session_id": session.session_id,
            "checkpoint_path": session.checkpoint_path,
        }

    def _activate_rollout_policy(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.activate_policy(
            session_id,
            RolloutActivatePolicyPayload.from_json(trainer_payload),
        )

    def _inspect_rollout_runtime(
        self, session_id: str | None, payload: JsonDict
    ) -> JsonDict:
        _ = self._require_trainer_payload(payload, "rollout")
        return self.rollout.inspect_runtime(session_id)

    def _release_rollout_memory(
        self, session_id: str | None, payload: JsonDict
    ) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.release_memory(session_id, trainer_payload)

    def _resume_rollout_memory(
        self, session_id: str | None, payload: JsonDict
    ) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.resume_memory(session_id, trainer_payload)

    def _refresh_rollout_weights(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.refresh_weights(
            session_id,
            RolloutRefreshWeightsPayload.from_json(trainer_payload),
        )

    def _generate_rollout_batch(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.generate_batch(
            session_id,
            RolloutGenerateBatchPayload.from_json(trainer_payload),
        )

    def _score_rollout_rewards(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.score_reward_batch(
            session_id,
            RolloutRewardBatchPayload.from_json(trainer_payload),
        )

    def _verify_rollout_batch(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.verify_batch(
            session_id,
            RolloutVerifyBatchPayload.from_json(trainer_payload),
        )

    def _build_rollout_handoff(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rollout")
        return self.rollout.build_learner_handoff(
            session_id,
            RolloutBuildLearnerHandoffPayload.from_json(trainer_payload),
        )

    def _run_sft_window(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "sft")
        return self.sft.run_window(
            session_id,
            SftRunWindowPayload.from_json(trainer_payload),
        )

    def _evaluate_sft_window(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "sft")
        return self.sft.evaluate_window(
            session_id, SftEvaluateWindowPayload.from_json(trainer_payload)
        )


    def _run_preference_window(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "preference")
        return self.preference.run_window(
            session_id,
            PreferenceRunWindowPayload.from_json(trainer_payload),
        )

    def _run_rl_update(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rl")
        return self.rl.run_update(
            session_id,
            RlRunUpdatePayload.from_json(trainer_payload),
        )

    def _write_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._trainer_payload(payload)
        if trainer_payload is not None:
            if trainer_payload.trainer_kind == "sft":
                return self.sft.write_checkpoint(
                    session_id,
                    SftWriteCheckpointPayload.from_json(trainer_payload.require_kind("sft")),
                )
            if trainer_payload.trainer_kind == "preference":
                return self.preference.write_checkpoint(
                    session_id,
                    PreferenceWriteCheckpointPayload.from_json(
                        trainer_payload.require_kind("preference")
                    ),
                )
            return self.rl.write_checkpoint(
                session_id,
                RlWriteCheckpointPayload.from_json(trainer_payload.require_kind("rl")),
            )

        session = self.require_session(session_id)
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

    def _publish_export(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._trainer_payload(payload)
        if trainer_payload is None:
            raise ValueError("request requires trainer_kind=sft or trainer_kind=rl")
        if trainer_payload.trainer_kind == "sft":
            return self.sft.publish_export(
                session_id,
                SftPublishExportPayload.from_json(trainer_payload.body),
            )
        if trainer_payload.trainer_kind == "rl":
            return self.rl.publish_export(
                session_id,
                RlPublishExportPayload.from_json(trainer_payload.body),
            )
        raise ValueError("publish_export currently requires trainer_kind=sft or trainer_kind=rl")

    def _publish_metrics(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._trainer_payload(payload)
        if trainer_payload is not None:
            if trainer_payload.trainer_kind != "preference":
                raise ValueError("publish_metrics currently requires trainer_kind=preference")
            return self.preference.publish_metrics(
                session_id,
                PreferencePublishMetricsPayload.from_json(trainer_payload.body),
            )
        session = self._require_session(session_id)
        metrics_payload: JsonDict = {
            "session_id": session.session_id,
            "published_at": utc_now(),
            "metrics": payload.get("metrics") or {},
        }
        atomic_json_write(self.paths.metrics_path, metrics_payload)
        return metrics_payload

    def _publish_policy(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        trainer_payload = self._require_trainer_payload(payload, "rl")
        return self.rl.publish_policy(
            session_id,
            RlPublishPolicyPayload.from_json(trainer_payload),
        )

    def _require_session(self, session_id: str | None) -> WorkerSession:
        if not session_id:
            raise ValueError("request requires session_id")
        try:
            return self.sessions[session_id]
        except KeyError as exc:
            raise ValueError(f"unknown session_id {session_id}") from exc

    def require_session(self, session_id: str | None) -> WorkerSession:
        return self._require_session(session_id)

    @staticmethod
    def _trainer_payload(payload: JsonDict) -> TrainerWorkerEnvelope | None:
        if "trainer_kind" not in payload:
            return None
        return TrainerWorkerEnvelope.from_json(payload)

    @classmethod
    def _require_trainer_payload(
        cls, payload: JsonDict, expected_kind: TrainerWorkerKind
    ) -> JsonDict:
        trainer_payload = cls._trainer_payload(payload)
        if trainer_payload is None:
            raise ValueError(f"request requires trainer_kind={expected_kind}")
        return trainer_payload.require_kind(expected_kind)

    def _ok(self, request_id: str, payload: JsonDict) -> WorkerRpcResponse:
        return WorkerRpcResponse(
            request_id=request_id,
            protocol=self.protocol,
            runtime_generation=self.runtime_generation,
            worker_version=self.worker_version,
            success=True,
            payload=payload,
            error=None,
        )

    def _error(
        self,
        request_id: str,
        *,
        code: str,
        message: str,
        retriable: bool,
    ) -> WorkerRpcResponse:
        return WorkerRpcResponse(
            request_id=request_id,
            protocol=self.protocol,
            runtime_generation=self.runtime_generation,
            worker_version=self.worker_version,
            success=False,
            payload=None,
            error=WorkerRpcError(
                code=code,
                message=message,
                retriable=retriable,
            ),
        )
