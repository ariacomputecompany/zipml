from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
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


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing required environment variable {name}")
    return value


def torch_is_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def require_torch() -> Any:
    if not torch_is_available():
        raise RuntimeError("torch is required for pytorch worker execution")
    import torch  # type: ignore

    return torch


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


@dataclass(slots=True)
class SftSessionState:
    session: WorkerSession
    assets: dict[str, Any]
    config: dict[str, Any]
    trainer_state: dict[str, Any]
    gradients: dict[str, Any]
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
    checkpoint_registry: dict[str, dict[str, Any]] = field(default_factory=dict)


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
        self.sft_sessions: dict[str, SftSessionState] = {}
        self.preference_sessions: dict[str, PreferenceSessionState] = {}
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
        torch_version = None
        cuda_available = False
        if torch_is_available():
            torch = require_torch()
            torch_version = getattr(torch, "__version__", None)
            cuda_available = bool(torch.cuda.is_available())
        else:
            status = "degraded_missing_torch"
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
            if method == "run_micro_batch":
                return self._ok(request_id, self._run_micro_batch(session_id, payload))
            if method == "run_preference_window":
                return self._ok(request_id, self._run_preference_window(session_id, payload))
            if method == "finish_optimizer_step":
                return self._ok(request_id, self._finish_optimizer_step(session_id, payload))
            if method == "write_checkpoint":
                return self._ok(request_id, self._write_checkpoint(session_id, payload))
            if method == "publish_export":
                return self._ok(request_id, self._publish_export(session_id, payload))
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
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind == "sft":
            return self._start_sft_session(payload)
        if trainer_kind == "preference":
            return self._start_preference_session(payload)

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

    def _start_preference_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = payload["request"]
        seed = request["seed"]
        method = seed["contract"]["method"]
        session_id = (
            f"{seed['job']['job_id']}-{seed['contract']['version_binding']['binding_id']}"
        )
        session = WorkerSession(
            session_id=session_id,
            runtime_family="preference",
            model_ref=seed["job"]["model_version_id"],
            metadata={"method": method},
        )
        artifact_root = Path(payload["artifact_root"])
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "metrics").mkdir(parents=True, exist_ok=True)
        self.sessions[session.session_id] = session
        self.preference_sessions[session.session_id] = PreferenceSessionState(
            session=session,
            artifact_root=artifact_root,
            method=method,
        )
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_preference",
            "method": method,
        }

    def _start_sft_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        require_torch()
        request = payload["request"]
        identity = request["identity"]
        job = identity["job"]
        update_mode = identity["update_mode"]
        assets = copy.deepcopy(payload["assets"])
        config = copy.deepcopy(payload["config"])

        if job["model_version_id"] != assets["model"]["model_version_id"]:
            raise ValueError(
                f"model asset {assets['model']['model_version_id']} does not match job model {job['model_version_id']}"
            )
        if update_mode == "adapter":
            adapter_id = job.get("adapter_version_id")
            configured = assets.get("adapter")
            if not adapter_id:
                raise ValueError("adapter job missing adapter id")
            if configured is None:
                raise ValueError("adapter asset not configured")
            if configured["adapter_version_id"] != adapter_id:
                raise ValueError(
                    f"adapter asset {configured['adapter_version_id']} does not match job adapter {adapter_id}"
                )

        session = WorkerSession(
            session_id=f"{job['job_id']}:pytorch_sft",
            runtime_family="sft",
            model_ref=job["model_version_id"],
            metadata={"update_mode": update_mode},
        )
        trainer_state = self._sft_initial_state(update_mode, assets)
        gradients = self._sft_empty_gradients(assets, trainer_state)
        self.sessions[session.session_id] = session
        self.sft_sessions[session.session_id] = SftSessionState(
            session=session,
            assets=assets,
            config=config,
            trainer_state=trainer_state,
            gradients=gradients,
        )
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_sft",
            "update_mode": update_mode,
        }

    def _restore_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind == "sft":
            return self._restore_sft_checkpoint(session_id, payload)
        if trainer_kind == "preference":
            return self._restore_preference_checkpoint(session_id, payload)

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

    def _restore_preference_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        state = self._require_preference_session(session_id)
        checkpoint = payload["checkpoint"]
        state_ref = checkpoint.get("backend_state_reference")
        if not state_ref:
            raise ValueError(
                "preference checkpoint is missing backend_state_reference"
            )
        if state_ref in state.checkpoint_registry:
            restored = copy.deepcopy(state.checkpoint_registry[state_ref])
        else:
            bundle_path = (
                state.artifact_root
                / "checkpoints"
                / checkpoint["checkpoint_record"]["checkpoint_id"]
                / "state.json"
            )
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            if bundle["backend_state_reference"] != state_ref:
                raise ValueError(
                    f"backend state reference {state_ref} does not match persisted {bundle['backend_state_reference']}"
                )
            restored = bundle["state"]
        state.method = restored["method"]
        state.optimizer_steps = int(restored["optimizer_steps"])
        state.policy_bias = float(restored["policy_bias"])
        state.first_moment = float(restored["first_moment"])
        state.second_moment = float(restored["second_moment"])
        state.pending_gradient = float(restored["pending_gradient"])
        state.windows_processed = int(restored["windows_processed"])
        state.checkpoint_registry[state_ref] = copy.deepcopy(restored)
        state.session.checkpoint_path = str(
            state.artifact_root
            / "checkpoints"
            / checkpoint["checkpoint_record"]["checkpoint_id"]
            / "state.json"
        )
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def _restore_sft_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        state = self._require_sft_session(session_id)
        checkpoint = payload["checkpoint"]
        checkpoint_path = (
            Path(state.config["artifact_root"])
            / "checkpoints"
            / checkpoint["record"]["checkpoint_id"]
            / "state.json"
        )
        persisted = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        state.trainer_state = self._sft_tensorize_state(persisted["state"])
        state.gradients = self._sft_empty_gradients(state.assets, state.trainer_state)
        state.session.checkpoint_path = str(checkpoint_path)
        state.session.optimizer_step = int(state.trainer_state["optimizer"]["step"])
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": str(checkpoint_path),
        }

    def _run_micro_batch(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind != "sft":
            raise ValueError("run_micro_batch currently requires trainer_kind=sft")
        state = self._require_sft_session(session_id)
        slice_payload = payload["slice"]
        start = int(slice_payload["start_sample"])
        count = int(slice_payload["sample_count"])
        end = start + count
        dataset = self._sft_load_dataset(state, slice_payload["storage_uri"])
        samples = dataset[start:end]
        if len(samples) != count:
            raise ValueError(
                f"dataset slice {start}..{end} is out of range for {slice_payload['storage_uri']}"
            )
        packed = self._sft_prepare_packed_batch(state.assets, samples)
        self._sft_accumulate_batch_gradients(
            state.assets,
            state.trainer_state,
            state.gradients,
            packed,
        )
        return {"samples_processed": count}

    def _run_preference_window(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind != "preference":
            raise ValueError(
                "run_preference_window currently requires trainer_kind=preference"
            )
        state = self._require_preference_session(session_id)
        request = payload["request"]
        batch = request["batch"]
        step = request["step"]
        total_loss = 0.0
        total_margin = 0.0
        total_gradient = 0.0
        chosen_wins = 0
        beta = self._preference_beta_for_method(state.method)

        for example in batch["examples"]:
            weight = max(int(example["preference_weight_micros"]), 1) / 1_000_000.0
            policy_gap = (
                self._micros_to_float(example["chosen_logprob_micros"])
                - self._micros_to_float(example["rejected_logprob_micros"])
                + state.policy_bias
            )
            reference_gap = self._micros_to_float(
                example["reference_chosen_logprob_micros"]
            ) - self._micros_to_float(example["reference_rejected_logprob_micros"])
            reward_margin = policy_gap - reference_gap
            target = 1.0 if example["chosen_is_desirable"] else -1.0
            aligned_margin = reward_margin * target

            if state.method in ("dpo", "online_dpo"):
                scaled = beta * aligned_margin
                sigma = self._sigmoid(-scaled)
                loss = self._softplus(-scaled) * weight
                gradient = -beta * sigma * target * weight
            elif state.method == "orpo":
                loss = (
                    -self._log_sigmoid(policy_gap)
                    + 0.25 * self._softplus(reference_gap)
                ) * weight
                gradient = -(1.0 - self._sigmoid(policy_gap)) * weight
            elif state.method == "kto":
                scaled = beta * aligned_margin
                tanh = math.tanh(scaled)
                loss = (1.0 - tanh) * 0.5 * weight
                gradient = -0.5 * beta * (1.0 - tanh * tanh) * target * weight
            else:
                raise ValueError(f"unsupported preference method {state.method}")

            if aligned_margin >= 0.0:
                chosen_wins += 1
            total_loss += loss
            total_margin += reward_margin
            total_gradient += gradient

        state.pending_gradient += total_gradient
        state.windows_processed += 1
        accumulation_slot = int(step["window"]["accumulation_slot"])
        grad_accum_steps = int(request["gradient_accumulation_steps"])
        if accumulation_slot + 1 == grad_accum_steps:
            pair_count = max(len(batch["examples"]), 1)
            grad = state.pending_gradient / pair_count
            state.first_moment = 0.9 * state.first_moment + 0.1 * grad
            state.second_moment = 0.999 * state.second_moment + 0.001 * grad * grad
            bias_step = state.optimizer_steps + 1
            m_hat = state.first_moment / (1.0 - 0.9**bias_step)
            v_hat = state.second_moment / (1.0 - 0.999**bias_step)
            lr = self._preference_learning_rate_for_method(state.method)
            state.policy_bias -= lr * m_hat / (math.sqrt(v_hat) + 1e-8)
            state.pending_gradient = 0.0
            state.optimizer_steps += 1

        pair_count = max(len(batch["examples"]), 1)
        mean_loss_micros = self._float_to_micros(total_loss / pair_count)
        mean_margin_micros = self._float_to_signed_micros(total_margin / pair_count)
        backend_state_reference = (
            f"{state.session.session_id}:{step['window']['window_id']}:"
            f"{state.optimizer_steps}:{state.policy_bias:.6f}"
        )
        state.checkpoint_registry[backend_state_reference] = self._preference_state_to_json(
            state
        )
        return {
            "window_result": {
                "window_id": step["window"]["window_id"],
                "pair_count": len(batch["examples"]),
                "chosen_wins": chosen_wins,
                "loss_micros": mean_loss_micros,
                "reward_margin_micros": mean_margin_micros,
            },
            "backend_state_reference": backend_state_reference,
            "optimizer_steps_completed": state.optimizer_steps,
        }

    def _finish_optimizer_step(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind == "sft":
            return self._finish_sft_optimizer_step(session_id, payload)

        session = self._require_session(session_id)
        increment = int(payload.get("steps", 1))
        if increment <= 0:
            raise ValueError("steps must be positive")
        session.optimizer_step += increment
        return {
            "session_id": session.session_id,
            "optimizer_step": session.optimizer_step,
        }

    def _finish_sft_optimizer_step(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        state = self._require_sft_session(session_id)
        self._sft_apply_optimizer_step(state.config, state.trainer_state, state.gradients)
        state.gradients = self._sft_empty_gradients(state.assets, state.trainer_state)
        state.session.optimizer_step = int(state.trainer_state["optimizer"]["step"])
        durable_state_size_bytes = len(
            json.dumps(self._sft_state_to_json(state.trainer_state), sort_keys=True).encode(
                "utf-8"
            )
        )
        optimizer_step = int(payload["optimizer_step"])
        window_id = str(payload["window_id"])
        return {
            "optimizer_step_completed": optimizer_step,
            "backend_state_reference": f"{window_id}:optimizer_step:{optimizer_step}",
            "durable_state_size_bytes": durable_state_size_bytes,
        }

    def _write_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind == "sft":
            return self._write_sft_checkpoint(session_id, payload)
        if trainer_kind == "preference":
            return self._write_preference_checkpoint(session_id, payload)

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

    def _write_preference_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        state = self._require_preference_session(session_id)
        checkpoint = payload["checkpoint"]
        state_ref = checkpoint.get("backend_state_reference")
        if not state_ref:
            raise ValueError(
                "preference checkpoint is missing backend_state_reference"
            )
        directory = (
            state.artifact_root
            / "checkpoints"
            / checkpoint["checkpoint_record"]["checkpoint_id"]
        )
        directory.mkdir(parents=True, exist_ok=True)
        bundle = {
            "checkpoint_id": checkpoint["checkpoint_record"]["checkpoint_id"],
            "session_id": state.session.session_id,
            "backend_state_reference": state_ref,
            "state": self._preference_state_to_json(state),
        }
        state.checkpoint_registry[state_ref] = copy.deepcopy(bundle["state"])
        for name, content in [
            ("state.json", bundle),
            ("checkpoint.json", checkpoint["checkpoint_record"]),
            ("manifest.json", checkpoint["artifact_manifest"]),
            ("tier_locations.json", checkpoint["tier_locations"]),
            ("optimizer_shards.json", checkpoint["optimizer_state_shards"]),
            ("runtime_state.json", checkpoint["runtime_state"]),
        ]:
            atomic_json_write(directory / name, content)
        state.session.checkpoint_path = str(directory / "state.json")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint["checkpoint_record"]["checkpoint_id"],
            "checkpoint_path": state.session.checkpoint_path,
        }

    def _write_sft_checkpoint(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        state = self._require_sft_session(session_id)
        checkpoint = payload["checkpoint"]
        checkpoint_id = checkpoint["record"]["checkpoint_id"]
        directory = Path(state.config["artifact_root"]) / "checkpoints" / checkpoint_id
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json_write(
            directory / "state.json",
            {
                "session_id": state.session.session_id,
                "state": self._sft_state_to_json(state.trainer_state),
            },
        )
        for name, content in [
            ("checkpoint.json", checkpoint["record"]),
            ("checkpoint_publication.json", checkpoint["publication"]),
            ("resume_cursor.json", checkpoint["resume_cursor"]),
            ("manifest.json", checkpoint["artifact_manifest"]),
            ("tier_locations.json", checkpoint["tier_locations"]),
            ("optimizer_shards.json", checkpoint["optimizer_state_shards"]),
            ("transfer_session.json", checkpoint["transfer_session"]),
            ("retention_policy.json", checkpoint["retention_policy"]),
            ("artifact_lineage.json", checkpoint["artifact_lineage"]),
        ]:
            atomic_json_write(directory / name, content)
        atomic_json_write(
            directory / "checkpoint_envelope.json",
            {
                "checkpoint_id": checkpoint_id,
                "manifest_id": checkpoint["artifact_manifest"]["manifest_id"],
                "transfer_session_id": checkpoint["transfer_session"]["transfer_session_id"],
                "retention_policy_id": checkpoint["retention_policy"]["policy_id"],
                "lineage_id": checkpoint["artifact_lineage"]["lineage_id"],
            },
        )
        state.session.checkpoint_path = str(directory / "state.json")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def _publish_export(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind != "sft":
            raise ValueError("publish_export currently requires trainer_kind=sft")
        state = self._require_sft_session(session_id)
        export = payload["export"]
        directory = Path(state.config["artifact_root"]) / "exports" / export["artifact_id"]
        directory.mkdir(parents=True, exist_ok=True)
        merged_weights = self._sft_merged_weights(
            self._tensor(state.assets["model"]["base_weights"]), state.trainer_state
        )
        atomic_json_write(
            directory / "export.json",
            {
                "publication_id": export["publication_id"],
                "artifact_id": export["artifact_id"],
                "artifact_kind": export["artifact_kind"],
                "model_version_id": export["model_version_id"],
                "adapter_version_id": export.get("adapter_version_id"),
                "checkpoint_id": export["checkpoint_id"],
                "precision": state.config["precision"],
                "merged_weights": merged_weights.tolist(),
            },
        )
        publication_repo = export.get("publication_repo")
        if publication_repo is not None:
            atomic_json_write(directory / "publication_repo.json", publication_repo)
            atomic_json_write(
                directory / "export_envelope.json",
                {
                    "artifact_id": export["artifact_id"],
                    "merged_export_version_id": export.get("merged_model_version_id")
                    or export["artifact_id"],
                    "repo_id": publication_repo["repo_id"],
                    "revision": publication_repo["revision"],
                },
            )
        atomic_json_write(
            directory / "publication_assets.json", export["publication_assets"]
        )
        return {
            "artifact_id": export["artifact_id"],
            "publication_id": export["publication_id"],
        }

    def _publish_metrics(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind == "preference":
            return self._publish_preference_metrics(session_id, payload)
        session = self._require_session(session_id)
        metrics_payload = {
            "session_id": session.session_id,
            "published_at": utc_now(),
            "metrics": payload.get("metrics") or {},
        }
        atomic_json_write(self.paths.metrics_path, metrics_payload)
        return metrics_payload

    def _publish_preference_metrics(
        self, session_id: str | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        state = self._require_preference_session(session_id)
        publication = payload["publication"]
        path = state.artifact_root / "metrics" / f"{publication['publication_id']}.json"
        bundle = {
            "publication": publication,
            "session_id": state.session.session_id,
            "backend_name": "pytorch_preference",
        }
        atomic_json_write(path, bundle)
        return publication

    def _require_session(self, session_id: str | None) -> WorkerSession:
        if not session_id:
            raise ValueError("request requires session_id")
        try:
            return self.sessions[session_id]
        except KeyError as exc:
            raise ValueError(f"unknown session_id {session_id}") from exc

    def _require_sft_session(self, session_id: str | None) -> SftSessionState:
        session = self._require_session(session_id)
        try:
            return self.sft_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown sft session_id {session.session_id}") from exc

    def _require_preference_session(
        self, session_id: str | None
    ) -> PreferenceSessionState:
        session = self._require_session(session_id)
        try:
            return self.preference_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown preference session_id {session.session_id}") from exc

    def _sft_load_dataset(
        self, state: SftSessionState, storage_uri: str
    ) -> list[dict[str, str]]:
        path = self._resolve_storage_path(storage_uri)
        if path not in state.dataset_cache:
            lines = path.read_text(encoding="utf-8").splitlines()
            state.dataset_cache[path] = [
                json.loads(line) for line in lines if line.strip()
            ]
        return state.dataset_cache[path]

    @staticmethod
    def _resolve_storage_path(storage_uri: str) -> Path:
        if storage_uri.startswith("file://"):
            return Path(storage_uri.removeprefix("file://"))
        path = Path(storage_uri)
        if path.is_absolute() or path.exists():
            return path
        raise ValueError(f"unsupported dataset storage uri {storage_uri}")

    def _sft_initial_state(self, update_mode: str, assets: dict[str, Any]) -> dict[str, Any]:
        vocab_size = len(assets["tokenizer"]["vocab"])
        if update_mode == "adapter":
            adapter = assets.get("adapter")
            if adapter is None:
                raise ValueError("adapter update mode requires adapter asset configuration")
            rank = int(adapter["rank"])
            return {
                "update_mode": update_mode,
                "full_weights": None,
                "adapter": {
                    "rank": rank,
                    "alpha": float(adapter["alpha"]),
                    "left": self._tensor_zeros((vocab_size, rank)),
                    "right": self._tensor_zeros((rank, vocab_size)),
                },
                "optimizer": {
                    "step": 0,
                    "full_weight": None,
                    "adapter_left": self._adam_state(vocab_size, rank),
                    "adapter_right": self._adam_state(rank, vocab_size),
                },
            }
        return {
            "update_mode": update_mode,
            "full_weights": self._tensor(assets["model"]["base_weights"]),
            "adapter": None,
            "optimizer": {
                "step": 0,
                "full_weight": self._adam_state(vocab_size, vocab_size),
                "adapter_left": None,
                "adapter_right": None,
            },
        }

    def _sft_empty_gradients(
        self, assets: dict[str, Any], trainer_state: dict[str, Any]
    ) -> dict[str, Any]:
        vocab_size = len(assets["tokenizer"]["vocab"])
        if trainer_state["update_mode"] == "adapter":
            rank = int(trainer_state["adapter"]["rank"])
            return {
                "full_weight": None,
                "adapter_left": self._tensor_zeros((vocab_size, rank)),
                "adapter_right": self._tensor_zeros((rank, vocab_size)),
            }
        return {
            "full_weight": self._tensor_zeros((vocab_size, vocab_size)),
            "adapter_left": None,
            "adapter_right": None,
        }

    def _sft_prepare_packed_batch(
        self, assets: dict[str, Any], samples: list[dict[str, str]]
    ) -> dict[str, Any]:
        tokenizer = assets["tokenizer"]
        token_map = {
            token: index for index, token in enumerate(tokenizer["vocab"])
        }
        max_sequence_length = int(assets["model"]["sequence_length"])
        if max_sequence_length < 2:
            raise ValueError("sequence length must be at least two tokens")

        input_token_ids: list[int] = []
        label_token_ids: list[int | None] = []
        response_mask: list[bool] = []
        current_pack_len = 0

        for sample in samples:
            prompt_tokens = self._encode(tokenizer, token_map, sample["prompt"])
            response_tokens = self._encode(tokenizer, token_map, sample["response"])
            sequence = [int(tokenizer["bos_token_id"]), *prompt_tokens]
            response_start = len(sequence)
            sequence.extend(response_tokens)
            sequence.append(int(tokenizer["eos_token_id"]))

            if len(sequence) < 2:
                continue

            sample_pairs = len(sequence) - 1
            sample_response_mask = [
                index + 1 >= response_start for index in range(sample_pairs)
            ]
            if current_pack_len > 0 and current_pack_len + sample_pairs > max_sequence_length - 1:
                current_pack_len = 0

            for index, include_loss in enumerate(sample_response_mask):
                input_token_ids.append(sequence[index])
                label_token_ids.append(sequence[index + 1])
                response_mask.append(include_loss)
            current_pack_len += sample_pairs

        return {
            "input_token_ids": input_token_ids,
            "label_token_ids": label_token_ids,
            "response_mask": response_mask,
            "sample_count": len(samples),
        }

    @staticmethod
    def _encode(
        tokenizer: dict[str, Any], token_map: dict[str, int], text: str
    ) -> list[int]:
        unk = int(tokenizer["unk_token_id"])
        return [token_map.get(token, unk) for token in text.split()]

    def _sft_accumulate_batch_gradients(
        self,
        assets: dict[str, Any],
        trainer_state: dict[str, Any],
        gradients: dict[str, Any],
        packed: dict[str, Any],
    ) -> None:
        torch = require_torch()
        supervised_positions = sum(1 for masked in packed["response_mask"] if masked)
        if supervised_positions == 0:
            return

        vocab_size = len(assets["tokenizer"]["vocab"])
        merged_weights = self._sft_merged_weights(
            self._tensor(assets["model"]["base_weights"]), trainer_state
        )
        scale = 1.0 / supervised_positions
        for index, include_loss in enumerate(packed["response_mask"]):
            if not include_loss:
                continue
            input_id = int(packed["input_token_ids"][index])
            target_id = int(packed["label_token_ids"][index])
            logits = merged_weights[input_id]
            probabilities = torch.softmax(logits, dim=0)
            if trainer_state["update_mode"] == "full_weight":
                gradients["full_weight"][input_id] += probabilities * scale
                gradients["full_weight"][input_id, target_id] -= scale
            else:
                adapter = trainer_state["adapter"]
                scale_factor = (
                    0.0
                    if int(adapter["rank"]) == 0
                    else float(adapter["alpha"]) / int(adapter["rank"])
                )
                gradient_vector = probabilities.clone()
                gradient_vector[target_id] -= 1.0
                gradient_vector *= scale
                for rank_index in range(int(adapter["rank"])):
                    gradients["adapter_left"][input_id, rank_index] += (
                        gradient_vector * adapter["right"][rank_index] * scale_factor
                    ).sum()
                    gradients["adapter_right"][rank_index] += (
                        gradient_vector * adapter["left"][input_id, rank_index] * scale_factor
                    )

    def _sft_apply_optimizer_step(
        self,
        config: dict[str, Any],
        trainer_state: dict[str, Any],
        gradients: dict[str, Any],
    ) -> None:
        grad_norm = self._gradient_global_norm(gradients)
        max_grad_norm = float(config["max_grad_norm"])
        clip_scale = max_grad_norm / grad_norm if grad_norm > max_grad_norm else 1.0
        step = int(trainer_state["optimizer"]["step"]) + 1
        learning_rate = self._scheduled_learning_rate(
            float(config["learning_rate"]),
            int(config["warmup_steps"]),
            step,
        )

        if trainer_state["update_mode"] == "full_weight":
            self._adamw_update(
                trainer_state["full_weights"],
                gradients["full_weight"],
                trainer_state["optimizer"]["full_weight"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
        else:
            self._adamw_update(
                trainer_state["adapter"]["left"],
                gradients["adapter_left"],
                trainer_state["optimizer"]["adapter_left"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
            self._adamw_update(
                trainer_state["adapter"]["right"],
                gradients["adapter_right"],
                trainer_state["optimizer"]["adapter_right"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
        trainer_state["optimizer"]["step"] = step

    def _sft_merged_weights(self, base_weights: Any, trainer_state: dict[str, Any]) -> Any:
        if trainer_state["update_mode"] == "full_weight":
            return trainer_state["full_weights"].clone()
        adapter = trainer_state["adapter"]
        rank = int(adapter["rank"])
        if rank == 0:
            return base_weights.clone()
        scale = float(adapter["alpha"]) / rank
        return base_weights + (adapter["left"] @ adapter["right"]) * scale

    @staticmethod
    def _gradient_global_norm(gradients: dict[str, Any]) -> float:
        torch = require_torch()
        pieces = []
        for name in ["full_weight", "adapter_left", "adapter_right"]:
            tensor = gradients.get(name)
            if tensor is not None:
                pieces.append((tensor * tensor).sum())
        if not pieces:
            return 1e-12
        total = torch.stack(pieces).sum().sqrt().item()
        return max(float(total), 1e-12)

    @staticmethod
    def _scheduled_learning_rate(base_lr: float, warmup_steps: int, step: int) -> float:
        if warmup_steps == 0 or step > warmup_steps:
            return base_lr
        return base_lr * (step / warmup_steps)

    def _adamw_update(
        self,
        params: Any,
        grads: Any,
        optimizer: dict[str, Any],
        learning_rate: float,
        weight_decay: float,
        clip_scale: float,
        step: int,
    ) -> None:
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        gradient = grads * clip_scale + weight_decay * params
        optimizer["first_moment"] = beta1 * optimizer["first_moment"] + (1.0 - beta1) * gradient
        optimizer["second_moment"] = (
            beta2 * optimizer["second_moment"] + (1.0 - beta2) * gradient * gradient
        )
        bias_correction1 = max(1.0 - beta1**step, 1e-12)
        bias_correction2 = max(1.0 - beta2**step, 1e-12)
        m_hat = optimizer["first_moment"] / bias_correction1
        v_hat = optimizer["second_moment"] / bias_correction2
        params -= learning_rate * m_hat / (v_hat.sqrt() + epsilon)

    def _adam_state(self, rows: int, cols: int) -> dict[str, Any]:
        return {
            "first_moment": self._tensor_zeros((rows, cols)),
            "second_moment": self._tensor_zeros((rows, cols)),
        }

    def _sft_state_to_json(self, trainer_state: dict[str, Any]) -> dict[str, Any]:
        result = {
            "update_mode": trainer_state["update_mode"],
            "full_weights": None
            if trainer_state["full_weights"] is None
            else trainer_state["full_weights"].tolist(),
            "adapter": None,
            "optimizer": {
                "step": int(trainer_state["optimizer"]["step"]),
                "full_weight": self._adam_state_to_json(
                    trainer_state["optimizer"]["full_weight"]
                ),
                "adapter_left": self._adam_state_to_json(
                    trainer_state["optimizer"]["adapter_left"]
                ),
                "adapter_right": self._adam_state_to_json(
                    trainer_state["optimizer"]["adapter_right"]
                ),
            },
        }
        if trainer_state["adapter"] is not None:
            result["adapter"] = {
                "rank": int(trainer_state["adapter"]["rank"]),
                "alpha": float(trainer_state["adapter"]["alpha"]),
                "left": trainer_state["adapter"]["left"].tolist(),
                "right": trainer_state["adapter"]["right"].tolist(),
            }
        return result

    def _adam_state_to_json(self, state: dict[str, Any] | None) -> dict[str, Any] | None:
        if state is None:
            return None
        return {
            "first_moment": state["first_moment"].tolist(),
            "second_moment": state["second_moment"].tolist(),
        }

    def _sft_tensorize_state(self, payload: dict[str, Any]) -> dict[str, Any]:
        adapter = payload.get("adapter")
        return {
            "update_mode": payload["update_mode"],
            "full_weights": None
            if payload.get("full_weights") is None
            else self._tensor(payload["full_weights"]),
            "adapter": None
            if adapter is None
            else {
                "rank": int(adapter["rank"]),
                "alpha": float(adapter["alpha"]),
                "left": self._tensor(adapter["left"]),
                "right": self._tensor(adapter["right"]),
            },
            "optimizer": {
                "step": int(payload["optimizer"]["step"]),
                "full_weight": self._tensor_adam_state(payload["optimizer"]["full_weight"]),
                "adapter_left": self._tensor_adam_state(payload["optimizer"]["adapter_left"]),
                "adapter_right": self._tensor_adam_state(payload["optimizer"]["adapter_right"]),
            },
        }

    def _tensor_adam_state(self, state: dict[str, Any] | None) -> dict[str, Any] | None:
        if state is None:
            return None
        return {
            "first_moment": self._tensor(state["first_moment"]),
            "second_moment": self._tensor(state["second_moment"]),
        }

    def _tensor(self, value: Any) -> Any:
        torch = require_torch()
        return torch.tensor(value, dtype=torch.float32)

    def _tensor_zeros(self, shape: tuple[int, int]) -> Any:
        torch = require_torch()
        return torch.zeros(shape, dtype=torch.float32)

    @staticmethod
    def _preference_state_to_json(state: PreferenceSessionState) -> dict[str, Any]:
        return {
            "method": state.method,
            "optimizer_steps": state.optimizer_steps,
            "policy_bias": state.policy_bias,
            "first_moment": state.first_moment,
            "second_moment": state.second_moment,
            "pending_gradient": state.pending_gradient,
            "windows_processed": state.windows_processed,
        }

    @staticmethod
    def _preference_beta_for_method(method: str) -> float:
        if method == "dpo":
            return 0.2
        if method == "orpo":
            return 0.15
        if method == "kto":
            return 0.25
        if method == "online_dpo":
            return 0.1
        raise ValueError(f"unsupported preference method {method}")

    @staticmethod
    def _preference_learning_rate_for_method(method: str) -> float:
        if method == "dpo":
            return 0.025
        if method == "orpo":
            return 0.02
        if method == "kto":
            return 0.03
        if method == "online_dpo":
            return 0.015
        raise ValueError(f"unsupported preference method {method}")

    @staticmethod
    def _micros_to_float(value: int) -> float:
        return value / 1_000_000.0

    @staticmethod
    def _float_to_micros(value: float) -> int:
        return int(round(max(value, 0.0) * 1_000_000.0))

    @staticmethod
    def _float_to_signed_micros(value: float) -> int:
        return int(round(value * 1_000_000.0))

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    @classmethod
    def _softplus(cls, value: float) -> float:
        if value > 20.0:
            return value
        if value < -20.0:
            return math.exp(value)
        return math.log1p(math.exp(value))

    @classmethod
    def _log_sigmoid(cls, value: float) -> float:
        return -cls._softplus(-value)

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
