from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, cast

from .common import atomic_json_write, utc_now
from .models import (
    JsonDict,
    PreferencePublishMetricsPayload,
    PreferenceRestoreCheckpointPayload,
    PreferenceRunWindowPayload,
    PreferenceSessionState,
    PreferenceStartSessionPayload,
    PreferenceWriteCheckpointPayload,
    WorkerSession,
)
from .preference_kernel import PreferenceKernel

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


class PreferenceBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.kernel = PreferenceKernel()

    def start_session(self, payload: PreferenceStartSessionPayload) -> JsonDict:
        request = payload.request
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
            started_at=utc_now(),
        )
        artifact_root = Path(payload.artifact_root)
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "metrics").mkdir(parents=True, exist_ok=True)
        self.runtime.sessions[session.session_id] = session
        self.runtime.preference_sessions[session.session_id] = PreferenceSessionState(
            session=session,
            artifact_root=artifact_root,
            method=method,
        )
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_preference",
            "method": method,
        }

    def restore_checkpoint(
        self, session_id: str | None, payload: PreferenceRestoreCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload.checkpoint
        state_ref = checkpoint.get("backend_state_reference")
        if not state_ref:
            raise ValueError("preference checkpoint is missing backend_state_reference")
        if state_ref in state.checkpoint_registry:
            restored = copy.deepcopy(state.checkpoint_registry[state_ref])
        else:
            bundle_path = (
                state.artifact_root
                / "checkpoints"
                / checkpoint["checkpoint_record"]["checkpoint_id"]
                / "state.json"
            )
            bundle = self._read_json(bundle_path)
            if bundle["backend_state_reference"] != state_ref:
                raise ValueError(
                    "backend state reference "
                    f"{state_ref} does not match persisted "
                    f"{bundle['backend_state_reference']}"
                )
            restored = bundle["state"]
        state.method = restored["method"]
        state.model_params = [
            float(value) for value in restored.get("model_params", [1.0, 0.0, 0.0])
        ]
        state.optimizer_first_moment_vec = [
            float(value)
            for value in restored.get("optimizer_first_moment_vec", [0.0, 0.0, 0.0])
        ]
        state.optimizer_second_moment_vec = [
            float(value)
            for value in restored.get("optimizer_second_moment_vec", [0.0, 0.0, 0.0])
        ]
        state.pending_gradient_vec = [
            float(value) for value in restored.get("pending_gradient_vec", [0.0, 0.0, 0.0])
        ]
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

    def run_window(self, session_id: str | None, payload: PreferenceRunWindowPayload) -> JsonDict:
        state = self.require_session(session_id)
        result = self.kernel.run_window(state, {"request": payload.request})
        state.checkpoint_registry[result["backend_state_reference"]] = self.kernel.state_to_json(
            state
        )
        return result

    def write_checkpoint(
        self, session_id: str | None, payload: PreferenceWriteCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload.checkpoint
        state_ref = checkpoint.get("backend_state_reference")
        if not state_ref:
            raise ValueError("preference checkpoint is missing backend_state_reference")
        directory = (
            state.artifact_root
            / "checkpoints"
            / checkpoint["checkpoint_record"]["checkpoint_id"]
        )
        directory.mkdir(parents=True, exist_ok=True)
        state_payload = self.kernel.state_to_json(state)
        bundle = {
            "checkpoint_id": checkpoint["checkpoint_record"]["checkpoint_id"],
            "session_id": state.session.session_id,
            "backend_state_reference": state_ref,
            "state": state_payload,
        }
        bundle_state = copy.deepcopy(state_payload)
        state.checkpoint_registry[state_ref] = bundle_state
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

    def publish_metrics(
        self, session_id: str | None, payload: PreferencePublishMetricsPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        publication = payload.publication
        path = state.artifact_root / "metrics" / f"{publication['publication_id']}.json"
        bundle = {
            "publication": publication,
            "session_id": state.session.session_id,
            "backend_name": "pytorch_preference",
        }
        atomic_json_write(path, bundle)
        return publication

    def require_session(self, session_id: str | None) -> PreferenceSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.preference_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown preference session_id {session.session_id}") from exc

    @staticmethod
    def _read_json(path: Path) -> JsonDict:
        return cast(JsonDict, dict(__import__("json").loads(path.read_text(encoding="utf-8"))))
