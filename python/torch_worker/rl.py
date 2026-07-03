from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

from .asset_contracts import normalize_rl_assets, persist_asset_contract
from .common import atomic_json_write, utc_now
from .models import (
    JsonDict,
    RlPublishPolicyPayload,
    RlRestoreCheckpointPayload,
    RlRunUpdatePayload,
    RlSessionSnapshot,
    RlSessionState,
    RlStartSessionPayload,
    RlWriteCheckpointPayload,
    WorkerSession,
)
from .rl_kernel import RlKernel

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


class RlBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.kernel = RlKernel()

    def start_session(self, payload: RlStartSessionPayload) -> JsonDict:
        request = payload.request
        identity = request["identity"]
        config = payload.config
        assets = normalize_rl_assets(request, payload.assets, config)
        job = identity["job"]
        if job["model_version_id"] != assets["model_version_id"]:
            raise ValueError(
                "native rl assets model "
                f"{assets['model_version_id']} does not match job model "
                f"{job['model_version_id']}"
            )
        if job.get("adapter_version_id") != assets.get("adapter_version_id"):
            raise ValueError(
                "native rl assets adapter "
                f"{assets.get('adapter_version_id')} does not match job adapter "
                f"{job.get('adapter_version_id')}"
            )
        artifact_root = Path(config["artifact_root"])
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "publications").mkdir(parents=True, exist_ok=True)
        persist_asset_contract(artifact_root, assets)
        session = WorkerSession(
            session_id=f"native-rl:{job['job_id']}:{identity['assignment']['device_id']}",
            runtime_family="rl",
            model_ref=job["model_version_id"],
            metadata={},
            started_at=utc_now(),
        )
        snapshot = RlSessionSnapshot(
            session_id=session.session_id,
            job_id=str(job["job_id"]),
            loss_scale=float(config["initial_loss_scale"]),
            last_backend_state_reference=f"native-rl://{session.session_id}/boot",
        )
        self.runtime.sessions[session.session_id] = session
        self.runtime.rl_sessions[session.session_id] = RlSessionState(
            session=session,
            assets=copy.deepcopy(assets),
            config=copy.deepcopy(config),
            snapshot=snapshot,
        )
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_rl",
        }

    def restore_checkpoint(
        self, session_id: str | None, payload: RlRestoreCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload.checkpoint
        state_ref = checkpoint["backend_state_reference"]
        if state_ref in state.checkpoints:
            persisted = copy.deepcopy(state.checkpoints[state_ref])
        else:
            checkpoint_directory = (
                Path(state.config["artifact_root"])
                / "checkpoints"
                / checkpoint["record"]["checkpoint_id"]
            )
            manifest_path = checkpoint_directory / "asset_manifest.json"
            if manifest_path.exists():
                persisted_manifest = self._read_json(manifest_path)
                current_manifest = cast(JsonDict, state.assets["manifest"])
                if (
                    persisted_manifest["revision_identity"]
                    != current_manifest["revision_identity"]
                ):
                    raise ValueError(
                        "checkpoint asset manifest revision "
                        "does not match current rl session assets"
                    )
            bundle_path = checkpoint_directory / "state.json"
            persisted = self._read_json(bundle_path)
        if persisted["backend_state_reference"] != state_ref:
            raise ValueError(
                f"checkpoint {checkpoint['record']['checkpoint_id']} backend reference "
                f"drifted from {state_ref} to "
                f"{persisted['backend_state_reference']}"
            )
        assets = state.assets
        if (
            persisted["model_version_id"] != assets["model_version_id"]
            or persisted.get("adapter_version_id") != assets.get("adapter_version_id")
            or persisted.get("reference_model_version_id")
            != assets.get("reference_model_version_id")
            or persisted.get("reward_model_version_id")
            != assets.get("reward_model_version_id")
            or persisted.get("verifier_model_version_id")
            != assets.get("verifier_model_version_id")
        ):
            raise ValueError(
                f"checkpoint {checkpoint['record']['checkpoint_id']} assets do not "
                "match current native rl backend assets"
            )
        state.snapshot = RlSessionSnapshot.from_json(cast(JsonDict, persisted["snapshot"]))
        state.policy_params = [
            float(value) for value in persisted.get("policy_params", [0.05, 0.1, -0.02, 0.0])
        ]
        state.value_params = [
            float(value) for value in persisted.get("value_params", [1.0, 0.0, 0.0])
        ]
        state.policy_first_moment = [
            float(value) for value in persisted.get("policy_first_moment", [0.0, 0.0, 0.0, 0.0])
        ]
        state.policy_second_moment = [
            float(value) for value in persisted.get("policy_second_moment", [0.0, 0.0, 0.0, 0.0])
        ]
        state.value_first_moment = [
            float(value) for value in persisted.get("value_first_moment", [0.0, 0.0, 0.0])
        ]
        state.value_second_moment = [
            float(value) for value in persisted.get("value_second_moment", [0.0, 0.0, 0.0])
        ]
        state.checkpoints[state_ref] = copy.deepcopy(persisted)
        state.session.checkpoint_path = str(
            Path(state.config["artifact_root"])
            / "checkpoints"
            / checkpoint["record"]["checkpoint_id"]
            / "state.json"
        )
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def run_update(self, session_id: str | None, payload: RlRunUpdatePayload) -> JsonDict:
        state = self.require_session(session_id)
        request = payload.request
        admitted_replays = request["admitted_replays"]
        samples = self.kernel.replays_to_samples(
            admitted_replays,
            int(request["target_policy_sequence"]),
            int(state.config["off_policy_clip_micros"]),
        )
        if not samples:
            raise ValueError(
                f"native rl backend received no usable samples for {request['update_id']}"
            )
        minibatch_target_samples = int(state.config["minibatch_target_samples"])
        gradient_accumulation_steps = int(state.config["gradient_accumulation_steps"])
        current_optimizer_step = state.snapshot.optimizer_step
        current_value_bias = state.snapshot.value_bias
        minibatch_count = max(1, math.ceil(len(samples) / minibatch_target_samples))
        optimizer_steps_applied = max(
            1, math.ceil(minibatch_count / gradient_accumulation_steps)
        )
        next_optimizer_step = current_optimizer_step + optimizer_steps_applied
        summary = self.kernel.summarize_batch(
            state,
            request["update_id"],
            samples,
            len(admitted_replays),
            next_optimizer_step,
            optimizer_steps_applied,
            current_value_bias,
        )
        effective_learning_rate = summary.effective_learning_rate
        snapshot = state.snapshot
        snapshot.optimizer_momentum = (
            snapshot.optimizer_momentum * (1.0 - effective_learning_rate)
            + summary.clipped_gradient_norm * effective_learning_rate
        )
        snapshot.value_bias = (
            snapshot.value_bias * (1.0 - effective_learning_rate)
            + summary.reward_mean * effective_learning_rate
        )
        snapshot.running_reward_mean = (
            snapshot.running_reward_mean * 0.7 + summary.reward_mean * 0.3
        )
        snapshot.running_reward_variance = (
            snapshot.running_reward_variance * 0.7
            + (summary.reward_stddev**2) * 0.3
        )
        snapshot.running_kl_mean = (
            snapshot.running_kl_mean * 0.7 + summary.kl_penalty * 0.3
        )
        snapshot.loss_scale = max(
            snapshot.loss_scale * (1.0 - effective_learning_rate), 1.0
        ) + summary.entropy_bonus * effective_learning_rate
        snapshot.optimizer_step = next_optimizer_step
        snapshot.policy_sequence = int(request["target_policy_sequence"])
        snapshot.processed_replay_count += len(admitted_replays)
        snapshot.processed_sample_count += len(samples)
        snapshot.processed_token_count += sum(
            int(replay["token_count"]) for replay in admitted_replays
        )
        state.session.processed_items = snapshot.processed_sample_count
        state.session.optimizer_step = next_optimizer_step
        summary.value_bias = snapshot.value_bias
        snapshot.last_backend_state_reference = (
            f"native-rl://{state.session.session_id}/policy-"
            f"{request['target_policy_sequence']}/step-{next_optimizer_step}"
        )
        snapshot.last_update = summary
        return {
            "committed_step": next_optimizer_step,
            "backend_state_reference": snapshot.last_backend_state_reference,
            "applied_replay_trace_ids": [
                replay["replay_trace_id"] for replay in admitted_replays
            ],
        }

    def write_checkpoint(
        self, session_id: str | None, payload: RlWriteCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload.checkpoint
        bundle = {
            "checkpoint_id": checkpoint["record"]["checkpoint_id"],
            "session_id": state.session.session_id,
            "backend_state_reference": checkpoint["backend_state_reference"],
            "job_id": state.snapshot.job_id,
            "model_version_id": state.assets["model_version_id"],
            "adapter_version_id": state.assets.get("adapter_version_id"),
            "reference_model_version_id": state.assets.get("reference_model_version_id"),
            "reward_model_version_id": state.assets.get("reward_model_version_id"),
            "verifier_model_version_id": state.assets.get("verifier_model_version_id"),
            "policy_sequence": checkpoint["policy_sequence"],
            "optimizer_step": checkpoint["committed_step"],
            "policy_params": list(state.policy_params),
            "value_params": list(state.value_params),
            "policy_first_moment": list(state.policy_first_moment),
            "policy_second_moment": list(state.policy_second_moment),
            "value_first_moment": list(state.value_first_moment),
            "value_second_moment": list(state.value_second_moment),
            "snapshot": state.snapshot.to_json(),
        }
        directory = (
            Path(state.config["artifact_root"])
            / "checkpoints"
            / checkpoint["record"]["checkpoint_id"]
        )
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json_write(directory / "state.json", bundle)
        persist_asset_contract(directory, state.assets)
        state.checkpoints[checkpoint["backend_state_reference"]] = copy.deepcopy(bundle)
        state.snapshot.last_checkpoint_id = checkpoint["record"]["checkpoint_id"]
        state.snapshot.last_backend_state_reference = checkpoint["backend_state_reference"]
        state.session.checkpoint_path = str(directory / "state.json")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint["record"]["checkpoint_id"],
            "checkpoint_path": state.session.checkpoint_path,
        }

    def publish_policy(self, session_id: str | None, payload: RlPublishPolicyPayload) -> JsonDict:
        state = self.require_session(session_id)
        publication = payload.publication
        state.snapshot.policy_sequence = int(publication["policy"]["sequence"])
        state.snapshot.published_policy_count += 1
        state.snapshot.published_policy_ids.append(publication["publication_id"])
        bundle = {
            "publication": publication,
            "backend_name": "pytorch_rl",
            "session_id": state.session.session_id,
        }
        path = (
            Path(state.config["artifact_root"])
            / "publications"
            / f"{publication['publication_id']}.json"
        )
        atomic_json_write(path, bundle)
        publication_directory = Path(state.config["artifact_root"]) / "publications" / publication[
            "publication_id"
        ]
        persist_asset_contract(publication_directory, state.assets)
        return publication

    def require_session(self, session_id: str | None) -> RlSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.rl_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown rl session_id {session.session_id}") from exc

    @staticmethod
    def _read_json(path: Path) -> JsonDict:
        return cast(JsonDict, dict(__import__("json").loads(path.read_text(encoding="utf-8"))))
