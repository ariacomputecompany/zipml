from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING

from .asset_contracts import normalize_sft_assets, persist_asset_contract
from .common import atomic_json_write, require_torch, utc_now
from .models import (
    JsonDict,
    SftFinishOptimizerStepPayload,
    SftPublishExportPayload,
    SftRestoreCheckpointPayload,
    SftRunMicroBatchPayload,
    SftSessionState,
    SftStartSessionPayload,
    SftWriteCheckpointPayload,
    WorkerSession,
)
from .sft_kernel import SftKernel
from .torch_ops import tensor

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


class SftBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.kernel = SftKernel()

    def start_session(self, payload: SftStartSessionPayload) -> JsonDict:
        require_torch()
        request = payload.request
        identity = request["identity"]
        job = identity["job"]
        update_mode = identity["update_mode"]
        assets = normalize_sft_assets(request, payload.assets, payload.config)
        config = copy.deepcopy(payload.config)
        artifact_root = Path(str(config["artifact_root"]))
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "exports").mkdir(parents=True, exist_ok=True)

        if job["model_version_id"] != assets["model"]["model_version_id"]:
            raise ValueError(
                "model asset "
                f"{assets['model']['model_version_id']} does not match job model "
                f"{job['model_version_id']}"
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
                    "adapter asset "
                    f"{configured['adapter_version_id']} does not match job adapter "
                    f"{adapter_id}"
                )

        session = WorkerSession(
            session_id=f"{job['job_id']}:pytorch_sft",
            runtime_family="sft",
            model_ref=job["model_version_id"],
            metadata={"update_mode": update_mode},
            started_at=utc_now(),
        )
        trainer_state = self.kernel.initial_state(update_mode, assets)
        gradients = self.kernel.empty_gradients(assets, trainer_state)
        self.runtime.sessions[session.session_id] = session
        self.runtime.sft_sessions[session.session_id] = SftSessionState(
            session=session,
            assets=assets,
            config=config,
            trainer_state=trainer_state,
            gradients=gradients,
            token_to_id=self.kernel.build_token_to_id(assets["tokenizer"]),
            base_weights=tensor(assets["model"]["base_weights"]),
        )
        persist_asset_contract(artifact_root, assets)
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_sft",
            "update_mode": update_mode,
        }

    def restore_checkpoint(
        self, session_id: str | None, payload: SftRestoreCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload.checkpoint
        checkpoint_path = (
            Path(state.config["artifact_root"])
            / "checkpoints"
            / checkpoint["record"]["checkpoint_id"]
            / "state.json"
        )
        asset_contract_path = checkpoint_path.with_name("asset_manifest.json")
        if asset_contract_path.exists():
            persisted_contract = json.loads(asset_contract_path.read_text(encoding="utf-8"))
            current_contract = state.assets["manifest"]
            if persisted_contract["revision_identity"] != current_contract["revision_identity"]:
                raise ValueError(
                    "checkpoint asset manifest revision does not match current sft session assets"
                )
        persisted = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        state.trainer_state = self.kernel.tensorize_state(persisted["state"])
        state.gradients = self.kernel.empty_gradients(state.assets, state.trainer_state)
        state.session.checkpoint_path = str(checkpoint_path)
        state.session.optimizer_step = state.trainer_state.optimizer.step
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": str(checkpoint_path),
        }

    def run_micro_batch(self, session_id: str | None, payload: SftRunMicroBatchPayload) -> JsonDict:
        state = self.require_session(session_id)
        slice_payload = payload.batch_slice
        start = int(slice_payload["start_sample"])
        count = int(slice_payload["sample_count"])
        end = start + count
        dataset = self.load_dataset(state, slice_payload["storage_uri"])
        samples = dataset[start:end]
        if len(samples) != count:
            raise ValueError(
                f"dataset slice {start}..{end} is out of range for {slice_payload['storage_uri']}"
            )
        packed = self.kernel.prepare_packed_batch(state, samples)
        self.kernel.accumulate_batch_gradients(
            state,
            state.trainer_state,
            state.gradients,
            packed,
        )
        state.session.processed_items += count
        return {"samples_processed": count}

    def finish_optimizer_step(
        self, session_id: str | None, payload: SftFinishOptimizerStepPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        self.kernel.apply_optimizer_step(state.config, state.trainer_state, state.gradients)
        state.gradients = self.kernel.empty_gradients(state.assets, state.trainer_state)
        state.session.optimizer_step = state.trainer_state.optimizer.step
        durable_state_size_bytes = len(
            json.dumps(self.kernel.state_to_json(state.trainer_state), sort_keys=True).encode(
                "utf-8"
            )
        )
        optimizer_step = payload.optimizer_step
        window_id = payload.window_id
        return {
            "optimizer_step_completed": optimizer_step,
            "backend_state_reference": f"{window_id}:optimizer_step:{optimizer_step}",
            "durable_state_size_bytes": durable_state_size_bytes,
        }

    def write_checkpoint(
        self, session_id: str | None, payload: SftWriteCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload.checkpoint
        checkpoint_id = checkpoint["record"]["checkpoint_id"]
        directory = Path(state.config["artifact_root"]) / "checkpoints" / checkpoint_id
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json_write(
            directory / "state.json",
            {
                "session_id": state.session.session_id,
                "state": self.kernel.state_to_json(state.trainer_state),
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
        persist_asset_contract(directory, state.assets)
        state.session.checkpoint_path = str(directory / "state.json")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def publish_export(self, session_id: str | None, payload: SftPublishExportPayload) -> JsonDict:
        state = self.require_session(session_id)
        export = payload.export
        directory = Path(state.config["artifact_root"]) / "exports" / export["artifact_id"]
        directory.mkdir(parents=True, exist_ok=True)
        merged_weights = self.kernel.merged_weights(state.base_weights, state.trainer_state)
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
        persist_asset_contract(directory, state.assets)
        atomic_json_write(directory / "tokenizer.json", state.assets["tokenizer"])
        atomic_json_write(directory / "model.json", state.assets["model"])
        if state.assets.get("adapter") is not None:
            atomic_json_write(directory / "adapter.json", state.assets["adapter"])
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
        atomic_json_write(directory / "publication_assets.json", export["publication_assets"])
        return {
            "artifact_id": export["artifact_id"],
            "publication_id": export["publication_id"],
        }

    def require_session(self, session_id: str | None) -> SftSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.sft_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown sft session_id {session.session_id}") from exc

    def load_dataset(self, state: SftSessionState, storage_uri: str) -> list[dict[str, str]]:
        path = self.resolve_storage_path(storage_uri)
        if path not in state.dataset_cache:
            lines = path.read_text(encoding="utf-8").splitlines()
            state.dataset_cache[path] = [json.loads(line) for line in lines if line.strip()]
        return state.dataset_cache[path]

    @staticmethod
    def resolve_storage_path(storage_uri: str) -> Path:
        if storage_uri.startswith("file://"):
            return Path(storage_uri.removeprefix("file://"))
        path = Path(storage_uri)
        if path.is_absolute() or path.exists():
            return path
        raise ValueError(f"unsupported dataset storage uri {storage_uri}")
