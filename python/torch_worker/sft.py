from __future__ import annotations

import copy
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .asset_contracts import normalize_sft_assets, persist_asset_contract
from .common import atomic_json_write, materialize_state_tensor, require_torch, utc_now
from .decoder_only_transformer import DecoderOnlyTransformerConfig, DecoderOnlyTransformerLm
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


@dataclass(slots=True)
class _LoadedDecoderOnlySftSession:
    session_id: str
    update_mode: str
    assets: JsonDict
    config: JsonDict
    tokenizer: JsonDict
    token_to_id: dict[str, int]
    model_config: DecoderOnlyTransformerConfig
    base_state: dict[str, Any]
    trainable_state: dict[str, Any]
    model: DecoderOnlyTransformerLm
    optimizer: Any
    device: Any
    device_kind: str
    precision: str
    scheduler_step: int = 0
    dataset_cache: dict[Path, list[dict[str, str]]] = field(default_factory=dict)


class SftBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.kernel = SftKernel()
        self.loaded_decoder_sessions: dict[str, _LoadedDecoderOnlySftSession] = {}

    def start_session(self, payload: SftStartSessionPayload) -> JsonDict:
        require_torch()
        request = payload.request
        identity = request["identity"]
        job = cast(JsonDict, identity["job"])
        update_mode = str(identity["update_mode"])
        assets = normalize_sft_assets(request, payload.assets, payload.config)
        config = copy.deepcopy(payload.config)
        artifact_root = Path(str(config["artifact_root"]))
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "exports").mkdir(parents=True, exist_ok=True)

        session = WorkerSession(
            session_id=f"{job['job_id']}:pytorch_sft",
            runtime_family="sft",
            model_ref=str(job["model_version_id"]),
            metadata={"update_mode": update_mode},
            started_at=utc_now(),
        )
        self.runtime.sessions[session.session_id] = session

        if self._is_decoder_only_assets(assets):
            loaded = self._start_decoder_only_session(session, assets, config, update_mode)
            self.loaded_decoder_sessions[session.session_id] = loaded
            session.metadata.update(
                {
                    "model_family": loaded.model_config.model_family,
                    "device_kind": loaded.device_kind,
                    "precision": loaded.precision,
                    "execution_mode": f"decoder_only_{loaded.update_mode}",
                }
            )
        else:
            trainer_state = self.kernel.initial_state(update_mode, assets)
            gradients = self.kernel.empty_gradients(assets, trainer_state)
            self.runtime.sft_sessions[session.session_id] = SftSessionState(
                session=session,
                assets=assets,
                config=config,
                trainer_state=trainer_state,
                gradients=gradients,
                token_to_id=self.kernel.build_token_to_id(assets["tokenizer"]),
                base_weights=tensor(assets["model"]["base_weights"]),
            )
            session.metadata["execution_mode"] = "legacy_matrix"

        persist_asset_contract(artifact_root, assets)
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_sft",
            "update_mode": update_mode,
        }

    def restore_checkpoint(
        self, session_id: str | None, payload: SftRestoreCheckpointPayload
    ) -> JsonDict:
        session = self.runtime.require_session(session_id)
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            checkpoint = payload.checkpoint
            directory = Path(loaded.config["artifact_root"]) / "checkpoints" / checkpoint["record"][
                "checkpoint_id"
            ]
            asset_contract_path = directory / "asset_manifest.json"
            if asset_contract_path.exists():
                persisted_contract = json.loads(asset_contract_path.read_text(encoding="utf-8"))
                current_contract = loaded.assets["manifest"]
                if persisted_contract["revision_identity"] != current_contract["revision_identity"]:
                    raise ValueError(
                        "checkpoint asset manifest revision does not match current sft session assets"
                    )
            checkpoint_path = directory / "training_state.pt"
            self._restore_decoder_only_checkpoint(loaded, checkpoint_path)
            session.checkpoint_path = str(checkpoint_path)
            session.optimizer_step = loaded.scheduler_step
            return {
                "session_id": session.session_id,
                "checkpoint_path": str(checkpoint_path),
            }

        state = self.require_legacy_session(session_id)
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

    def run_micro_batch(
        self, session_id: str | None, payload: SftRunMicroBatchPayload
    ) -> JsonDict:
        session = self.runtime.require_session(session_id)
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            slice_payload = payload.batch_slice
            start = int(slice_payload["start_sample"])
            count = int(slice_payload["sample_count"])
            end = start + count
            dataset = self._load_decoder_dataset(loaded, str(slice_payload["storage_uri"]))
            samples = dataset[start:end]
            if len(samples) != count:
                raise ValueError(
                    f"dataset slice {start}..{end} is out of range for {slice_payload['storage_uri']}"
                )
            self._accumulate_decoder_only_micro_batch(loaded, samples)
            session.processed_items += count
            return {"samples_processed": count}

        state = self.require_legacy_session(session_id)
        slice_payload = payload.batch_slice
        start = int(slice_payload["start_sample"])
        count = int(slice_payload["sample_count"])
        end = start + count
        dataset = self.load_legacy_dataset(state, str(slice_payload["storage_uri"]))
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
        session = self.runtime.require_session(session_id)
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            self._finish_decoder_only_optimizer_step(loaded)
            session.optimizer_step = loaded.scheduler_step
            return {
                "optimizer_step_completed": int(payload.optimizer_step),
                "backend_state_reference": (
                    f"{payload.window_id}:optimizer_step:{payload.optimizer_step}"
                ),
                "durable_state_size_bytes": self._decoder_durable_state_size_bytes(loaded),
            }

        state = self.require_legacy_session(session_id)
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
        session = self.runtime.require_session(session_id)
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            checkpoint = payload.checkpoint
            checkpoint_id = str(checkpoint["record"]["checkpoint_id"])
            directory = Path(loaded.config["artifact_root"]) / "checkpoints" / checkpoint_id
            directory.mkdir(parents=True, exist_ok=True)
            self._write_decoder_only_checkpoint(loaded, directory)
            self._write_checkpoint_sidecars(directory, checkpoint)
            persist_asset_contract(directory, loaded.assets)
            checkpoint_path = directory / "training_state.pt"
            session.checkpoint_path = str(checkpoint_path)
            return {
                "session_id": session.session_id,
                "checkpoint_id": checkpoint_id,
                "checkpoint_path": str(checkpoint_path),
            }

        state = self.require_legacy_session(session_id)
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
        self._write_checkpoint_sidecars(directory, checkpoint)
        persist_asset_contract(directory, state.assets)
        state.session.checkpoint_path = str(directory / "state.json")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def publish_export(self, session_id: str | None, payload: SftPublishExportPayload) -> JsonDict:
        session = self.runtime.require_session(session_id)
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            export = payload.export
            directory = Path(loaded.config["artifact_root"]) / "exports" / export["artifact_id"]
            directory.mkdir(parents=True, exist_ok=True)
            torch_module = require_torch()
            export_state = (
                self._merged_decoder_state(
                    loaded.base_state,
                    loaded.trainable_state,
                    loaded.update_mode,
                )
                if export["artifact_kind"] == "merged_model"
                else loaded.trainable_state
            )
            torch_module.save(
                {
                    "model_config": self._decoder_config_to_json(loaded.model_config),
                    "state": self._cpu_state_dict(export_state),
                    "update_mode": loaded.update_mode,
                    "adapter_config": loaded.assets.get("adapter"),
                    "precision": loaded.precision,
                    "checkpoint_id": export["checkpoint_id"],
                },
                directory / "model.pt",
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
                    "precision": loaded.precision,
                    "model_format": (
                        "torch_state_dict"
                        if export["artifact_kind"] == "merged_model"
                        else "lora_adapter_state_dict"
                    ),
                },
            )
            persist_asset_contract(directory, loaded.assets)
            atomic_json_write(directory / "tokenizer.json", loaded.tokenizer)
            atomic_json_write(
                directory / "model_config.json",
                self._decoder_config_to_json(loaded.model_config),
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
            atomic_json_write(directory / "publication_assets.json", export["publication_assets"])
            return {
                "artifact_id": export["artifact_id"],
                "publication_id": export["publication_id"],
            }

        state = self.require_legacy_session(session_id)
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

    def require_legacy_session(self, session_id: str | None) -> SftSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.sft_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown sft session_id {session.session_id}") from exc

    def load_legacy_dataset(
        self, state: SftSessionState, storage_uri: str
    ) -> list[dict[str, str]]:
        path = self.resolve_storage_path(storage_uri)
        if path not in state.dataset_cache:
            lines = path.read_text(encoding="utf-8").splitlines()
            state.dataset_cache[path] = [json.loads(line) for line in lines if line.strip()]
        return state.dataset_cache[path]

    def _start_decoder_only_session(
        self,
        session: WorkerSession,
        assets: JsonDict,
        config: JsonDict,
        update_mode: str,
    ) -> _LoadedDecoderOnlySftSession:
        if update_mode not in {"full_weight", "adapter"}:
            raise ValueError(f"unsupported decoder-only pytorch sft update_mode {update_mode!r}")
        torch_module = require_torch()
        requested_precision = str(config.get("precision") or "float32")
        device, device_kind, precision, dtype = self._select_device_and_dtype(
            torch_module, requested_precision
        )
        tokenizer = cast(JsonDict, assets["tokenizer"])
        model_config_asset = cast(JsonDict, assets["model_config"])
        policy_model_asset = cast(JsonDict, assets["policy_model"])
        model_config = DecoderOnlyTransformerConfig.from_path(
            self.resolve_storage_path(str(model_config_asset["path"]))
        )
        state_payload = cast(
            JsonDict,
            json.loads(
                self.resolve_storage_path(str(policy_model_asset["path"])).read_text(
                    encoding="utf-8"
                )
            ),
        )
        raw_state = cast(JsonDict, state_payload["state"])
        base_state = self._tensor_state_dict(
            raw_state,
            torch_module,
            device,
            dtype,
            requires_grad=update_mode == "full_weight",
        )
        trainable_state = (
            base_state
            if update_mode == "full_weight"
            else self._initialize_lora_state(assets, base_state, torch_module, device, dtype)
        )
        merged_state = self._merged_decoder_state(base_state, trainable_state, update_mode)
        model = DecoderOnlyTransformerLm.from_state(
            torch_module=torch_module,
            config=model_config,
            state=merged_state,
        )
        optimizer = torch_module.optim.AdamW(
            self._optimizer_tensors(trainable_state),
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
        )
        return _LoadedDecoderOnlySftSession(
            session_id=session.session_id,
            update_mode=update_mode,
            assets=assets,
            config=config,
            tokenizer=tokenizer,
            token_to_id=self.kernel.build_token_to_id(tokenizer),
            model_config=model_config,
            base_state=base_state,
            trainable_state=trainable_state,
            model=model,
            optimizer=optimizer,
            device=device,
            device_kind=device_kind,
            precision=precision,
        )

    def _load_decoder_dataset(
        self, loaded: _LoadedDecoderOnlySftSession, storage_uri: str
    ) -> list[dict[str, str]]:
        path = self.resolve_storage_path(storage_uri)
        if path not in loaded.dataset_cache:
            lines = path.read_text(encoding="utf-8").splitlines()
            loaded.dataset_cache[path] = [json.loads(line) for line in lines if line.strip()]
        return loaded.dataset_cache[path]

    def _accumulate_decoder_only_micro_batch(
        self,
        loaded: _LoadedDecoderOnlySftSession,
        samples: list[dict[str, str]],
    ) -> None:
        torch_module = require_torch()
        total_loss: Any | None = None
        total_supervised_tokens = 0
        for sample in samples:
            packed = self._prepare_decoder_sample(loaded, sample)
            if not packed["response_mask"]:
                continue
            input_ids = cast(list[int], packed["input_token_ids"])
            labels = cast(list[int], packed["label_token_ids"])
            response_mask = cast(list[bool], packed["response_mask"])
            model = self._materialize_decoder_model(loaded)
            hidden = model.hidden_states(input_ids, loaded.device)
            logits = hidden.matmul(model.lm_head_weight.transpose(0, 1))
            if model.lm_head_bias is not None:
                logits = logits + model.lm_head_bias
            include_indices = [
                index for index, include in enumerate(response_mask) if include
            ]
            if not include_indices:
                continue
            include_index_tensor = torch_module.tensor(
                include_indices, dtype=torch_module.int64, device=loaded.device
            )
            selected_logits = logits.index_select(0, include_index_tensor)
            selected_labels = torch_module.tensor(
                [labels[index] for index in include_indices],
                dtype=torch_module.int64,
                device=loaded.device,
            )
            loss = torch_module.nn.functional.cross_entropy(
                selected_logits,
                selected_labels,
                reduction="sum",
            )
            total_loss = loss if total_loss is None else total_loss + loss
            total_supervised_tokens += len(include_indices)
        if total_loss is None or total_supervised_tokens == 0:
            return
        (total_loss / total_supervised_tokens).backward()

    def _finish_decoder_only_optimizer_step(
        self, loaded: _LoadedDecoderOnlySftSession
    ) -> None:
        torch_module = require_torch()
        next_step = loaded.scheduler_step + 1
        learning_rate = self._scheduled_learning_rate(
            float(loaded.config["learning_rate"]),
            int(loaded.config["warmup_steps"]),
            next_step,
        )
        for group in loaded.optimizer.param_groups:
            group["lr"] = learning_rate
        torch_module.nn.utils.clip_grad_norm_(
            self._optimizer_tensors(loaded.trainable_state),
            max_norm=float(loaded.config["max_grad_norm"]),
        )
        loaded.optimizer.step()
        loaded.optimizer.zero_grad(set_to_none=True)
        loaded.scheduler_step = next_step

    def _write_decoder_only_checkpoint(
        self, loaded: _LoadedDecoderOnlySftSession, directory: Path
    ) -> None:
        torch_module = require_torch()
        payload = {
            "model_config": self._decoder_config_to_json(loaded.model_config),
            "update_mode": loaded.update_mode,
            "optimizer": loaded.optimizer.state_dict(),
            "scheduler_step": loaded.scheduler_step,
            "precision": loaded.precision,
        }
        if loaded.update_mode == "adapter":
            payload["adapter_state"] = self._cpu_state_dict(loaded.trainable_state)
            payload["adapter_config"] = loaded.assets["adapter"]
        else:
            payload["state"] = self._cpu_state_dict(loaded.trainable_state)
        torch_module.save(
            payload,
            directory / "training_state.pt",
        )
        atomic_json_write(directory / "tokenizer.json", loaded.tokenizer)
        atomic_json_write(
            directory / "model_config.json",
            self._decoder_config_to_json(loaded.model_config),
        )

    def _restore_decoder_only_checkpoint(
        self, loaded: _LoadedDecoderOnlySftSession, checkpoint_path: Path
    ) -> None:
        torch_module = require_torch()
        persisted = cast(
            JsonDict,
            torch_module.load(checkpoint_path, map_location=loaded.device, weights_only=False),
        )
        persisted_update_mode = str(persisted.get("update_mode") or "full_weight")
        if persisted_update_mode != loaded.update_mode:
            raise ValueError(
                f"checkpoint update_mode {persisted_update_mode!r} does not match active "
                f"session update_mode {loaded.update_mode!r}"
            )
        dtype = self._precision_dtype(torch_module, loaded.precision, loaded.device_kind)
        if loaded.update_mode == "adapter":
            loaded.trainable_state = self._tensor_state_dict(
                cast(JsonDict, persisted["adapter_state"]),
                torch_module,
                loaded.device,
                dtype,
                requires_grad=True,
            )
        else:
            loaded.base_state = self._tensor_state_dict(
                cast(JsonDict, persisted["state"]),
                torch_module,
                loaded.device,
                dtype,
                requires_grad=True,
            )
            loaded.trainable_state = loaded.base_state
        loaded.model = self._materialize_decoder_model(loaded)
        loaded.optimizer = torch_module.optim.AdamW(
            self._optimizer_tensors(loaded.trainable_state),
            lr=float(loaded.config["learning_rate"]),
            weight_decay=float(loaded.config["weight_decay"]),
        )
        loaded.optimizer.load_state_dict(persisted["optimizer"])
        loaded.scheduler_step = int(persisted["scheduler_step"])

    def _decoder_durable_state_size_bytes(
        self, loaded: _LoadedDecoderOnlySftSession
    ) -> int:
        torch_module = require_torch()
        buffer = io.BytesIO()
        torch_module.save(
            {
                "update_mode": loaded.update_mode,
                "state": self._cpu_state_dict(loaded.trainable_state),
                "optimizer": loaded.optimizer.state_dict(),
                "scheduler_step": loaded.scheduler_step,
            },
            buffer,
        )
        return int(buffer.tell())

    def _prepare_decoder_sample(
        self, loaded: _LoadedDecoderOnlySftSession, sample: dict[str, str]
    ) -> JsonDict:
        tokenizer = loaded.tokenizer
        prompt_tokens = self.kernel.encode(
            tokenizer,
            loaded.token_to_id,
            str(sample["prompt"]),
        )
        response_tokens = self.kernel.encode(
            tokenizer,
            loaded.token_to_id,
            str(sample["response"]),
        )
        sequence = [int(tokenizer["bos_token_id"]), *prompt_tokens]
        response_start = len(sequence)
        sequence.extend(response_tokens)
        sequence.append(int(tokenizer["eos_token_id"]))
        if len(sequence) > loaded.model_config.max_sequence_length:
            raise ValueError(
                "sft sample exceeds decoder-only model_config max_sequence_length"
            )
        input_token_ids = sequence[:-1]
        label_token_ids = sequence[1:]
        response_mask = [
            index + 1 >= response_start for index in range(len(input_token_ids))
        ]
        return {
            "input_token_ids": input_token_ids,
            "label_token_ids": label_token_ids,
            "response_mask": response_mask,
        }

    @staticmethod
    def _write_checkpoint_sidecars(directory: Path, checkpoint: JsonDict) -> None:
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
                "checkpoint_id": checkpoint["record"]["checkpoint_id"],
                "manifest_id": checkpoint["artifact_manifest"]["manifest_id"],
                "transfer_session_id": checkpoint["transfer_session"]["transfer_session_id"],
                "retention_policy_id": checkpoint["retention_policy"]["policy_id"],
                "lineage_id": checkpoint["artifact_lineage"]["lineage_id"],
            },
        )

    @staticmethod
    def _is_decoder_only_assets(assets: JsonDict) -> bool:
        return (
            isinstance(assets.get("model_config"), dict)
            and isinstance(assets.get("policy_model"), dict)
        )

    @staticmethod
    def _tensor_state_dict(
        raw_state: JsonDict,
        torch_module: Any,
        device: Any,
        dtype: Any,
        *,
        requires_grad: bool = True,
    ) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for name, value in raw_state.items():
            output[str(name)] = materialize_state_tensor(
                value, torch_module, device, dtype, requires_grad=requires_grad
            )
        return output

    def _materialize_decoder_model(
        self, loaded: _LoadedDecoderOnlySftSession
    ) -> DecoderOnlyTransformerLm:
        return DecoderOnlyTransformerLm.from_state(
            torch_module=require_torch(),
            config=loaded.model_config,
            state=self._merged_decoder_state(
                loaded.base_state,
                loaded.trainable_state,
                loaded.update_mode,
            ),
        )

    @staticmethod
    def _merged_decoder_state(
        base_state: dict[str, Any],
        trainable_state: dict[str, Any],
        update_mode: str,
    ) -> dict[str, Any]:
        if update_mode == "full_weight":
            return trainable_state
        merged = dict(base_state)
        for weight_name in _lora_target_weight_names(trainable_state):
            base_weight = base_state[weight_name]
            lora_a = trainable_state[f"{weight_name}.lora_a"]
            lora_b = trainable_state[f"{weight_name}.lora_b"]
            alpha = trainable_state[f"{weight_name}.lora_alpha"]
            rank = max(1, int(lora_a.shape[0]))
            merged[weight_name] = base_weight + (lora_b @ lora_a) * (alpha / rank)
        return merged

    @staticmethod
    def _initialize_lora_state(
        assets: JsonDict,
        base_state: dict[str, Any],
        torch_module: Any,
        device: Any,
        dtype: Any,
    ) -> dict[str, Any]:
        adapter = cast(JsonDict, assets["adapter"])
        rank = int(adapter["rank"])
        alpha = float(adapter["alpha"])
        target_modules = [str(module) for module in adapter["target_modules"]]
        target_weights = _resolve_lora_target_weights(base_state, target_modules)
        output: dict[str, Any] = {}
        generator = torch_module.Generator(device="cpu")
        generator.manual_seed(int(adapter.get("seed", 1337)))
        for weight_name in target_weights:
            weight = base_state[weight_name]
            if len(tuple(weight.shape)) != 2:
                raise ValueError(f"LoRA target {weight_name} must be a rank-2 tensor")
            out_features, in_features = (int(weight.shape[0]), int(weight.shape[1]))
            lora_a = torch_module.randn(
                (rank, in_features),
                generator=generator,
                dtype=dtype,
                device="cpu",
            ) * 0.01
            lora_b = torch_module.zeros((out_features, rank), dtype=dtype, device="cpu")
            output[f"{weight_name}.lora_a"] = lora_a.to(device=device).requires_grad_(True)
            output[f"{weight_name}.lora_b"] = lora_b.to(device=device).requires_grad_(True)
            output[f"{weight_name}.lora_alpha"] = torch_module.tensor(
                float(alpha), dtype=dtype, device=device
            )
        return output

    @staticmethod
    def _optimizer_tensors(state: dict[str, Any]) -> list[Any]:
        tensors = [
            tensor
            for name, tensor in state.items()
            if not name.endswith(".lora_alpha") and bool(getattr(tensor, "requires_grad", False))
        ]
        if not tensors:
            raise ValueError("optimizer requires at least one trainable tensor")
        return tensors

    @staticmethod
    def _cpu_state_dict(state: dict[str, Any]) -> dict[str, Any]:
        return {name: tensor.detach().cpu() for name, tensor in state.items()}

    @staticmethod
    def _decoder_config_to_json(config: DecoderOnlyTransformerConfig) -> JsonDict:
        return {
            "model_family": config.model_family,
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "max_sequence_length": config.max_sequence_length,
            "layer_norm_epsilon": config.layer_norm_epsilon,
            "scoring_pooling": config.scoring_pooling,
        }

    @staticmethod
    def _scheduled_learning_rate(
        base_learning_rate: float, warmup_steps: int, step: int
    ) -> float:
        if warmup_steps <= 0:
            return base_learning_rate
        warmup_scale = min(step / warmup_steps, 1.0)
        return base_learning_rate * warmup_scale

    @staticmethod
    def _select_device_and_dtype(
        torch_module: Any, requested_precision: str
    ) -> tuple[Any, str, str, Any]:
        if torch_module.cuda.is_available():
            device = torch_module.device("cuda")
            device_kind = "cuda"
            precision = requested_precision
            if precision in {"bf16", "bfloat16"}:
                return device, device_kind, "bf16", torch_module.bfloat16
            if precision in {"fp16", "float16"}:
                return device, device_kind, "fp16", torch_module.float16
            return device, device_kind, "float32", torch_module.float32
        device = torch_module.device("cpu")
        return (
            device,
            "cpu",
            "float32",
            SftBackend._precision_dtype(torch_module, "float32", "cpu"),
        )

    @staticmethod
    def _precision_dtype(torch_module: Any, precision: str, device_kind: str) -> Any:
        if precision == "bf16" and device_kind != "cpu":
            return torch_module.bfloat16
        return torch_module.float32

    @staticmethod
    def resolve_storage_path(storage_uri: str) -> Path:
        if storage_uri.startswith("file://"):
            return Path(storage_uri.removeprefix("file://"))
        path = Path(storage_uri)
        if path.is_absolute() or path.exists():
            return path
        raise ValueError(f"unsupported dataset storage uri {storage_uri}")


def _lora_target_weight_names(state: dict[str, Any]) -> list[str]:
    suffix = ".lora_a"
    return sorted(name.removesuffix(suffix) for name in state if name.endswith(suffix))


def _resolve_lora_target_weights(
    base_state: dict[str, Any], target_modules: list[str]
) -> list[str]:
    weight_names = [name for name in base_state if name.endswith(".weight")]
    matched: list[str] = []
    for target in target_modules:
        target_matches = [
            name
            for name in weight_names
            if name == target
            or name == f"{target}.weight"
            or name.endswith(f".{target}.weight")
        ]
        if not target_matches:
            raise ValueError(f"LoRA target module {target!r} did not match any model weight")
        matched.extend(target_matches)
    deduped = sorted(set(matched))
    if not deduped:
        raise ValueError("LoRA adapter must target at least one model weight")
    return deduped
