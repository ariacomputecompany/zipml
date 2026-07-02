from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .common import atomic_json_write, require_torch, utc_now
from .models import JsonDict, SftSessionState, WorkerSession
from .torch_ops import arange, int64_tensor, softmax, stack, tensor, zeros

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


class SftBackend:
    def __init__(self, runtime: "TrainerWorkerRuntime") -> None:
        self.runtime = runtime

    def start_session(self, payload: JsonDict) -> JsonDict:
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
            started_at=utc_now(),
        )
        trainer_state = self.initial_state(update_mode, assets)
        gradients = self.empty_gradients(assets, trainer_state)
        self.runtime.sessions[session.session_id] = session
        self.runtime.sft_sessions[session.session_id] = SftSessionState(
            session=session,
            assets=assets,
            config=config,
            trainer_state=trainer_state,
            gradients=gradients,
            token_to_id=self.build_token_to_id(assets["tokenizer"]),
            base_weights=tensor(assets["model"]["base_weights"]),
        )
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_sft",
            "update_mode": update_mode,
        }

    def restore_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload["checkpoint"]
        checkpoint_path = (
            Path(state.config["artifact_root"])
            / "checkpoints"
            / checkpoint["record"]["checkpoint_id"]
            / "state.json"
        )
        persisted = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        state.trainer_state = self.tensorize_state(persisted["state"])
        state.gradients = self.empty_gradients(state.assets, state.trainer_state)
        state.session.checkpoint_path = str(checkpoint_path)
        state.session.optimizer_step = int(state.trainer_state["optimizer"]["step"])
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": str(checkpoint_path),
        }

    def run_micro_batch(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        slice_payload = payload["slice"]
        start = int(slice_payload["start_sample"])
        count = int(slice_payload["sample_count"])
        end = start + count
        dataset = self.load_dataset(state, slice_payload["storage_uri"])
        samples = dataset[start:end]
        if len(samples) != count:
            raise ValueError(
                f"dataset slice {start}..{end} is out of range for {slice_payload['storage_uri']}"
            )
        packed = self.prepare_packed_batch(state, samples)
        self.accumulate_batch_gradients(
            state,
            state.trainer_state,
            state.gradients,
            packed,
        )
        state.session.processed_items += count
        return {"samples_processed": count}

    def finish_optimizer_step(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        self.apply_optimizer_step(state.config, state.trainer_state, state.gradients)
        state.gradients = self.empty_gradients(state.assets, state.trainer_state)
        state.session.optimizer_step = int(state.trainer_state["optimizer"]["step"])
        durable_state_size_bytes = len(
            json.dumps(self.state_to_json(state.trainer_state), sort_keys=True).encode("utf-8")
        )
        optimizer_step = int(payload["optimizer_step"])
        window_id = str(payload["window_id"])
        return {
            "optimizer_step_completed": optimizer_step,
            "backend_state_reference": f"{window_id}:optimizer_step:{optimizer_step}",
            "durable_state_size_bytes": durable_state_size_bytes,
        }

    def write_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload["checkpoint"]
        checkpoint_id = checkpoint["record"]["checkpoint_id"]
        directory = Path(state.config["artifact_root"]) / "checkpoints" / checkpoint_id
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json_write(
            directory / "state.json",
            {
                "session_id": state.session.session_id,
                "state": self.state_to_json(state.trainer_state),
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

    def publish_export(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        export = payload["export"]
        directory = Path(state.config["artifact_root"]) / "exports" / export["artifact_id"]
        directory.mkdir(parents=True, exist_ok=True)
        merged_weights = self.merged_weights(state.base_weights, state.trainer_state)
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
        atomic_json_write(directory / "publication_assets.json", export["publication_assets"])
        return {
            "artifact_id": export["artifact_id"],
            "publication_id": export["publication_id"],
        }

    def require_session(self, session_id: str | None) -> SftSessionState:
        session = self.runtime._require_session(session_id)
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

    def initial_state(self, update_mode: str, assets: JsonDict) -> JsonDict:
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
                    "left": self.tensor_zeros((vocab_size, rank)),
                    "right": self.tensor_zeros((rank, vocab_size)),
                },
                "optimizer": {
                    "step": 0,
                    "full_weight": None,
                    "adapter_left": self.adam_state(vocab_size, rank),
                    "adapter_right": self.adam_state(rank, vocab_size),
                },
            }
        return {
            "update_mode": update_mode,
            "full_weights": self.tensor(assets["model"]["base_weights"]),
            "adapter": None,
            "optimizer": {
                "step": 0,
                "full_weight": self.adam_state(vocab_size, vocab_size),
                "adapter_left": None,
                "adapter_right": None,
            },
        }

    def empty_gradients(self, assets: JsonDict, trainer_state: JsonDict) -> JsonDict:
        vocab_size = len(assets["tokenizer"]["vocab"])
        if trainer_state["update_mode"] == "adapter":
            rank = int(trainer_state["adapter"]["rank"])
            return {
                "full_weight": None,
                "adapter_left": self.tensor_zeros((vocab_size, rank)),
                "adapter_right": self.tensor_zeros((rank, vocab_size)),
            }
        return {
            "full_weight": self.tensor_zeros((vocab_size, vocab_size)),
            "adapter_left": None,
            "adapter_right": None,
        }

    def prepare_packed_batch(
        self, state: SftSessionState, samples: list[dict[str, str]]
    ) -> JsonDict:
        tokenizer = state.assets["tokenizer"]
        token_map = state.token_to_id
        max_sequence_length = int(state.assets["model"]["sequence_length"])
        if max_sequence_length < 2:
            raise ValueError("sequence length must be at least two tokens")

        input_token_ids: list[int] = []
        label_token_ids: list[int] = []
        response_mask: list[bool] = []
        current_pack_len = 0

        for sample in samples:
            prompt_tokens = self.encode(tokenizer, token_map, sample["prompt"])
            response_tokens = self.encode(tokenizer, token_map, sample["response"])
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
    def build_token_to_id(tokenizer: JsonDict) -> dict[str, int]:
        return {token: index for index, token in enumerate(tokenizer["vocab"])}

    @staticmethod
    def encode(tokenizer: JsonDict, token_map: dict[str, int], text: str) -> list[int]:
        unk = int(tokenizer["unk_token_id"])
        return [token_map.get(token, unk) for token in text.split()]

    def accumulate_batch_gradients(
        self,
        state: SftSessionState,
        trainer_state: JsonDict,
        gradients: JsonDict,
        packed: JsonDict,
    ) -> None:
        supervised_positions = sum(1 for masked in packed["response_mask"] if masked)
        if supervised_positions == 0:
            return

        merged_weights = self.merged_weights(state.base_weights, trainer_state)
        input_ids = int64_tensor(packed["input_token_ids"])
        target_ids = int64_tensor(packed["label_token_ids"])
        logits = merged_weights.index_select(0, input_ids)
        gradient_rows = softmax(logits, dim=1)
        gradient_rows[arange(int(target_ids.shape[0])), target_ids] -= 1.0
        scale = 1.0 / supervised_positions
        gradient_rows *= scale

        if not all(packed["response_mask"]):
            include_indices = [
                index for index, include_loss in enumerate(packed["response_mask"]) if include_loss
            ]
            include_index_tensor = int64_tensor(include_indices)
            input_ids = input_ids.index_select(0, include_index_tensor)
            gradient_rows = gradient_rows.index_select(0, include_index_tensor)

        if trainer_state["update_mode"] == "full_weight":
            gradients["full_weight"].index_add_(0, input_ids, gradient_rows)
            return

        adapter = trainer_state["adapter"]
        rank = int(adapter["rank"])
        scale_factor = 0.0 if rank == 0 else float(adapter["alpha"]) / rank
        if scale_factor == 0.0:
            return

        left_grad_rows = gradient_rows @ adapter["right"].transpose(0, 1)
        gradients["adapter_left"].index_add_(0, input_ids, left_grad_rows * scale_factor)
        selected_left = adapter["left"].index_select(0, input_ids)
        gradients["adapter_right"] += selected_left.transpose(0, 1) @ gradient_rows * scale_factor

    def apply_optimizer_step(
        self,
        config: JsonDict,
        trainer_state: JsonDict,
        gradients: JsonDict,
    ) -> None:
        grad_norm = self.gradient_global_norm(gradients)
        max_grad_norm = float(config["max_grad_norm"])
        clip_scale = max_grad_norm / grad_norm if grad_norm > max_grad_norm else 1.0
        step = int(trainer_state["optimizer"]["step"]) + 1
        learning_rate = self.scheduled_learning_rate(
            float(config["learning_rate"]),
            int(config["warmup_steps"]),
            step,
        )

        if trainer_state["update_mode"] == "full_weight":
            self.adamw_update(
                trainer_state["full_weights"],
                gradients["full_weight"],
                trainer_state["optimizer"]["full_weight"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
        else:
            self.adamw_update(
                trainer_state["adapter"]["left"],
                gradients["adapter_left"],
                trainer_state["optimizer"]["adapter_left"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
            self.adamw_update(
                trainer_state["adapter"]["right"],
                gradients["adapter_right"],
                trainer_state["optimizer"]["adapter_right"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
        trainer_state["optimizer"]["step"] = step

    def merged_weights(self, base_weights: Any, trainer_state: JsonDict) -> Any:
        if trainer_state["update_mode"] == "full_weight":
            return trainer_state["full_weights"].clone()
        adapter = trainer_state["adapter"]
        rank = int(adapter["rank"])
        if rank == 0:
            return base_weights.clone()
        scale = float(adapter["alpha"]) / rank
        return base_weights + (adapter["left"] @ adapter["right"]) * scale

    @staticmethod
    def gradient_global_norm(gradients: JsonDict) -> float:
        pieces = []
        for name in ["full_weight", "adapter_left", "adapter_right"]:
            tensor = gradients.get(name)
            if tensor is not None:
                pieces.append((tensor * tensor).sum())
        if not pieces:
            return 1e-12
        total = stack(pieces).sum().sqrt().item()
        return max(float(total), 1e-12)

    @staticmethod
    def scheduled_learning_rate(base_lr: float, warmup_steps: int, step: int) -> float:
        if warmup_steps == 0 or step > warmup_steps:
            return base_lr
        return base_lr * (step / warmup_steps)

    def adamw_update(
        self,
        params: Any,
        grads: Any,
        optimizer: JsonDict,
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

    def adam_state(self, rows: int, cols: int) -> JsonDict:
        return {
            "first_moment": self.tensor_zeros((rows, cols)),
            "second_moment": self.tensor_zeros((rows, cols)),
        }

    def state_to_json(self, trainer_state: JsonDict) -> JsonDict:
        result: JsonDict = {
            "update_mode": trainer_state["update_mode"],
            "full_weights": None
            if trainer_state["full_weights"] is None
            else trainer_state["full_weights"].tolist(),
            "adapter": None,
            "optimizer": {
                "step": int(trainer_state["optimizer"]["step"]),
                "full_weight": self.adam_state_to_json(
                    trainer_state["optimizer"]["full_weight"]
                ),
                "adapter_left": self.adam_state_to_json(
                    trainer_state["optimizer"]["adapter_left"]
                ),
                "adapter_right": self.adam_state_to_json(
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

    def adam_state_to_json(self, state: JsonDict | None) -> JsonDict | None:
        if state is None:
            return None
        return {
            "first_moment": state["first_moment"].tolist(),
            "second_moment": state["second_moment"].tolist(),
        }

    def tensorize_state(self, payload: JsonDict) -> JsonDict:
        adapter = payload.get("adapter")
        return {
            "update_mode": payload["update_mode"],
            "full_weights": None
            if payload.get("full_weights") is None
            else self.tensor(payload["full_weights"]),
            "adapter": None
            if adapter is None
            else {
                "rank": int(adapter["rank"]),
                "alpha": float(adapter["alpha"]),
                "left": self.tensor(adapter["left"]),
                "right": self.tensor(adapter["right"]),
            },
            "optimizer": {
                "step": int(payload["optimizer"]["step"]),
                "full_weight": self.tensor_adam_state(payload["optimizer"]["full_weight"]),
                "adapter_left": self.tensor_adam_state(payload["optimizer"]["adapter_left"]),
                "adapter_right": self.tensor_adam_state(payload["optimizer"]["adapter_right"]),
            },
        }

    def tensor_adam_state(self, state: JsonDict | None) -> JsonDict | None:
        if state is None:
            return None
        return {
            "first_moment": self.tensor(state["first_moment"]),
            "second_moment": self.tensor(state["second_moment"]),
        }

    def tensor(self, value: Any) -> Any:
        return tensor(value)

    def tensor_zeros(self, shape: tuple[int, int]) -> Any:
        return zeros(shape)
