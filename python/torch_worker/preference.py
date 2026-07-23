from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .asset_contracts import normalize_preference_assets, persist_asset_contract
from .common import atomic_json_write, materialize_state_tensor, require_torch, utc_now
from .decoder_only_transformer import DecoderOnlyTransformerConfig, DecoderOnlyTransformerLm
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
from .sft_kernel import SftKernel

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


@dataclass(slots=True)
class _LoadedPreferenceSession:
    session_id: str
    assets: JsonDict
    config: JsonDict
    method: str
    beta: float
    tokenizer: JsonDict
    token_to_id: dict[str, int]
    model_config: DecoderOnlyTransformerConfig
    policy_state: dict[str, Any]
    reference_state: dict[str, Any]
    policy_model: DecoderOnlyTransformerLm
    reference_model: DecoderOnlyTransformerLm
    optimizer: Any
    device: Any
    device_kind: str
    precision: str
    optimizer_steps: int = 0


class PreferenceBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.kernel = SftKernel()
        self.loaded_sessions: dict[str, _LoadedPreferenceSession] = {}

    def start_session(self, payload: PreferenceStartSessionPayload) -> JsonDict:
        require_torch()
        request = payload.request
        seed = cast(JsonDict, request["seed"])
        job = cast(JsonDict, seed["job"])
        contract = cast(JsonDict, seed["contract"])
        method = str(contract["method"]).strip().lower()
        if method != "dpo":
            raise ValueError("pytorch preference runtime currently supports dpo only")
        assets = normalize_preference_assets(request, payload.assets, payload.config)
        config = copy.deepcopy(payload.config)
        artifact_root = Path(str(config["artifact_root"]))
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "metrics").mkdir(parents=True, exist_ok=True)

        binding = cast(JsonDict, contract["version_binding"])
        session = WorkerSession(
            session_id=f"{job['job_id']}-{binding['binding_id']}",
            runtime_family="preference",
            model_ref=str(job["model_version_id"]),
            metadata={"method": method},
            started_at=utc_now(),
        )
        self.runtime.sessions[session.session_id] = session
        self.runtime.preference_sessions[session.session_id] = PreferenceSessionState(
            session=session,
            artifact_root=artifact_root,
            assets=assets,
            config=config,
            method=method,
        )
        loaded = self._start_decoder_only_session(session, assets, config, method)
        self.loaded_sessions[session.session_id] = loaded
        session.metadata.update(
            {
                "model_family": loaded.model_config.model_family,
                "device_kind": loaded.device_kind,
                "precision": loaded.precision,
                "execution_mode": "decoder_only_dpo",
            }
        )
        persist_asset_contract(artifact_root, assets)
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_preference",
            "method": method,
        }

    def restore_checkpoint(
        self, session_id: str | None, payload: PreferenceRestoreCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self.require_loaded_session(state.session.session_id)
        checkpoint = payload.checkpoint
        directory = (
            state.artifact_root
            / "checkpoints"
            / str(cast(JsonDict, checkpoint["checkpoint_record"])["checkpoint_id"])
        )
        manifest_path = directory / "asset_manifest.json"
        if manifest_path.exists():
            persisted_manifest = self._read_json(manifest_path)
            current_manifest = cast(JsonDict, state.assets["manifest"])
            if persisted_manifest["revision_identity"] != current_manifest["revision_identity"]:
                raise ValueError(
                    "checkpoint asset manifest revision does not match current preference session assets"
                )
        checkpoint_path = directory / "training_state.pt"
        persisted = cast(
            JsonDict,
            require_torch().load(checkpoint_path, map_location=loaded.device, weights_only=False),
        )
        loaded.policy_state = self._tensor_state_dict(
            cast(JsonDict, persisted["policy_state"]),
            require_torch(),
            loaded.device,
            self._precision_dtype(require_torch(), loaded.precision, loaded.device_kind),
        )
        loaded.policy_model = DecoderOnlyTransformerLm.from_state(
            torch_module=require_torch(),
            config=loaded.model_config,
            state=loaded.policy_state,
        )
        loaded.optimizer = require_torch().optim.AdamW(
            list(loaded.policy_state.values()),
            lr=float(state.config["learning_rate"]),
            weight_decay=float(state.config["weight_decay"]),
        )
        loaded.optimizer.load_state_dict(persisted["optimizer"])
        loaded.optimizer_steps = int(persisted["optimizer_steps"])
        state.optimizer_steps = loaded.optimizer_steps
        state.session.optimizer_step = loaded.optimizer_steps
        state.session.checkpoint_path = str(checkpoint_path)
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def run_window(self, session_id: str | None, payload: PreferenceRunWindowPayload) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self.require_loaded_session(state.session.session_id)
        request = payload.request
        step = cast(JsonDict, request["step"])
        window = cast(JsonDict, step["window"])
        batch = cast(JsonDict, request["batch"])
        examples = cast(list[JsonDict], batch["examples"])
        if not examples:
            raise ValueError("preference batch examples must not be empty")

        torch_module = require_torch()
        pair_count = 0
        chosen_wins_terms: list[Any] = []
        total_margin_terms: list[Any] = []
        total_loss: Any | None = None
        total_weight = 0.0
        for example in examples:
            target = 1.0 if bool(example.get("chosen_is_desirable", True)) else -1.0
            weight = max(int(example.get("preference_weight_micros", 1_000_000)), 1) / 1_000_000.0
            policy_chosen = self._response_logprob(
                loaded,
                loaded.policy_model,
                str(example["prompt_text"]),
                str(example["chosen_text"]),
            )
            policy_rejected = self._response_logprob(
                loaded,
                loaded.policy_model,
                str(example["prompt_text"]),
                str(example["rejected_text"]),
            )
            reference_chosen = self._response_logprob(
                loaded,
                loaded.reference_model,
                str(example["prompt_text"]),
                str(example["chosen_text"]),
            )
            reference_rejected = self._response_logprob(
                loaded,
                loaded.reference_model,
                str(example["prompt_text"]),
                str(example["rejected_text"]),
            )
            reward_margin = (policy_chosen - policy_rejected) - (
                reference_chosen - reference_rejected
            )
            aligned_margin = reward_margin * target
            loss = -torch_module.nn.functional.logsigmoid(loaded.beta * aligned_margin) * weight
            total_loss = loss if total_loss is None else total_loss + loss
            total_weight += weight
            total_margin_terms.append(reward_margin.detach())
            chosen_wins_terms.append(aligned_margin.detach().ge(0.0))
            pair_count += 1

        if total_loss is None or total_weight <= 0.0:
            raise ValueError("preference batch did not produce any trainable examples")
        (total_loss / total_weight).backward()
        state.windows_processed += 1
        state.session.processed_items += pair_count

        accumulation_slot = int(window["accumulation_slot"])
        gradient_accumulation_steps = int(request["gradient_accumulation_steps"])
        if accumulation_slot + 1 == gradient_accumulation_steps:
            self._finish_optimizer_step(loaded, state)

        mean_loss_micros = int(round((float(total_loss.detach().item()) / pair_count) * 1_000_000.0))
        mean_margin = self._mean_tensor_terms(torch_module, total_margin_terms)
        chosen_wins = int(self._sum_tensor_terms(torch_module, chosen_wins_terms))
        mean_margin_micros = int(round(mean_margin * 1_000_000.0))
        backend_state_reference = (
            f"{state.session.session_id}:{window['window_id']}:"
            f"{loaded.optimizer_steps}:{self._policy_norm_hint(loaded):.6f}"
        )
        state.checkpoint_registry[backend_state_reference] = {
            "optimizer_steps": loaded.optimizer_steps,
            "windows_processed": state.windows_processed,
        }
        return {
            "window_result": {
                "window_id": window["window_id"],
                "pair_count": pair_count,
                "chosen_wins": chosen_wins,
                "loss_micros": mean_loss_micros,
                "reward_margin_micros": mean_margin_micros,
            },
            "backend_state_reference": backend_state_reference,
            "optimizer_steps_completed": loaded.optimizer_steps,
        }

    @staticmethod
    def _sum_tensor_terms(torch_module: Any, terms: list[Any]) -> float:
        if not terms:
            return 0.0
        return float(torch_module.stack([term.float() for term in terms]).sum().detach().item())

    @staticmethod
    def _mean_tensor_terms(torch_module: Any, terms: list[Any]) -> float:
        if not terms:
            return 0.0
        return float(torch_module.stack([term.float() for term in terms]).mean().detach().item())

    def write_checkpoint(
        self, session_id: str | None, payload: PreferenceWriteCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self.require_loaded_session(state.session.session_id)
        checkpoint = payload.checkpoint
        checkpoint_record = cast(JsonDict, checkpoint["checkpoint_record"])
        directory = state.artifact_root / "checkpoints" / str(checkpoint_record["checkpoint_id"])
        directory.mkdir(parents=True, exist_ok=True)
        require_torch().save(
            {
                "method": loaded.method,
                "beta": loaded.beta,
                "model_config": self._decoder_config_to_json(loaded.model_config),
                "policy_state": self._cpu_state_dict(loaded.policy_state),
                "optimizer": loaded.optimizer.state_dict(),
                "optimizer_steps": loaded.optimizer_steps,
                "precision": loaded.precision,
            },
            directory / "training_state.pt",
        )
        atomic_json_write(directory / "tokenizer.json", loaded.tokenizer)
        atomic_json_write(
            directory / "model_config.json",
            self._decoder_config_to_json(loaded.model_config),
        )
        for name, content in [
            ("checkpoint.json", checkpoint_record),
            ("manifest.json", checkpoint["artifact_manifest"]),
            ("tier_locations.json", checkpoint["tier_locations"]),
            ("optimizer_shards.json", checkpoint["optimizer_state_shards"]),
            ("runtime_state.json", checkpoint["runtime_state"]),
        ]:
            atomic_json_write(directory / name, content)
        persist_asset_contract(directory, state.assets)
        state.session.checkpoint_path = str(directory / "training_state.pt")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint_record["checkpoint_id"],
            "checkpoint_path": state.session.checkpoint_path,
        }

    def publish_metrics(
        self, session_id: str | None, payload: PreferencePublishMetricsPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        publication = payload.publication
        path = state.artifact_root / "metrics" / f"{publication['publication_id']}.json"
        atomic_json_write(
            path,
            {
                "publication": publication,
                "session_id": state.session.session_id,
                "backend_name": "pytorch_preference",
                "method": state.method,
            },
        )
        return publication

    def require_session(self, session_id: str | None) -> PreferenceSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.preference_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown preference session_id {session.session_id}") from exc

    def require_loaded_session(self, session_id: str) -> _LoadedPreferenceSession:
        try:
            return self.loaded_sessions[session_id]
        except KeyError as exc:
            raise ValueError(f"unknown loaded preference session_id {session_id}") from exc

    def _start_decoder_only_session(
        self,
        session: WorkerSession,
        assets: JsonDict,
        config: JsonDict,
        method: str,
    ) -> _LoadedPreferenceSession:
        torch_module = require_torch()
        device, device_kind, precision, dtype = self._select_device_and_dtype(torch_module)
        tokenizer = cast(JsonDict, assets["tokenizer"])
        model_config_asset = cast(JsonDict, assets["model_config"])
        policy_model_asset = cast(JsonDict, assets["policy_model"])
        reference_model_asset = cast(JsonDict, assets["reference_model"])
        model_config = DecoderOnlyTransformerConfig.from_path(
            self.resolve_storage_path(str(model_config_asset["path"]))
        )
        policy_state = self._tensor_state_dict(
            cast(
                JsonDict,
                cast(
                    JsonDict,
                    json.loads(
                        self.resolve_storage_path(str(policy_model_asset["path"])).read_text(
                            encoding="utf-8"
                        )
                    ),
                )["state"],
            ),
            torch_module,
            device,
            dtype,
        )
        reference_state = self._tensor_state_dict(
            cast(
                JsonDict,
                cast(
                    JsonDict,
                    json.loads(
                        self.resolve_storage_path(str(reference_model_asset["path"])).read_text(
                            encoding="utf-8"
                        )
                    ),
                )["state"],
            ),
            torch_module,
            device,
            dtype,
            requires_grad=False,
        )
        policy_model = DecoderOnlyTransformerLm.from_state(
            torch_module=torch_module,
            config=model_config,
            state=policy_state,
        )
        reference_model = DecoderOnlyTransformerLm.from_state(
            torch_module=torch_module,
            config=model_config,
            state=reference_state,
        )
        optimizer = torch_module.optim.AdamW(
            list(policy_state.values()),
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
        )
        return _LoadedPreferenceSession(
            session_id=session.session_id,
            assets=assets,
            config=config,
            method=method,
            beta=float(config["beta"]),
            tokenizer=tokenizer,
            token_to_id=self.kernel.build_token_to_id(tokenizer),
            model_config=model_config,
            policy_state=policy_state,
            reference_state=reference_state,
            policy_model=policy_model,
            reference_model=reference_model,
            optimizer=optimizer,
            device=device,
            device_kind=device_kind,
            precision=precision,
        )

    def _finish_optimizer_step(
        self, loaded: _LoadedPreferenceSession, state: PreferenceSessionState
    ) -> None:
        torch_module = require_torch()
        torch_module.nn.utils.clip_grad_norm_(
            list(loaded.policy_state.values()),
            max_norm=float(state.config["max_grad_norm"]),
        )
        loaded.optimizer.step()
        loaded.optimizer.zero_grad(set_to_none=True)
        loaded.optimizer_steps += 1
        state.optimizer_steps = loaded.optimizer_steps
        state.session.optimizer_step = loaded.optimizer_steps

    def _response_logprob(
        self,
        loaded: _LoadedPreferenceSession,
        model: DecoderOnlyTransformerLm,
        prompt_text: str,
        response_text: str,
    ) -> Any:
        packed = self._prepare_response_sequence(loaded, prompt_text, response_text)
        torch_module = require_torch()
        input_ids = cast(list[int], packed["input_token_ids"])
        labels = cast(list[int], packed["label_token_ids"])
        include_indices = cast(list[int], packed["include_indices"])
        hidden = model.hidden_states(input_ids, loaded.device)
        logits = hidden.matmul(model.lm_head_weight.transpose(0, 1))
        if model.lm_head_bias is not None:
            logits = logits + model.lm_head_bias
        include_index_tensor = torch_module.tensor(
            include_indices, dtype=torch_module.int64, device=loaded.device
        )
        selected_logits = logits.index_select(0, include_index_tensor)
        selected_labels = torch_module.tensor(
            [labels[index] for index in include_indices],
            dtype=torch_module.int64,
            device=loaded.device,
        )
        token_log_probs = torch_module.log_softmax(selected_logits, dim=-1)
        gathered = token_log_probs.gather(1, selected_labels.unsqueeze(1)).squeeze(1)
        return gathered.sum()

    def _prepare_response_sequence(
        self, loaded: _LoadedPreferenceSession, prompt_text: str, response_text: str
    ) -> JsonDict:
        tokenizer = loaded.tokenizer
        prompt_tokens = self.kernel.encode(tokenizer, loaded.token_to_id, prompt_text)
        response_tokens = self.kernel.encode(tokenizer, loaded.token_to_id, response_text)
        sequence = [int(tokenizer["bos_token_id"]), *prompt_tokens]
        response_start = len(sequence)
        sequence.extend(response_tokens)
        sequence.append(int(tokenizer["eos_token_id"]))
        if len(sequence) > loaded.model_config.max_sequence_length:
            raise ValueError(
                "preference sample exceeds decoder-only model_config max_sequence_length"
            )
        input_token_ids = sequence[:-1]
        label_token_ids = sequence[1:]
        include_indices = [
            index for index in range(len(input_token_ids)) if index + 1 >= response_start
        ]
        if not include_indices:
            raise ValueError("preference sample produced no supervised response tokens")
        return {
            "input_token_ids": input_token_ids,
            "label_token_ids": label_token_ids,
            "include_indices": include_indices,
        }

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
    def _policy_norm_hint(loaded: _LoadedPreferenceSession) -> float:
        torch_module = require_torch()
        squares = [
            torch_module.sum(tensor.detach().float().pow(2))
            for tensor in loaded.policy_state.values()
            if tensor.is_floating_point()
        ]
        if not squares:
            return 0.0
        total = squares[0]
        for value in squares[1:]:
            total = total + value
        return float(torch_module.sqrt(total).item())

    @staticmethod
    def _select_device_and_dtype(torch_module: Any) -> tuple[Any, str, str, Any]:
        device = torch_module.device("cpu")
        return (
            device,
            "cpu",
            "float32",
            PreferenceBackend._precision_dtype(torch_module, "float32", "cpu"),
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
        raise ValueError(f"unsupported preference storage uri {storage_uri}")

    @staticmethod
    def _read_json(path: Path) -> JsonDict:
        return cast(JsonDict, dict(json.loads(path.read_text(encoding="utf-8"))))
