from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .asset_contracts import normalize_rl_assets, persist_asset_contract
from .common import atomic_json_write, materialize_state_tensor, require_torch, utc_now
from .decoder_only_transformer import DecoderOnlyTransformerConfig, DecoderOnlyTransformerLm
from .models import (
    JsonDict,
    RlPublishPolicyPayload,
    RlPublishExportPayload,
    RlRestoreCheckpointPayload,
    RlRunUpdatePayload,
    RlSessionSnapshot,
    RlSessionState,
    RlStartSessionPayload,
    RlUpdateSummary,
    RlWriteCheckpointPayload,
    WorkerSession,
)
from .lora_export import write_peft_lora_export
from .sft_kernel import SftKernel
from .sft import (
    _hf_autocast_context,
    _hf_model_load_kwargs,
    _inject_lora_modules,
    _require_transformers,
)

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


@dataclass(slots=True)
class _LoadedRlSession:
    session_id: str
    assets: JsonDict
    config: JsonDict
    tokenizer: JsonDict
    token_to_id: dict[str, int]
    model_config: DecoderOnlyTransformerConfig
    policy_state: dict[str, Any]
    reference_state: dict[str, Any]
    policy_model: DecoderOnlyTransformerLm
    reference_model: DecoderOnlyTransformerLm
    optimizer: Any
    optimizer_parameters: list[Any]
    device: Any
    device_kind: str
    precision: str
    optimizer_steps: int = 0


@dataclass(slots=True)
class _LoadedHfRlSession:
    session_id: str
    assets: JsonDict
    config: JsonDict
    tokenizer: Any
    policy_model: Any
    reference_model: Any | None
    reference_model_mode: str
    optimizer: Any
    optimizer_parameters: list[Any]
    device: Any
    device_kind: str
    precision: str
    adapter_config: JsonDict
    optimizer_steps: int = 0


class RlBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.kernel = SftKernel()
        self.loaded_sessions: dict[str, _LoadedRlSession] = {}
        self.loaded_hf_sessions: dict[str, _LoadedHfRlSession] = {}

    def start_session(self, payload: RlStartSessionPayload) -> JsonDict:
        request = payload.request
        identity = cast(JsonDict, request["identity"])
        config = copy.deepcopy(payload.config)
        assets = normalize_rl_assets(request, payload.assets, config)
        require_torch()
        job = cast(JsonDict, identity["job"])
        artifact_root = Path(str(config["artifact_root"]))
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "publications").mkdir(parents=True, exist_ok=True)
        persist_asset_contract(artifact_root, assets)
        session = WorkerSession(
            session_id=f"native-rl:{job['job_id']}:{identity['assignment']['device_id']}",
            runtime_family="rl",
            model_ref=str(job["model_version_id"]),
            metadata={"algorithm": str(config["algorithm"]).lower()},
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
            assets=assets,
            config=config,
            snapshot=snapshot,
        )
        if self._is_hf_assets(assets):
            loaded_hf = self._start_hf_session(session, assets, config)
            self.loaded_hf_sessions[session.session_id] = loaded_hf
            session.metadata.update(
                {
                    "model_family": "hf_causal_lm",
                    "device_kind": loaded_hf.device_kind,
                    "precision": loaded_hf.precision,
                    "execution_mode": "hf_causal_lm_lora_grpo",
                    "adapter_kind": loaded_hf.adapter_config["adapter_kind"],
                    "reference_model_mode": loaded_hf.reference_model_mode,
                }
            )
        else:
            loaded = self._start_decoder_only_session(session, assets, config)
            self.loaded_sessions[session.session_id] = loaded
            session.metadata.update(
                {
                    "model_family": loaded.model_config.model_family,
                    "device_kind": loaded.device_kind,
                    "precision": loaded.precision,
                    "execution_mode": "decoder_only_grpo",
                }
            )
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_rl",
        }

    def restore_checkpoint(
        self, session_id: str | None, payload: RlRestoreCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(state.session.session_id)
        if loaded_hf is not None:
            checkpoint = payload.checkpoint
            checkpoint_path = self._resolve_checkpoint_state_path(
                artifact_root=Path(state.config["artifact_root"]),
                checkpoint=checkpoint,
            )
            self._verify_checkpoint_asset_manifest(
                state.assets,
                checkpoint_path.parent / "asset_manifest.json",
            )
            self._restore_hf_checkpoint(loaded_hf, checkpoint_path)
            state.snapshot.optimizer_step = loaded_hf.optimizer_steps
            state.session.optimizer_step = loaded_hf.optimizer_steps
            state.session.checkpoint_path = str(checkpoint_path)
            return {
                "session_id": state.session.session_id,
                "checkpoint_path": state.session.checkpoint_path,
                "optimizer_step": state.session.optimizer_step,
            }
        loaded = self.require_loaded_session(state.session.session_id)
        checkpoint = payload.checkpoint
        checkpoint_path = self._resolve_checkpoint_state_path(
            artifact_root=Path(state.config["artifact_root"]),
            checkpoint=checkpoint,
        )
        self._verify_checkpoint_asset_manifest(
            state.assets,
            checkpoint_path.parent / "asset_manifest.json",
        )
        persisted = cast(
            JsonDict,
            require_torch().load(
                checkpoint_path,
                map_location=loaded.device,
                weights_only=False,
            ),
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
        loaded.optimizer_parameters = list(loaded.policy_state.values())
        loaded.optimizer = require_torch().optim.AdamW(
            loaded.optimizer_parameters,
            lr=self._learning_rate(state.config),
            weight_decay=self._weight_decay(state.config),
        )
        loaded.optimizer.load_state_dict(persisted["optimizer"])
        loaded.optimizer_steps = int(persisted["optimizer_steps"])
        state.snapshot = RlSessionSnapshot.from_json(cast(JsonDict, persisted["snapshot"]))
        state.session.optimizer_step = loaded.optimizer_steps
        state.session.checkpoint_path = str(checkpoint_path)
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": state.session.checkpoint_path,
            "optimizer_step": state.session.optimizer_step,
        }

    def run_update(self, session_id: str | None, payload: RlRunUpdatePayload) -> JsonDict:
        state = self.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(state.session.session_id)
        if loaded_hf is not None:
            return self._run_hf_update(state, loaded_hf, payload)
        loaded = self.require_loaded_session(state.session.session_id)
        request = payload.request
        admitted_replays = cast(list[JsonDict], request["admitted_replays"])
        samples = self._canonical_samples(admitted_replays, loaded)
        if not samples:
            raise ValueError(f"native rl backend received no usable samples for {request['update_id']}")

        reward_groups = self._group_reward_stats(samples)
        minibatch_target_samples = max(1, int(state.config["minibatch_target_samples"]))
        gradient_accumulation_steps = max(1, int(state.config["gradient_accumulation_steps"]))
        clip_range = self._micros_to_float(int(state.config["clip_range_micros"]))
        kl_coef = self._micros_to_float(int(state.config["kl_coef_micros"]))
        max_grad_norm = self._micros_to_float(int(state.config["max_grad_norm_micros"]))
        epsilon = self._micros_to_float(int(state.config["reward_normalization_epsilon_micros"]))
        torch_module = require_torch()

        policy_loss_acc = 0.0
        kl_penalty_acc = 0.0
        normalized_advantage_acc = 0.0
        importance_weight_acc = 0.0
        off_policy_corrections = 0
        minibatch_counter = 0
        optimizer_steps_applied = 0

        for start in range(0, len(samples), minibatch_target_samples):
            minibatch = samples[start : start + minibatch_target_samples]
            batch_loss: Any | None = None
            batch_policy_loss_terms: list[Any] = []
            batch_kl_penalty_terms: list[Any] = []
            batch_advantage = 0.0
            batch_importance_terms: list[Any] = []
            batch_off_policy_terms: list[Any] = []
            for sample in minibatch:
                group_mean, group_std = reward_groups[sample["replay_trace_id"]]
                advantage = (sample["reward"] - group_mean) / max(group_std, epsilon)
                current_policy_logprob = self._response_logprob(
                    loaded, loaded.policy_model, sample["prompt_text"], sample["completion_text"]
                )
                old_policy_logprob = float(sample["old_policy_logprob"])
                importance_ratio = torch_module.exp(current_policy_logprob - old_policy_logprob)
                clipped_ratio = torch_module.clamp(
                    importance_ratio, 1.0 - clip_range, 1.0 + clip_range
                )
                advantage_tensor = torch_module.tensor(
                    float(advantage), dtype=torch_module.float32, device=loaded.device
                )
                surrogate_unclipped = importance_ratio * advantage_tensor
                surrogate_clipped = clipped_ratio * advantage_tensor
                surrogate = require_torch().minimum(surrogate_unclipped, surrogate_clipped)
                if sample["reference_logprob"] is None:
                    reference_logprob = self._response_logprob(
                        loaded,
                        loaded.reference_model,
                        sample["prompt_text"],
                        sample["completion_text"],
                    )
                else:
                    reference_logprob = torch_module.tensor(
                        float(sample["reference_logprob"]),
                        dtype=torch_module.float32,
                        device=loaded.device,
                    )
                logprob_gap = reference_logprob - current_policy_logprob
                kl_estimate = torch_module.exp(logprob_gap) - logprob_gap - 1.0
                sample_loss = -surrogate + (kl_coef * kl_estimate)
                batch_loss = sample_loss if batch_loss is None else batch_loss + sample_loss
                batch_policy_loss_terms.append((-surrogate).detach())
                batch_kl_penalty_terms.append((kl_coef * kl_estimate).detach())
                batch_advantage += float(advantage)
                batch_importance_terms.append(importance_ratio.detach())
                batch_off_policy_terms.append(
                    importance_ratio.detach().sub(clipped_ratio.detach()).abs().gt(1e-12)
                )
            if batch_loss is None:
                continue
            (batch_loss / len(minibatch)).backward()
            minibatch_counter += 1
            policy_loss_acc += self._mean_tensor_terms(torch_module, batch_policy_loss_terms)
            kl_penalty_acc += self._mean_tensor_terms(torch_module, batch_kl_penalty_terms)
            normalized_advantage_acc += batch_advantage / len(minibatch)
            importance_weight_acc += self._mean_tensor_terms(torch_module, batch_importance_terms)
            off_policy_corrections += int(self._sum_tensor_terms(torch_module, batch_off_policy_terms))
            if (
                minibatch_counter % gradient_accumulation_steps == 0
                or start + minibatch_target_samples >= len(samples)
            ):
                torch_module.nn.utils.clip_grad_norm_(
                    loaded.optimizer_parameters,
                    max_norm=max_grad_norm,
                )
                loaded.optimizer.step()
                loaded.optimizer.zero_grad(set_to_none=True)
                loaded.optimizer_steps += 1
                optimizer_steps_applied += 1

        if minibatch_counter == 0:
            raise ValueError(f"native rl backend received no trainable samples for {request['update_id']}")

        return self._commit_update_summary(
            state=state,
            request=request,
            admitted_replays=admitted_replays,
            samples=samples,
            minibatch_target_samples=minibatch_target_samples,
            minibatch_counter=minibatch_counter,
            optimizer_steps_applied=optimizer_steps_applied,
            current_optimizer_step=loaded.optimizer_steps,
            policy_loss=policy_loss_acc / minibatch_counter,
            kl_penalty=kl_penalty_acc / minibatch_counter,
            sft_anchor_loss=0.0,
            sft_anchor_count=0,
            loss_weight=1.0,
            normalized_advantage=normalized_advantage_acc / minibatch_counter,
            importance_weight=importance_weight_acc / minibatch_counter,
            max_grad_norm=max_grad_norm,
            off_policy_corrections=off_policy_corrections,
        )

    def write_checkpoint(
        self, session_id: str | None, payload: RlWriteCheckpointPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(state.session.session_id)
        if loaded_hf is not None:
            return self._write_hf_checkpoint(state, loaded_hf, payload)
        loaded = self.require_loaded_session(state.session.session_id)
        checkpoint = payload.checkpoint
        directory = (
            Path(state.config["artifact_root"])
            / "checkpoints"
            / str(cast(JsonDict, checkpoint["record"])["checkpoint_id"])
        )
        directory.mkdir(parents=True, exist_ok=True)
        require_torch().save(
            {
                "model_config": self._decoder_config_to_json(loaded.model_config),
                "policy_state": self._cpu_state_dict(loaded.policy_state),
                "optimizer": loaded.optimizer.state_dict(),
                "optimizer_steps": loaded.optimizer_steps,
                "precision": loaded.precision,
                "snapshot": state.snapshot.to_json(),
            },
            directory / "training_state.pt",
        )
        atomic_json_write(directory / "tokenizer.json", loaded.tokenizer)
        atomic_json_write(
            directory / "model_config.json",
            self._decoder_config_to_json(loaded.model_config),
        )
        atomic_json_write(directory / "checkpoint.json", checkpoint["record"])
        persist_asset_contract(directory, state.assets)
        state.checkpoints[str(checkpoint["backend_state_reference"])] = {
            "checkpoint_id": checkpoint["record"]["checkpoint_id"],
            "backend_state_reference": checkpoint["backend_state_reference"],
            "snapshot": state.snapshot.to_json(),
        }
        state.snapshot.last_checkpoint_id = str(checkpoint["record"]["checkpoint_id"])
        state.snapshot.last_backend_state_reference = str(checkpoint["backend_state_reference"])
        state.session.checkpoint_path = str(directory / "training_state.pt")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint["record"]["checkpoint_id"],
            "checkpoint_path": state.session.checkpoint_path,
        }

    def publish_policy(self, session_id: str | None, payload: RlPublishPolicyPayload) -> JsonDict:
        state = self.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(state.session.session_id)
        if loaded_hf is not None:
            return self._publish_hf_policy(state, loaded_hf, payload)
        loaded = self.require_loaded_session(state.session.session_id)
        publication = payload.publication
        publication_id = str(publication["publication_id"])
        state.snapshot.policy_sequence = int(cast(JsonDict, publication["policy"])["sequence"])
        state.snapshot.published_policy_count += 1
        state.snapshot.published_policy_ids.append(publication_id)
        directory = Path(state.config["artifact_root"]) / "publications" / publication_id
        directory.mkdir(parents=True, exist_ok=True)
        require_torch().save(
            {
                "model_config": self._decoder_config_to_json(loaded.model_config),
                "state": self._cpu_state_dict(loaded.policy_state),
                "precision": loaded.precision,
                "policy_sequence": state.snapshot.policy_sequence,
            },
            directory / "model.pt",
        )
        atomic_json_write(directory / "tokenizer.json", loaded.tokenizer)
        atomic_json_write(
            directory / "model_config.json",
            self._decoder_config_to_json(loaded.model_config),
        )
        atomic_json_write(
            directory / "publication.json",
            {
                "publication": publication,
                "backend_name": "pytorch_rl",
                "session_id": state.session.session_id,
            },
        )
        persist_asset_contract(directory, state.assets)
        atomic_json_write(
            Path(state.config["artifact_root"]) / "publications" / f"{publication_id}.json",
            {
                "publication": publication,
                "backend_name": "pytorch_rl",
                "session_id": state.session.session_id,
            },
        )
        return publication

    def publish_export(self, session_id: str | None, payload: RlPublishExportPayload) -> JsonDict:
        state = self.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(state.session.session_id)
        if loaded_hf is not None:
            return self._publish_hf_export(state, loaded_hf, payload)
        loaded = self.require_loaded_session(state.session.session_id)
        return self._publish_decoder_export(state, loaded, payload)

    def require_session(self, session_id: str | None) -> RlSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.rl_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown rl session_id {session.session_id}") from exc

    def require_loaded_session(self, session_id: str) -> _LoadedRlSession:
        try:
            return self.loaded_sessions[session_id]
        except KeyError as exc:
            raise ValueError(f"unknown loaded rl session_id {session_id}") from exc

    def _start_hf_session(
        self,
        session: WorkerSession,
        assets: JsonDict,
        config: JsonDict,
    ) -> _LoadedHfRlSession:
        torch_module = require_torch()
        transformers = _require_transformers()
        requested_precision = str(config.get("precision") or "float32")
        device, device_kind, precision, dtype = self._select_device_and_dtype(
            torch_module,
            requested_precision,
            str(config.get("device_kind") or ""),
        )
        hf_model = cast(JsonDict, assets["hf_model"])
        reference_hf_model = cast(JsonDict, assets.get("reference_hf_model") or hf_model)
        adapter = cast(JsonDict, assets["adapter"])
        model_ref = str(hf_model["pretrained_model_name_or_path"])
        reference_model_mode = str(config.get("reference_model_mode") or "separate").strip().lower()
        if reference_model_mode not in {"separate", "replay_logprob", "sft_adapter"}:
            raise ValueError(f"unsupported hf rl reference_model_mode {reference_model_mode!r}")
        initial_adapter_state_path = config.get("initial_adapter_state_path")
        if reference_model_mode == "sft_adapter" and initial_adapter_state_path is None:
            raise ValueError("hf rl reference_model_mode sft_adapter requires initial_adapter_state_path")
        reference_model_ref = str(reference_hf_model["pretrained_model_name_or_path"])
        local_files_only = bool(hf_model.get("local_files_only", True))
        trust_remote_code = bool(hf_model.get("trust_remote_code", False))
        quantization = (
            cast(JsonDict, hf_model["quantization"])
            if isinstance(hf_model.get("quantization"), dict)
            else None
        )
        model_load_kwargs = _hf_model_load_kwargs(
            transformers=transformers,
            torch_module=torch_module,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
            device=device,
            device_kind=device_kind,
            quantization=quantization,
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_ref,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        policy_model = transformers.AutoModelForCausalLM.from_pretrained(
            model_ref,
            **model_load_kwargs,
        )
        reference_model = None
        if reference_model_mode in {"separate", "sft_adapter"}:
            reference_model = transformers.AutoModelForCausalLM.from_pretrained(
                reference_model_ref,
                **model_load_kwargs,
            )
        if quantization is None and "device_map" not in model_load_kwargs:
            policy_model.to(device)
            if reference_model is not None:
                reference_model.to(device)
        policy_model.train()
        if reference_model is not None:
            reference_model.eval()
        for parameter in policy_model.parameters():
            parameter.requires_grad_(False)
        if reference_model is not None:
            for parameter in reference_model.parameters():
                parameter.requires_grad_(False)
        injected = _inject_lora_modules(
            torch_module=torch_module,
            model=policy_model,
            target_modules=[str(module) for module in adapter["target_modules"]],
            rank=int(adapter["rank"]),
            alpha=float(adapter["alpha"]),
            dtype=dtype,
            device=device,
        )
        if injected == 0:
            raise ValueError("hf RL LoRA adapter did not inject into any target module")
        reference_injected = 0
        if reference_model_mode == "sft_adapter":
            if reference_model is None:
                raise ValueError("hf RL sft_adapter reference model was not loaded")
            reference_injected = _inject_lora_modules(
                torch_module=torch_module,
                model=reference_model,
                target_modules=[str(module) for module in adapter["target_modules"]],
                rank=int(adapter["rank"]),
                alpha=float(adapter["alpha"]),
                dtype=dtype,
                device=device,
            )
            if reference_injected != injected:
                raise ValueError(
                    "hf RL sft_adapter reference LoRA injection did not match policy injection"
                )
            for parameter in reference_model.parameters():
                parameter.requires_grad_(False)
            reference_model.eval()
        optimizer_parameters = [
            parameter for parameter in policy_model.parameters() if parameter.requires_grad
        ]
        optimizer = torch_module.optim.AdamW(
            optimizer_parameters,
            lr=self._learning_rate(config),
            weight_decay=self._weight_decay(config),
        )
        loaded = _LoadedHfRlSession(
            session_id=session.session_id,
            assets=assets,
            config=config,
            tokenizer=tokenizer,
            policy_model=policy_model,
            reference_model=reference_model,
            reference_model_mode=reference_model_mode,
            optimizer=optimizer,
            optimizer_parameters=optimizer_parameters,
            device=device,
            device_kind=device_kind,
            precision=precision,
            adapter_config={**adapter, "injected_module_count": injected},
        )
        if initial_adapter_state_path is not None:
            self._load_hf_adapter_state(
                loaded,
                Path(str(initial_adapter_state_path)).expanduser(),
                expected_source="initial_adapter_state_path",
            )
            if reference_model_mode == "sft_adapter":
                if loaded.reference_model is None:
                    raise ValueError("hf RL sft_adapter reference model was not materialized")
                self._load_hf_adapter_state(
                    loaded,
                    Path(str(initial_adapter_state_path)).expanduser(),
                    expected_source="initial_adapter_state_path reference",
                    target_model=loaded.reference_model,
                )
        return loaded

    def _run_hf_update(
        self,
        state: RlSessionState,
        loaded: _LoadedHfRlSession,
        payload: RlRunUpdatePayload,
    ) -> JsonDict:
        request = payload.request
        admitted_replays = cast(list[JsonDict], request["admitted_replays"])
        samples = self._canonical_hf_samples(admitted_replays, loaded)
        if not samples:
            raise ValueError(f"hf rl backend received no usable samples for {request['update_id']}")
        reward_groups = self._group_reward_stats(samples)
        torch_module = require_torch()
        minibatch_target_samples = max(1, int(state.config["minibatch_target_samples"]))
        gradient_accumulation_steps = max(1, int(state.config["gradient_accumulation_steps"]))
        clip_range = self._micros_to_float(int(state.config["clip_range_micros"]))
        kl_coef = self._micros_to_float(int(state.config["kl_coef_micros"]))
        sft_anchor_coef = self._micros_to_float(int(state.config.get("sft_anchor_coef_micros", 0)))
        max_grad_norm = self._micros_to_float(int(state.config["max_grad_norm_micros"]))
        epsilon = self._micros_to_float(int(state.config["reward_normalization_epsilon_micros"]))
        policy_loss_acc = 0.0
        kl_penalty_acc = 0.0
        sft_anchor_loss_acc = 0.0
        sft_anchor_count = 0
        loss_weight_acc = 0.0
        normalized_advantage_acc = 0.0
        importance_weight_acc = 0.0
        off_policy_corrections = 0
        minibatch_counter = 0
        optimizer_steps_applied = 0
        for start in range(0, len(samples), minibatch_target_samples):
            minibatch = samples[start : start + minibatch_target_samples]
            current_policy_logprobs = self._hf_response_logprobs(
                loaded,
                loaded.policy_model,
                [
                    (sample["prompt_text"], sample["completion_text"])
                    for sample in minibatch
                ],
            )
            reference_model_logprobs: list[Any | None] = [None for _ in minibatch]
            missing_reference_indices = [
                index
                for index, sample in enumerate(minibatch)
                if sample["reference_logprob"] is None
            ]
            if missing_reference_indices:
                if loaded.reference_model is None:
                    raise ValueError(
                        "hf rl sample omitted reference_logprob_micros while "
                        f"reference_model_mode is {loaded.reference_model_mode}"
                    )
                with torch_module.no_grad():
                    missing_reference_logprobs = self._hf_response_logprobs(
                        loaded,
                        loaded.reference_model,
                        [
                            (
                                minibatch[index]["prompt_text"],
                                minibatch[index]["completion_text"],
                            )
                            for index in missing_reference_indices
                        ],
                    )
                for index, reference_logprob in zip(
                    missing_reference_indices,
                    missing_reference_logprobs,
                    strict=True,
                ):
                    reference_model_logprobs[index] = reference_logprob
            reference_logprobs: list[Any] = []
            advantages: list[float] = []
            old_policy_logprobs: list[float] = []
            loss_weights: list[float] = []
            sft_anchor_mask: list[float] = []
            for sample_index, sample in enumerate(minibatch):
                group_mean, group_std = reward_groups[sample["replay_trace_id"]]
                advantages.append((sample["reward"] - group_mean) / max(group_std, epsilon))
                old_policy_logprobs.append(float(sample["old_policy_logprob"]))
                loss_weights.append(max(0.0, float(sample.get("loss_weight", 1.0))))
                sft_anchor_mask.append(1.0 if bool(sample.get("is_sft_anchor")) else 0.0)
                if sample["reference_logprob"] is None:
                    reference_logprob = reference_model_logprobs[sample_index]
                    if reference_logprob is None:
                        raise ValueError("hf rl reference logprob batch was not materialized")
                    reference_logprobs.append(reference_logprob)
                else:
                    reference_logprobs.append(
                        torch_module.tensor(
                            float(sample["reference_logprob"]),
                            dtype=torch_module.float32,
                            device=loaded.device,
                        )
                    )
            current_tensor = torch_module.stack(current_policy_logprobs)
            reference_tensor = torch_module.stack(reference_logprobs).to(dtype=current_tensor.dtype)
            old_tensor = torch_module.tensor(
                old_policy_logprobs, dtype=current_tensor.dtype, device=loaded.device
            )
            advantage_tensor = torch_module.tensor(
                advantages, dtype=current_tensor.dtype, device=loaded.device
            )
            loss_weight_tensor = torch_module.tensor(
                loss_weights, dtype=current_tensor.dtype, device=loaded.device
            )
            sft_anchor_tensor = torch_module.tensor(
                sft_anchor_mask, dtype=current_tensor.dtype, device=loaded.device
            )
            importance_ratio = torch_module.exp(current_tensor - old_tensor)
            clipped_ratio = torch_module.clamp(
                importance_ratio, 1.0 - clip_range, 1.0 + clip_range
            )
            surrogate = torch_module.minimum(
                importance_ratio * advantage_tensor,
                clipped_ratio * advantage_tensor,
            )
            logprob_gap = reference_tensor - current_tensor
            kl_estimate = torch_module.exp(logprob_gap) - logprob_gap - 1.0
            sample_losses = -surrogate + (kl_coef * kl_estimate)
            sft_anchor_losses = -current_tensor * sft_anchor_tensor
            if sft_anchor_coef > 0.0:
                sample_losses = sample_losses + (sft_anchor_coef * sft_anchor_losses)
            batch_loss = (sample_losses * loss_weight_tensor).sum()
            (batch_loss / len(minibatch)).backward()
            batch_sft_anchor_count = int(sft_anchor_tensor.detach().sum().item())
            minibatch_counter += 1
            policy_loss_acc += float((-surrogate).detach().float().mean().item())
            kl_penalty_acc += float((kl_coef * kl_estimate).detach().float().mean().item())
            if batch_sft_anchor_count:
                sft_anchor_loss_acc += float(sft_anchor_losses.detach().float().sum().item())
                sft_anchor_count += batch_sft_anchor_count
            loss_weight_acc += float(loss_weight_tensor.detach().float().mean().item())
            normalized_advantage_acc += float(advantage_tensor.detach().float().mean().item())
            importance_weight_acc += float(importance_ratio.detach().float().mean().item())
            off_policy_corrections += int(
                importance_ratio.detach()
                .sub(clipped_ratio.detach())
                .abs()
                .gt(1e-12)
                .sum()
                .item()
            )
            if (
                minibatch_counter % gradient_accumulation_steps == 0
                or start + minibatch_target_samples >= len(samples)
            ):
                torch_module.nn.utils.clip_grad_norm_(
                    loaded.optimizer_parameters,
                    max_norm=max_grad_norm,
                )
                loaded.optimizer.step()
                loaded.optimizer.zero_grad(set_to_none=True)
                loaded.optimizer_steps += 1
                optimizer_steps_applied += 1
        if minibatch_counter == 0:
            raise ValueError(f"hf rl backend received no trainable samples for {request['update_id']}")
        return self._commit_update_summary(
            state=state,
            request=request,
            admitted_replays=admitted_replays,
            samples=samples,
            minibatch_target_samples=minibatch_target_samples,
            minibatch_counter=minibatch_counter,
            optimizer_steps_applied=optimizer_steps_applied,
            current_optimizer_step=loaded.optimizer_steps,
            policy_loss=policy_loss_acc / minibatch_counter,
            kl_penalty=kl_penalty_acc / minibatch_counter,
            sft_anchor_loss=(
                sft_anchor_loss_acc / sft_anchor_count if sft_anchor_count else 0.0
            ),
            sft_anchor_count=sft_anchor_count,
            loss_weight=loss_weight_acc / minibatch_counter,
            normalized_advantage=normalized_advantage_acc / minibatch_counter,
            importance_weight=importance_weight_acc / minibatch_counter,
            max_grad_norm=max_grad_norm,
            off_policy_corrections=off_policy_corrections,
        )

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

    def _commit_update_summary(
        self,
        *,
        state: RlSessionState,
        request: JsonDict,
        admitted_replays: list[JsonDict],
        samples: list[JsonDict],
        minibatch_target_samples: int,
        minibatch_counter: int,
        optimizer_steps_applied: int,
        current_optimizer_step: int,
        policy_loss: float,
        kl_penalty: float,
        sft_anchor_loss: float,
        sft_anchor_count: int,
        loss_weight: float,
        normalized_advantage: float,
        importance_weight: float,
        max_grad_norm: float,
        off_policy_corrections: int,
    ) -> JsonDict:
        reward_values = [sample["reward"] for sample in samples]
        reward_mean = sum(reward_values) / len(reward_values)
        reward_stddev = self._stddev(reward_values, reward_mean)
        sequence_count = len(samples)
        token_count = sum(sample["token_count"] for sample in samples)
        summary = RlUpdateSummary(
            update_id=str(request["update_id"]),
            algorithm=str(state.config["algorithm"]),
            optimizer_step=current_optimizer_step,
            optimizer_steps_applied=optimizer_steps_applied,
            admitted_replay_count=len(admitted_replays),
            sample_count=sequence_count,
            minibatch_count=math.ceil(sequence_count / minibatch_target_samples),
            effective_learning_rate=self._learning_rate(state.config),
            policy_loss=policy_loss,
            value_loss=0.0,
            kl_penalty=kl_penalty,
            entropy_bonus=0.0,
            reward_mean=reward_mean,
            reward_stddev=reward_stddev,
            normalized_advantage_mean=normalized_advantage,
            importance_weight_mean=importance_weight,
            gradient_norm=0.0,
            clipped_gradient_norm=max_grad_norm,
            value_bias=0.0,
            off_policy_corrections=off_policy_corrections,
        )
        snapshot = state.snapshot
        snapshot.optimizer_step = current_optimizer_step
        snapshot.policy_sequence = int(request["target_policy_sequence"])
        snapshot.processed_replay_count += len(admitted_replays)
        snapshot.processed_sample_count += sequence_count
        snapshot.processed_token_count += token_count
        snapshot.running_reward_mean = (snapshot.running_reward_mean * 0.7) + (reward_mean * 0.3)
        snapshot.running_reward_variance = (snapshot.running_reward_variance * 0.7) + (
            (reward_stddev**2) * 0.3
        )
        snapshot.running_kl_mean = (snapshot.running_kl_mean * 0.7) + (summary.kl_penalty * 0.3)
        snapshot.value_bias = 0.0
        snapshot.optimizer_momentum = (snapshot.optimizer_momentum * 0.7) + (
            summary.importance_weight_mean * 0.3
        )
        snapshot.last_backend_state_reference = (
            f"native-rl://{state.session.session_id}/policy-"
            f"{request['target_policy_sequence']}/step-{current_optimizer_step}"
        )
        snapshot.last_update = summary
        state.session.processed_items = snapshot.processed_sample_count
        state.session.optimizer_step = current_optimizer_step
        return {
            "committed_step": current_optimizer_step,
            "backend_state_reference": snapshot.last_backend_state_reference,
            "sft_anchor_loss": sft_anchor_loss,
            "sft_anchor_count": sft_anchor_count,
            "loss_weight_mean": loss_weight,
            "applied_replay_trace_ids": [
                str(replay["replay_trace_id"]) for replay in admitted_replays
            ],
        }

    def _canonical_hf_samples(
        self, admitted_replays: list[JsonDict], loaded: _LoadedHfRlSession
    ) -> list[JsonDict]:
        samples: list[JsonDict] = []
        for replay in admitted_replays:
            replay_trace_id = str(replay["replay_trace_id"])
            rollout_samples = cast(list[JsonDict], replay.get("rollout_samples") or replay.get("samples") or [])
            if not rollout_samples:
                raise ValueError(
                    f"hf rl replay {replay_trace_id} is missing rollout_samples for canonical learner input"
                )
            for sample in rollout_samples:
                prompt_text = str(sample["prompt_text"])
                completion_text = str(sample["completion_text"])
                response_ids = loaded.tokenizer.encode(
                    completion_text,
                    add_special_tokens=False,
                )
                if loaded.tokenizer.eos_token_id is not None:
                    response_ids = [*response_ids, int(loaded.tokenizer.eos_token_id)]
                if not response_ids:
                    raise ValueError(
                        f"hf rl replay {replay_trace_id} sample {sample.get('prompt_id')} has empty completion_text"
                    )
                samples.append(
                    {
                        "replay_trace_id": replay_trace_id,
                        "prompt_id": str(sample["prompt_id"]),
                        "prompt_text": prompt_text,
                        "completion_text": completion_text,
                        "old_policy_logprob": self._micros_to_signed_float(
                            int(sample["policy_logprob_micros"])
                        ),
                        "reference_logprob": (
                            None
                            if sample.get("reference_logprob_micros") is None
                            else self._micros_to_signed_float(
                                int(sample["reference_logprob_micros"])
                            )
                        ),
                        "reward": self._effective_reward(sample),
                        "loss_weight": self._effective_loss_weight(sample),
                        "token_count": int(sample.get("output_token_count") or len(response_ids)),
                        "is_sft_anchor": bool(sample.get("is_sft_anchor")),
                    }
                )
        return samples

    def _hf_response_logprob(
        self,
        loaded: _LoadedHfRlSession,
        model: Any,
        prompt_text: str,
        response_text: str,
    ) -> Any:
        return self._hf_response_logprobs(loaded, model, [(prompt_text, response_text)])[0]

    def _hf_response_logprobs(
        self,
        loaded: _LoadedHfRlSession,
        model: Any,
        pairs: list[tuple[str, str]],
    ) -> list[Any]:
        if not pairs:
            return []
        batch_limit = self._hf_logprob_batch_limit(loaded)
        if len(pairs) > batch_limit:
            results: list[Any] = []
            for start in range(0, len(pairs), batch_limit):
                results.extend(
                    self._hf_response_logprobs(
                        loaded,
                        model,
                        pairs[start : start + batch_limit],
                    )
                )
            return results
        torch_module = require_torch()
        max_length = int(cast(JsonDict, loaded.assets["hf_model"])["max_sequence_length"])
        packed_rows: list[JsonDict] = []
        max_width = 0
        for prompt_text, response_text in pairs:
            prompt_ids = loaded.tokenizer.encode(prompt_text, add_special_tokens=True)
            response_ids = loaded.tokenizer.encode(response_text, add_special_tokens=False)
            if loaded.tokenizer.eos_token_id is not None:
                response_ids = [*response_ids, int(loaded.tokenizer.eos_token_id)]
            sequence = [*prompt_ids, *response_ids]
            if len(sequence) > max_length:
                raise ValueError("hf rl sample exceeds max_sequence_length")
            response_start = len(prompt_ids)
            input_ids = sequence[:-1]
            label_ids = sequence[1:]
            include_indices = [
                index for index in range(len(input_ids)) if index + 1 >= response_start
            ]
            if not include_indices:
                raise ValueError("hf rl sample has no response tokens to score")
            max_width = max(max_width, len(input_ids))
            packed_rows.append(
                {
                    "input_ids": input_ids,
                    "label_ids": label_ids,
                    "include_indices": include_indices,
                }
            )
        pad_id = int(loaded.tokenizer.pad_token_id)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_label_ids: list[list[int]] = []
        for row in packed_rows:
            input_ids = cast(list[int], row["input_ids"])
            label_ids = cast(list[int], row["label_ids"])
            include_indices = cast(list[int], row["include_indices"])
            pad = max_width - len(input_ids)
            response_labels = [-100] * len(input_ids)
            for index in include_indices:
                response_labels[index] = label_ids[index]
            batch_input_ids.append([*input_ids, *([pad_id] * pad)])
            batch_attention_mask.append([1] * len(input_ids) + [0] * pad)
            batch_label_ids.append([*response_labels, *([-100] * pad)])
        input_tensor = torch_module.tensor(
            batch_input_ids,
            dtype=torch_module.long,
            device=loaded.device,
        )
        attention_mask = torch_module.tensor(
            batch_attention_mask,
            dtype=torch_module.long,
            device=loaded.device,
        )
        label_tensor = torch_module.tensor(
            batch_label_ids,
            dtype=torch_module.long,
            device=loaded.device,
        )
        with _hf_autocast_context(torch_module, loaded.device_kind, loaded.precision):
            output = model(input_ids=input_tensor, attention_mask=attention_mask)
        include_mask = label_tensor.ne(-100)
        selected_logits = output.logits[include_mask]
        selected_labels = label_tensor[include_mask]
        token_log_probs = torch_module.log_softmax(selected_logits, dim=-1).gather(
            1, selected_labels.unsqueeze(1)
        ).squeeze(1)
        row_indices = torch_module.arange(
            len(packed_rows), dtype=torch_module.long, device=loaded.device
        ).unsqueeze(1).expand(-1, max_width)[include_mask]
        results_tensor = torch_module.zeros(
            (len(packed_rows),), dtype=token_log_probs.dtype, device=loaded.device
        )
        results_tensor.index_add_(0, row_indices, token_log_probs)
        return [results_tensor[index] for index in range(len(packed_rows))]

    @staticmethod
    def _hf_logprob_batch_limit(loaded: _LoadedHfRlSession) -> int:
        configured = loaded.config.get("logprob_batch_size")
        if configured is not None:
            value = int(configured)
            if value <= 0:
                raise ValueError("hf rl logprob_batch_size must be positive")
            return value
        max_length = int(cast(JsonDict, loaded.assets["hf_model"])["max_sequence_length"])
        configured_token_budget = loaded.config.get("logprob_token_budget")
        if configured_token_budget is not None:
            token_budget = int(configured_token_budget)
            if token_budget <= 0:
                raise ValueError("hf rl logprob_token_budget must be positive")
            return max(1, token_budget // max(1, max_length))
        if loaded.device_kind == "cpu":
            return max(1, min(4, 1024 // max(1, max_length)))
        torch_module = require_torch()
        free_bytes = RlBackend._accelerator_free_memory_bytes(torch_module, loaded.device)
        if free_bytes is None:
            return 16
        memory_fraction = float(loaded.config.get("logprob_memory_fraction", 0.12))
        if not 0.0 < memory_fraction <= 1.0:
            raise ValueError("hf rl logprob_memory_fraction must be greater than 0 and at most 1")
        pair_bytes = RlBackend._estimate_hf_logprob_pair_bytes(loaded, max_length)
        return max(1, min(64, int((free_bytes * memory_fraction) // pair_bytes)))

    @staticmethod
    def _accelerator_free_memory_bytes(torch_module: Any, device: Any) -> int | None:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is None or not cuda.is_available():
            return None
        try:
            free_bytes, _total_bytes = cuda.mem_get_info(device)
        except TypeError:
            free_bytes, _total_bytes = cuda.mem_get_info()
        return int(free_bytes)

    @staticmethod
    def _estimate_hf_logprob_pair_bytes(loaded: _LoadedHfRlSession, max_length: int) -> int:
        model_config = getattr(loaded.policy_model, "config", None)
        hidden_size = int(getattr(model_config, "hidden_size", 4096))
        layer_count = int(getattr(model_config, "num_hidden_layers", 32))
        dtype_bytes = 2 if loaded.precision in {"bfloat16", "float16"} else 4
        activation_multiplier = 8
        logits_multiplier = 2
        activation_bytes = max_length * hidden_size * layer_count * dtype_bytes * activation_multiplier
        logits_bytes = max_length * int(getattr(model_config, "vocab_size", 32000)) * dtype_bytes * logits_multiplier
        return max(1, activation_bytes + logits_bytes)

    def _write_hf_checkpoint(
        self,
        state: RlSessionState,
        loaded: _LoadedHfRlSession,
        payload: RlWriteCheckpointPayload,
    ) -> JsonDict:
        checkpoint = payload.checkpoint
        checkpoint_id = str(cast(JsonDict, checkpoint["record"])["checkpoint_id"])
        directory = Path(state.config["artifact_root"]) / "checkpoints" / checkpoint_id
        directory.mkdir(parents=True, exist_ok=True)
        require_torch().save(
            {
                "adapter_state": self._cpu_state_dict(self._hf_adapter_state(loaded.policy_model)),
                "adapter_config": loaded.adapter_config,
                "optimizer": loaded.optimizer.state_dict(),
                "optimizer_steps": loaded.optimizer_steps,
                "precision": loaded.precision,
                "snapshot": state.snapshot.to_json(),
                "model_family": "hf_causal_lm",
                "update_mode": "adapter",
            },
            directory / "training_state.pt",
        )
        loaded.tokenizer.save_pretrained(directory / "tokenizer")
        atomic_json_write(directory / "adapter.json", loaded.adapter_config)
        atomic_json_write(directory / "checkpoint.json", checkpoint["record"])
        persist_asset_contract(directory, state.assets)
        state.checkpoints[str(checkpoint["backend_state_reference"])] = {
            "checkpoint_id": checkpoint_id,
            "backend_state_reference": checkpoint["backend_state_reference"],
            "snapshot": state.snapshot.to_json(),
        }
        state.snapshot.last_checkpoint_id = checkpoint_id
        state.snapshot.last_backend_state_reference = str(checkpoint["backend_state_reference"])
        state.session.checkpoint_path = str(directory / "training_state.pt")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def _restore_hf_checkpoint(
        self,
        loaded: _LoadedHfRlSession,
        checkpoint_path: Path,
    ) -> None:
        torch_module = require_torch()
        persisted = cast(
            JsonDict,
            torch_module.load(checkpoint_path, map_location=loaded.device, weights_only=False),
        )
        if str(persisted.get("model_family") or "") != "hf_causal_lm":
            raise ValueError("hf rl checkpoint must have model_family hf_causal_lm")
        if str(persisted.get("update_mode") or "") != "adapter":
            raise ValueError("hf rl checkpoint must have update_mode adapter")
        self._load_hf_adapter_state(
            loaded,
            checkpoint_path,
            expected_source="hf rl checkpoint",
            persisted=persisted,
        )
        loaded.optimizer.load_state_dict(persisted["optimizer"])
        loaded.optimizer_steps = int(persisted["optimizer_steps"])

    def _load_hf_adapter_state(
        self,
        loaded: _LoadedHfRlSession,
        checkpoint_path: Path,
        *,
        expected_source: str,
        target_model: Any | None = None,
        persisted: JsonDict | None = None,
    ) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"{expected_source} does not exist: {checkpoint_path}")
        if not checkpoint_path.is_file():
            raise ValueError(f"{expected_source} is not a file: {checkpoint_path}")
        torch_module = require_torch()
        payload = (
            persisted
            if persisted is not None
            else cast(
                JsonDict,
                torch_module.load(
                    checkpoint_path,
                    map_location=loaded.device,
                    weights_only=False,
                ),
            )
        )
        if "adapter_state" not in payload:
            raise ValueError(f"{expected_source} must contain adapter_state")
        update_mode = payload.get("update_mode")
        if update_mode is not None and str(update_mode) != "adapter":
            raise ValueError(f"{expected_source} must have update_mode adapter")
        model = loaded.policy_model if target_model is None else target_model
        missing, unexpected = model.load_state_dict(
            cast(dict[str, Any], payload["adapter_state"]),
            strict=False,
        )
        unexpected_lora = [name for name in unexpected if "lora_" in name]
        if unexpected_lora:
            raise ValueError(f"{expected_source} had unexpected LoRA tensors {unexpected_lora}")
        missing_lora = [name for name in missing if "lora_" in name]
        if missing_lora:
            raise ValueError(f"{expected_source} is missing LoRA tensors {missing_lora}")

    def _publish_hf_policy(
        self,
        state: RlSessionState,
        loaded: _LoadedHfRlSession,
        payload: RlPublishPolicyPayload,
    ) -> JsonDict:
        publication = payload.publication
        publication_id = str(publication["publication_id"])
        state.snapshot.policy_sequence = int(cast(JsonDict, publication["policy"])["sequence"])
        state.snapshot.published_policy_count += 1
        state.snapshot.published_policy_ids.append(publication_id)
        directory = Path(state.config["artifact_root"]) / "publications" / publication_id
        directory.mkdir(parents=True, exist_ok=True)
        require_torch().save(
            {
                "adapter_state": self._cpu_state_dict(self._hf_adapter_state(loaded.policy_model)),
                "adapter_config": loaded.adapter_config,
                "precision": loaded.precision,
                "policy_sequence": state.snapshot.policy_sequence,
                "model_family": "hf_causal_lm",
            },
            directory / "adapter.pt",
        )
        loaded.tokenizer.save_pretrained(directory / "tokenizer")
        atomic_json_write(directory / "adapter.json", loaded.adapter_config)
        atomic_json_write(
            directory / "publication.json",
            {
                "publication": publication,
                "backend_name": "pytorch_rl",
                "session_id": state.session.session_id,
            },
        )
        persist_asset_contract(directory, state.assets)
        atomic_json_write(
            Path(state.config["artifact_root"]) / "publications" / f"{publication_id}.json",
            {
                "publication": publication,
                "backend_name": "pytorch_rl",
                "session_id": state.session.session_id,
            },
        )
        return publication

    def _publish_hf_export(
        self,
        state: RlSessionState,
        loaded: _LoadedHfRlSession,
        payload: RlPublishExportPayload,
    ) -> JsonDict:
        export = payload.export
        artifact_kind = str(export["artifact_kind"])
        if artifact_kind not in {"adapter_checkpoint", "adapter"}:
            raise ValueError(
                "hf rl export currently supports artifact_kind adapter_checkpoint or adapter"
            )
        artifact_root = Path(state.config["artifact_root"])
        checkpoint_path = self._resolve_checkpoint_state_path(
            artifact_root=artifact_root,
            checkpoint={
                "record": {"checkpoint_id": str(export["checkpoint_id"])},
                **(
                    {"training_state_path": str(export["training_state_path"])}
                    if export.get("training_state_path") is not None
                    else {}
                ),
            },
        )
        self._verify_checkpoint_asset_manifest(
            state.assets,
            checkpoint_path.parent / "asset_manifest.json",
        )
        torch_module = require_torch()
        checkpoint_payload = cast(
            JsonDict,
            torch_module.load(checkpoint_path, map_location="cpu", weights_only=False),
        )
        if str(checkpoint_payload.get("model_family") or "") != "hf_causal_lm":
            raise ValueError("hf rl export checkpoint must have model_family hf_causal_lm")
        if str(checkpoint_payload.get("update_mode") or "") != "adapter":
            raise ValueError("hf rl export checkpoint must have update_mode adapter")
        directory = artifact_root / "exports" / str(export["artifact_id"])
        directory.mkdir(parents=True, exist_ok=True)
        adapter_config = cast(JsonDict, checkpoint_payload["adapter_config"])
        adapter_state = cast(dict[str, Any], checkpoint_payload["adapter_state"])
        precision = str(checkpoint_payload["precision"])
        torch_module.save(
            {
                "state": adapter_state,
                "adapter_config": adapter_config,
                "update_mode": "adapter",
                "precision": precision,
                "checkpoint_id": export["checkpoint_id"],
                "model_family": "hf_causal_lm",
                "trainer_kind": "rl",
            },
            directory / "model.pt",
        )
        loaded.tokenizer.save_pretrained(directory / "tokenizer")
        atomic_json_write(directory / "adapter.json", adapter_config)
        serving = write_peft_lora_export(
            directory,
            adapter_state=adapter_state,
            adapter_config=adapter_config,
            base_model_name_or_path=str(
                cast(JsonDict, state.assets["hf_model"])["pretrained_model_name_or_path"]
            ),
        )
        atomic_json_write(
            directory / "export.json",
            {
                "publication_id": export["publication_id"],
                "artifact_id": export["artifact_id"],
                "artifact_kind": artifact_kind,
                "model_version_id": export["model_version_id"],
                "adapter_version_id": export.get("adapter_version_id"),
                "checkpoint_id": export["checkpoint_id"],
                "precision": precision,
                "model_family": "hf_causal_lm",
                "model_format": "hf_lora_adapter_state_dict",
                "serving_format": serving["model_format"],
                "serving_weight_format": serving["weight_format"],
                "adapter_config_path": serving["adapter_config_path"],
                "adapter_weights_path": serving["adapter_weights_path"],
                "trainer_kind": "rl",
            },
        )
        atomic_json_write(
            directory / "publication_assets.json",
            list(export.get("publication_assets") or []),
        )
        persist_asset_contract(directory, state.assets)
        return {
            "artifact_id": export["artifact_id"],
            "publication_id": export["publication_id"],
            "artifact_kind": artifact_kind,
            "model_format": "hf_lora_adapter_state_dict",
            "export_path": str(directory),
        }

    def _publish_decoder_export(
        self,
        state: RlSessionState,
        loaded: _LoadedRlSession,
        payload: RlPublishExportPayload,
    ) -> JsonDict:
        export = payload.export
        artifact_kind = str(export["artifact_kind"])
        if artifact_kind != "policy_checkpoint":
            raise ValueError("decoder rl export currently supports artifact_kind policy_checkpoint")
        artifact_root = Path(state.config["artifact_root"])
        directory = artifact_root / "exports" / str(export["artifact_id"])
        directory.mkdir(parents=True, exist_ok=True)
        require_torch().save(
            {
                "model_config": self._decoder_config_to_json(loaded.model_config),
                "state": self._cpu_state_dict(loaded.policy_state),
                "precision": loaded.precision,
                "model_family": loaded.model_config.model_family,
                "trainer_kind": "rl",
            },
            directory / "model.pt",
        )
        atomic_json_write(directory / "tokenizer.json", loaded.tokenizer)
        atomic_json_write(
            directory / "model_config.json",
            self._decoder_config_to_json(loaded.model_config),
        )
        atomic_json_write(
            directory / "export.json",
            {
                "publication_id": export["publication_id"],
                "artifact_id": export["artifact_id"],
                "artifact_kind": artifact_kind,
                "model_version_id": export["model_version_id"],
                "checkpoint_id": export.get("checkpoint_id"),
                "precision": loaded.precision,
                "model_format": "torch_state_dict",
                "trainer_kind": "rl",
            },
        )
        atomic_json_write(
            directory / "publication_assets.json",
            list(export.get("publication_assets") or []),
        )
        persist_asset_contract(directory, state.assets)
        return {
            "artifact_id": export["artifact_id"],
            "publication_id": export["publication_id"],
            "artifact_kind": artifact_kind,
            "model_format": "torch_state_dict",
            "export_path": str(directory),
        }

    def _start_decoder_only_session(
        self,
        session: WorkerSession,
        assets: JsonDict,
        config: JsonDict,
    ) -> _LoadedRlSession:
        torch_module = require_torch()
        device, device_kind, precision, dtype = self._select_device_and_dtype(
            torch_module,
            str(config.get("precision") or "float32"),
            str(config.get("device_kind") or ""),
        )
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
        optimizer_parameters = list(policy_state.values())
        optimizer = torch_module.optim.AdamW(
            optimizer_parameters,
            lr=self._learning_rate(config),
            weight_decay=self._weight_decay(config),
        )
        return _LoadedRlSession(
            session_id=session.session_id,
            assets=assets,
            config=config,
            tokenizer=tokenizer,
            token_to_id=self.kernel.build_token_to_id(tokenizer),
            model_config=model_config,
            policy_state=policy_state,
            reference_state=reference_state,
            policy_model=policy_model,
            reference_model=reference_model,
            optimizer=optimizer,
            optimizer_parameters=optimizer_parameters,
            device=device,
            device_kind=device_kind,
            precision=precision,
        )

    def _canonical_samples(
        self, admitted_replays: list[JsonDict], loaded: _LoadedRlSession
    ) -> list[JsonDict]:
        samples: list[JsonDict] = []
        for replay in admitted_replays:
            replay_trace_id = str(replay["replay_trace_id"])
            rollout_samples = cast(list[JsonDict], replay.get("rollout_samples") or replay.get("samples") or [])
            if not rollout_samples:
                raise ValueError(
                    f"rl replay {replay_trace_id} is missing rollout_samples for canonical learner input"
                )
            for sample in rollout_samples:
                prompt_text = str(sample["prompt_text"])
                completion_text = str(sample["completion_text"])
                policy_logprob = self._micros_to_signed_float(int(sample["policy_logprob_micros"]))
                reference_logprob = (
                    None
                    if sample.get("reference_logprob_micros") is None
                    else self._micros_to_signed_float(int(sample["reference_logprob_micros"]))
                )
                reward = self._effective_reward(sample)
                token_count = int(sample.get("output_token_count") or len(completion_text.split()))
                if token_count <= 0:
                    raise ValueError(
                        f"rl replay {replay_trace_id} sample {sample.get('prompt_id')} has invalid output_token_count"
                    )
                response_tokens = self.kernel.encode(loaded.tokenizer, loaded.token_to_id, completion_text)
                if not response_tokens:
                    raise ValueError(
                        f"rl replay {replay_trace_id} sample {sample.get('prompt_id')} has empty completion_text"
                    )
                samples.append(
                    {
                        "replay_trace_id": replay_trace_id,
                        "prompt_id": str(sample["prompt_id"]),
                        "prompt_text": prompt_text,
                        "completion_text": completion_text,
                        "old_policy_logprob": policy_logprob,
                        "reference_logprob": reference_logprob,
                        "reward": reward,
                        "token_count": token_count,
                    }
                )
        return samples

    @staticmethod
    def _effective_reward(sample: JsonDict) -> float:
        if sample.get("final_reward_micros") is not None:
            return RlBackend._micros_to_signed_float(int(sample["final_reward_micros"]))
        reward = RlBackend._micros_to_signed_float(int(sample.get("reward_score_micros") or 0))
        verdict = str(
            sample.get("verifier_verdict") or sample.get("verdict") or "pass"
        ).strip().lower()
        if verdict == "reject":
            reward -= 1.0
        if bool(sample.get("route_instability_event")):
            reward -= 0.1
        return reward

    @staticmethod
    def _effective_loss_weight(sample: JsonDict) -> float:
        if sample.get("loss_weight_micros") is None:
            return 1.0
        return max(0.0, RlBackend._micros_to_signed_float(int(sample["loss_weight_micros"])))

    @staticmethod
    def _group_reward_stats(samples: list[JsonDict]) -> dict[str, tuple[float, float]]:
        grouped: dict[str, list[float]] = {}
        for sample in samples:
            grouped.setdefault(str(sample["replay_trace_id"]), []).append(float(sample["reward"]))
        output: dict[str, tuple[float, float]] = {}
        for replay_trace_id, rewards in grouped.items():
            mean = sum(rewards) / len(rewards)
            stddev = RlBackend._stddev(rewards, mean)
            output[replay_trace_id] = (mean, stddev)
        return output

    def _response_logprob(
        self,
        loaded: _LoadedRlSession,
        model: DecoderOnlyTransformerLm,
        prompt_text: str,
        response_text: str,
    ) -> Any:
        packed = self._prepare_response_sequence(loaded, prompt_text, response_text)
        torch_module = require_torch()
        hidden = model.hidden_states(cast(list[int], packed["input_token_ids"]), loaded.device)
        logits = hidden.matmul(model.lm_head_weight.transpose(0, 1))
        if model.lm_head_bias is not None:
            logits = logits + model.lm_head_bias
        include_index_tensor = torch_module.tensor(
            cast(list[int], packed["include_indices"]),
            dtype=torch_module.int64,
            device=loaded.device,
        )
        selected_logits = logits.index_select(0, include_index_tensor)
        selected_labels = torch_module.tensor(
            [cast(list[int], packed["label_token_ids"])[index] for index in cast(list[int], packed["include_indices"])],
            dtype=torch_module.int64,
            device=loaded.device,
        )
        token_log_probs = torch_module.log_softmax(selected_logits, dim=-1)
        gathered = token_log_probs.gather(1, selected_labels.unsqueeze(1)).squeeze(1)
        return gathered.sum()

    def _prepare_response_sequence(
        self, loaded: _LoadedRlSession, prompt_text: str, response_text: str
    ) -> JsonDict:
        tokenizer = loaded.tokenizer
        prompt_tokens = self.kernel.encode(tokenizer, loaded.token_to_id, prompt_text)
        response_tokens = self.kernel.encode(tokenizer, loaded.token_to_id, response_text)
        sequence = [int(tokenizer["bos_token_id"]), *prompt_tokens]
        response_start = len(sequence)
        sequence.extend(response_tokens)
        sequence.append(int(tokenizer["eos_token_id"]))
        if len(sequence) > loaded.model_config.max_sequence_length:
            raise ValueError("rl sample exceeds decoder-only model_config max_sequence_length")
        input_token_ids = sequence[:-1]
        label_token_ids = sequence[1:]
        include_indices = [
            index for index in range(len(input_token_ids)) if index + 1 >= response_start
        ]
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
    def _is_hf_assets(assets: JsonDict) -> bool:
        return isinstance(assets.get("hf_model"), dict)

    @staticmethod
    def _hf_adapter_state(model: Any) -> dict[str, Any]:
        return {
            name: tensor
            for name, tensor in model.state_dict().items()
            if "lora_a" in name or "lora_b" in name
        }

    @staticmethod
    def _select_device_and_dtype(
        torch_module: Any,
        requested_precision: str = "float32",
        requested_device_kind: str = "",
    ) -> tuple[Any, str, str, Any]:
        normalized_device_kind = requested_device_kind.strip().lower()
        if normalized_device_kind == "cpu":
            device = torch_module.device("cpu")
            return (
                device,
                "cpu",
                "float32",
                RlBackend._precision_dtype(torch_module, "float32", "cpu"),
            )
        if torch_module.cuda.is_available():
            device = torch_module.device("cuda")
            device_kind = "rocm" if getattr(torch_module.version, "hip", None) else "cuda"
            if normalized_device_kind and normalized_device_kind not in {
                "cuda",
                "gpu",
                "hip",
                "rocm",
            }:
                raise ValueError(f"unsupported rl device_kind {requested_device_kind!r}")
            precision = requested_precision
            if precision in {"bf16", "bfloat16"}:
                return device, device_kind, "bf16", torch_module.bfloat16
            if precision in {"fp16", "float16"}:
                return device, device_kind, "fp16", torch_module.float16
            return device, device_kind, "float32", torch_module.float32
        if normalized_device_kind and normalized_device_kind != "cpu":
            raise RuntimeError(
                f"requested rl device_kind {requested_device_kind!r} but no PyTorch GPU is available"
            )
        device = torch_module.device("cpu")
        return (
            device,
            "cpu",
            "float32",
            RlBackend._precision_dtype(torch_module, "float32", "cpu"),
        )

    @staticmethod
    def _precision_dtype(torch_module: Any, precision: str, device_kind: str) -> Any:
        if precision == "bf16" and device_kind != "cpu":
            return torch_module.bfloat16
        if precision == "fp16" and device_kind != "cpu":
            return torch_module.float16
        return torch_module.float32

    @staticmethod
    def _learning_rate(config: JsonDict) -> float:
        return RlBackend._micros_to_float(int(config["learning_rate_micros"]))

    @staticmethod
    def _weight_decay(config: JsonDict) -> float:
        return float(config.get("weight_decay", 0.0))

    @staticmethod
    def _micros_to_float(value: int) -> float:
        return max(float(value) / 1_000_000.0, 0.0)

    @staticmethod
    def _micros_to_signed_float(value: int) -> float:
        return float(value) / 1_000_000.0

    @staticmethod
    def _stddev(values: list[float], mean: float) -> float:
        if len(values) <= 1:
            return 0.0
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return math.sqrt(max(variance, 0.0))

    @staticmethod
    def resolve_storage_path(storage_uri: str) -> Path:
        if storage_uri.startswith("file://"):
            return Path(storage_uri.removeprefix("file://"))
        path = Path(storage_uri)
        if path.is_absolute() or path.exists():
            return path
        raise ValueError(f"unsupported rl storage uri {storage_uri}")

    @staticmethod
    def _read_json(path: Path) -> JsonDict:
        return cast(JsonDict, dict(json.loads(path.read_text(encoding="utf-8"))))

    @staticmethod
    def _resolve_checkpoint_state_path(
        *,
        artifact_root: Path,
        checkpoint: JsonDict,
    ) -> Path:
        explicit_path = checkpoint.get("training_state_path")
        if explicit_path is not None:
            path = Path(str(explicit_path)).expanduser()
        else:
            checkpoint_id = str(cast(JsonDict, checkpoint["record"])["checkpoint_id"])
            path = artifact_root / "checkpoints" / checkpoint_id / "training_state.pt"
        if not path.exists():
            raise FileNotFoundError(f"rl checkpoint training_state.pt does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"rl checkpoint path is not a file: {path}")
        return path

    @staticmethod
    def _verify_checkpoint_asset_manifest(
        current_assets: JsonDict,
        manifest_path: Path,
    ) -> None:
        if not manifest_path.exists():
            return
        current_manifest = cast(JsonDict, current_assets.get("manifest") or {})
        if not current_manifest:
            raise ValueError("current rl assets do not expose a manifest for restore validation")
        persisted_manifest = RlBackend._read_json(manifest_path)
        for key in ("runtime_family", "model_version_id"):
            if persisted_manifest.get(key) != current_manifest.get(key):
                raise ValueError(
                    f"checkpoint asset manifest {key} does not match current rl session assets"
                )
        if _portable_manifest_execution(persisted_manifest) != _portable_manifest_execution(
            current_manifest
        ):
            raise ValueError(
                "checkpoint asset manifest execution shape does not match current rl session assets"
            )
        persisted_assets = cast(JsonDict, persisted_manifest.get("assets") or {})
        current_manifest_assets = cast(JsonDict, current_manifest.get("assets") or {})
        for name in (
            "hf_model",
            "reference_hf_model",
            "tokenizer",
            "adapter",
            "model_config",
            "policy_model",
            "reference_model",
            "reward_model",
            "verifier_model",
        ):
            if name not in persisted_assets and name not in current_manifest_assets:
                continue
            if _portable_asset_component(persisted_assets.get(name)) != (
                _portable_asset_component(current_manifest_assets.get(name))
            ):
                raise ValueError(
                    f"checkpoint asset manifest component {name} does not match current rl session assets"
                )


def _portable_manifest_execution(manifest: JsonDict) -> JsonDict:
    execution = cast(JsonDict, manifest.get("execution") or {})
    return {
        key: copy.deepcopy(value)
        for key, value in execution.items()
        if key != "artifact_root"
    }


def _portable_asset_component(component: object) -> JsonDict | None:
    if not isinstance(component, dict):
        return None
    payload = cast(JsonDict, component)
    return {
        "asset_kind": payload.get("asset_kind"),
        "format": payload.get("format"),
        "logical_name": payload.get("logical_name"),
        "revision_identity": payload.get("revision_identity"),
        "shape": copy.deepcopy(payload.get("shape")),
    }
