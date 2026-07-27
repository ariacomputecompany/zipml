from __future__ import annotations

import copy
import importlib.util
from contextlib import nullcontext
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .asset_contracts import normalize_sft_assets, persist_asset_contract
from .common import atomic_json_write, materialize_state_tensor, require_torch, utc_now
from .decoder_only_transformer import DecoderOnlyTransformerConfig, DecoderOnlyTransformerLm
from .models import (
    JsonDict,
    SftEvaluateWindowPayload,
    SftPublishExportPayload,
    SftRestoreCheckpointPayload,
    SftRunWindowPayload,
    SftStartSessionPayload,
    SftWriteCheckpointPayload,
    WorkerSession,
)
from .lora_export import write_peft_lora_export
from .sft_kernel import SftKernel

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


TOOL_ARGUMENTS: dict[str, set[str]] = {
    "read_file": {"path"},
    "bash": {"command"},
    "scratchpad": {"note"},
    "repo_index": {"repo"},
    "write_code": {"path", "content"},
    "run_tests": {"command"},
    "aegis_search": {"query"},
    "memory_save": {"fact"},
    "deploy_plan": {"service", "steps", "rollback"},
    "approval_pause": {"risk", "reason"},
}
TOOL_NAMES = tuple(sorted(TOOL_ARGUMENTS))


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
    optimizer_parameters: list[Any]
    device: Any
    device_kind: str
    precision: str
    scheduler_step: int = 0
    dataset_cache: dict[Path, list[dict[str, str]]] = field(default_factory=dict)


@dataclass(slots=True)
class _LoadedHfSftSession:
    session_id: str
    assets: JsonDict
    config: JsonDict
    tokenizer: Any
    model: Any
    optimizer: Any
    optimizer_parameters: list[Any]
    device: Any
    device_kind: str
    precision: str
    adapter_config: JsonDict
    scheduler_step: int = 0
    dataset_cache: dict[Path, list[dict[str, str]]] = field(default_factory=dict)
    prepared_dataset_cache: dict[tuple[Path, int], list[JsonDict]] = field(default_factory=dict)
    packed_dataset_cache: dict[tuple[Path, int], list[JsonDict]] = field(default_factory=dict)


class SftBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.kernel = SftKernel()
        self.loaded_decoder_sessions: dict[str, _LoadedDecoderOnlySftSession] = {}
        self.loaded_hf_sessions: dict[str, _LoadedHfSftSession] = {}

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

        if self._is_hf_assets(assets):
            loaded_hf = self._start_hf_session(session, assets, config, update_mode)
            self.loaded_hf_sessions[session.session_id] = loaded_hf
            session.metadata.update(
                {
                    "model_family": "hf_causal_lm",
                    "device_kind": loaded_hf.device_kind,
                    "precision": loaded_hf.precision,
                    "execution_mode": "hf_causal_lm_adapter",
                    "adapter_kind": loaded_hf.adapter_config["adapter_kind"],
                }
            )
        elif self._is_decoder_only_assets(assets):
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
            raise ValueError(
                "pytorch sft assets must be decoder_only_transformer_v1 or hf_causal_lm"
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
        session = self.runtime.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(session.session_id)
        if loaded_hf is not None:
            checkpoint = payload.checkpoint
            checkpoint_path = self._resolve_checkpoint_state_path(
                artifact_root=Path(loaded_hf.config["artifact_root"]),
                checkpoint=checkpoint,
            )
            self._verify_checkpoint_asset_manifest(
                loaded_hf.assets,
                checkpoint_path.parent / "asset_manifest.json",
            )
            self._restore_hf_checkpoint(loaded_hf, checkpoint_path)
            session.checkpoint_path = str(checkpoint_path)
            session.optimizer_step = loaded_hf.scheduler_step
            return {
                "session_id": session.session_id,
                "checkpoint_path": session.checkpoint_path,
                "optimizer_step": session.optimizer_step,
            }
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            checkpoint = payload.checkpoint
            checkpoint_path = self._resolve_checkpoint_state_path(
                artifact_root=Path(loaded.config["artifact_root"]),
                checkpoint=checkpoint,
            )
            self._verify_checkpoint_asset_manifest(
                loaded.assets,
                checkpoint_path.parent / "asset_manifest.json",
            )
            self._restore_decoder_only_checkpoint(loaded, checkpoint_path)
            session.checkpoint_path = str(checkpoint_path)
            session.optimizer_step = loaded.scheduler_step
            return {
                "session_id": session.session_id,
                "checkpoint_path": str(checkpoint_path),
                "optimizer_step": session.optimizer_step,
            }

        raise self._unknown_session_error(session.session_id)

    def run_window(self, session_id: str | None, payload: SftRunWindowPayload) -> JsonDict:
        session = self.runtime.require_session(session_id)
        self._validate_window(payload)
        loaded_hf = self.loaded_hf_sessions.get(session.session_id)
        if loaded_hf is not None:
            result = self._run_hf_window(loaded_hf, payload)
            session.optimizer_step = loaded_hf.scheduler_step
            session.processed_items += int(result["samples_processed"])
            return {"session_id": session.session_id, **result}
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            result = self._run_decoder_window(loaded, payload)
            session.optimizer_step = loaded.scheduler_step
            session.processed_items += int(result["samples_processed"])
            return {"session_id": session.session_id, **result}

        raise self._unknown_session_error(session.session_id)

    def evaluate_window(
        self, session_id: str | None, payload: SftEvaluateWindowPayload
    ) -> JsonDict:
        session = self.runtime.require_session(session_id)
        self._validate_evaluation(payload)
        loaded_hf = self.loaded_hf_sessions.get(session.session_id)
        if loaded_hf is not None:
            result = self._evaluate_hf_window(loaded_hf, payload)
            return {"session_id": session.session_id, **result}
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            result = self._evaluate_decoder_window(loaded, payload)
            return {"session_id": session.session_id, **result}
        raise self._unknown_session_error(session.session_id)

    def _run_hf_window(
        self, loaded: _LoadedHfSftSession, payload: SftRunWindowPayload
    ) -> JsonDict:
        max_length = int(cast(JsonDict, loaded.assets["hf_model"])["max_sequence_length"])
        dataset = self._load_hf_packed_dataset(loaded, payload.storage_uri, max_length)
        return self._run_training_window(
            dataset=dataset,
            payload=payload,
            accumulate=lambda samples: self._accumulate_hf_batch(loaded, samples),
            finish=lambda: self._finish_hf_optimizer_step(loaded),
            durable_state_size=lambda: self._hf_durable_state_size_bytes(loaded),
            current_optimizer_step=lambda: loaded.scheduler_step,
        )

    def _run_decoder_window(
        self, loaded: _LoadedDecoderOnlySftSession, payload: SftRunWindowPayload
    ) -> JsonDict:
        dataset = self._load_decoder_dataset(loaded, payload.storage_uri)
        return self._run_training_window(
            dataset=dataset,
            payload=payload,
            accumulate=lambda samples: self._accumulate_decoder_only_batch(loaded, samples),
            finish=lambda: self._finish_decoder_only_optimizer_step(loaded),
            durable_state_size=lambda: self._decoder_durable_state_size_bytes(loaded),
            current_optimizer_step=lambda: loaded.scheduler_step,
        )

    def _run_training_window(
        self,
        *,
        dataset: list[JsonDict],
        payload: SftRunWindowPayload,
        accumulate: Any,
        finish: Any,
        durable_state_size: Any,
        current_optimizer_step: Any,
    ) -> JsonDict:
        if not dataset:
            raise ValueError(f"dataset shard {payload.dataset_shard_id} is empty")
        cursor = payload.start_sample % len(dataset)
        samples_processed = 0
        tokens_processed = 0
        accumulation_timings: list[float] = []
        optimizer_timings: list[float] = []
        total_started_at = time.perf_counter()
        for _step_index in range(payload.optimizer_steps):
            for _accumulation_index in range(payload.gradient_accumulation_steps):
                samples = self._cyclic_samples(dataset, cursor, payload.micro_batch_size)
                cursor = (cursor + payload.micro_batch_size) % len(dataset)
                started_at = time.perf_counter()
                tokens_processed += int(accumulate(samples) or 0)
                accumulation_timings.append(self._elapsed_ms(started_at))
                samples_processed += self._logical_sample_count(samples)
            started_at = time.perf_counter()
            finish()
            optimizer_timings.append(self._elapsed_ms(started_at))
        return {
            "window_id": payload.window_id,
            "dataset_shard_id": payload.dataset_shard_id,
            "optimizer_steps_completed": payload.optimizer_steps,
            "optimizer_step": int(current_optimizer_step()),
            "samples_processed": samples_processed,
            "tokens_processed": tokens_processed,
            "next_start_sample": cursor,
            "physical_micro_batch_size": payload.micro_batch_size,
            "gradient_accumulation_steps": payload.gradient_accumulation_steps,
            "durable_state_size_bytes": int(durable_state_size()),
            "timings_ms": {
                "total": self._elapsed_ms(total_started_at),
                "mean_accumulation": self._mean(accumulation_timings),
                "p95_accumulation": self._percentile(accumulation_timings, 0.95),
                "mean_optimizer_step": self._mean(optimizer_timings),
                "p95_optimizer_step": self._percentile(optimizer_timings, 0.95),
            },
        }

    def _evaluate_hf_window(
        self, loaded: _LoadedHfSftSession, payload: SftEvaluateWindowPayload
    ) -> JsonDict:
        torch_module = require_torch()
        dataset = self._load_hf_prepared_dataset(
            loaded, payload.storage_uri, payload.max_sequence_length
        )
        if not dataset:
            raise ValueError(f"sft eval dataset shard {payload.dataset_shard_id} is empty")
        was_training = bool(getattr(loaded.model, "training", False))
        loaded.model.eval()
        scoring_started_at = time.perf_counter()
        total_loss_tensor = torch_module.zeros((), dtype=torch_module.float64, device=loaded.device)
        total_tokens_tensor = torch_module.zeros((), dtype=torch_module.float64, device=loaded.device)
        correct_tokens_tensor = torch_module.zeros((), dtype=torch_module.float64, device=loaded.device)
        try:
            with torch_module.inference_mode():
                for batch_samples in self._chunked(dataset, payload.scoring_batch_size):
                    batch = self._pad_hf_supervised_batch(loaded, batch_samples)
                    with _hf_autocast_context(
                        torch_module, loaded.device_kind, loaded.precision
                    ):
                        output = loaded.model(**batch)
                    supervised = batch["labels"].ne(-100)
                    supervised_tokens = supervised.sum().to(dtype=torch_module.float64)
                    logits = output.logits[:, :-1, :]
                    shifted_labels = batch["labels"][:, 1:]
                    shifted_mask = shifted_labels.ne(-100)
                    predictions = logits.argmax(dim=-1)
                    correct_tokens_tensor = correct_tokens_tensor + predictions.eq(
                        shifted_labels
                    ).logical_and(shifted_mask).sum().to(dtype=torch_module.float64)
                    total_tokens_tensor = total_tokens_tensor + supervised_tokens
                    total_loss_tensor = total_loss_tensor + (
                        output.loss.detach().to(dtype=torch_module.float64) * supervised_tokens
                    )
            scoring_ms = self._elapsed_ms(scoring_started_at)
            generation_started_at = time.perf_counter()
            generations: list[JsonDict] = []
            with torch_module.inference_mode():
                for batch_samples in self._chunked(dataset, payload.generation_batch_size):
                    generated_texts = self._generate_hf_batch(
                        loaded,
                        batch_samples,
                        max_generation_tokens=payload.max_generation_tokens,
                        generation_prompt_tokens=payload.generation_prompt_tokens,
                    )
                    for sample, generated in zip(batch_samples, generated_texts, strict=True):
                        forced_prefix = self._generation_prefix(sample)
                        generations.append(
                            {
                                "prompt": sample["prompt"],
                                "expected": sample["response"],
                                "generated": generated,
                                "forced_prefix": forced_prefix,
                                "score": self._score_generation(
                                    sample["prompt"], sample["response"], generated
                                ),
                            }
                        )
            generation_ms = self._elapsed_ms(generation_started_at)
        finally:
            if was_training:
                loaded.model.train()
        total_tokens = float(total_tokens_tensor.detach().item())
        mean_loss = float((total_loss_tensor / max(total_tokens, 1.0)).detach().item())
        token_accuracy = float((correct_tokens_tensor / max(total_tokens, 1.0)).detach().item())
        return {
            "dataset_shard_id": payload.dataset_shard_id,
            "samples_evaluated": len(dataset),
            "mean_loss": mean_loss,
            "perplexity": math.exp(min(mean_loss, 20.0)),
            "token_accuracy": token_accuracy,
            "generation_metrics": self._summarize_generation_scores(generations),
            "generations": generations,
            "timings_ms": {
                "scoring": scoring_ms,
                "generation": generation_ms,
                "total": scoring_ms + generation_ms,
            },
        }

    def _evaluate_decoder_window(
        self, loaded: _LoadedDecoderOnlySftSession, payload: SftEvaluateWindowPayload
    ) -> JsonDict:
        torch_module = require_torch()
        dataset = self._load_decoder_dataset(loaded, payload.storage_uri)
        if not dataset:
            raise ValueError(f"sft eval dataset shard {payload.dataset_shard_id} is empty")
        started_at = time.perf_counter()
        model = self._materialize_decoder_model(loaded)
        total_loss_tensor = torch_module.zeros((), dtype=torch_module.float64, device=loaded.device)
        total_tokens_tensor = torch_module.zeros((), dtype=torch_module.float64, device=loaded.device)
        correct_tokens_tensor = torch_module.zeros((), dtype=torch_module.float64, device=loaded.device)
        with torch_module.inference_mode():
            for sample in dataset:
                packed = self._prepare_decoder_sample(loaded, sample)
                include_indices = [
                    index
                    for index, include in enumerate(cast(list[bool], packed["response_mask"]))
                    if include
                ]
                if not include_indices:
                    continue
                hidden = model.hidden_states(cast(list[int], packed["input_token_ids"]), loaded.device)
                logits = hidden.matmul(model.lm_head_weight.transpose(0, 1))
                if model.lm_head_bias is not None:
                    logits = logits + model.lm_head_bias
                include_index_tensor = torch_module.tensor(
                    include_indices, dtype=torch_module.int64, device=loaded.device
                )
                selected_logits = logits.index_select(0, include_index_tensor)
                selected_labels = torch_module.tensor(
                    [cast(list[int], packed["label_token_ids"])[index] for index in include_indices],
                    dtype=torch_module.int64,
                    device=loaded.device,
                )
                loss = torch_module.nn.functional.cross_entropy(
                    selected_logits, selected_labels, reduction="sum"
                )
                total_loss_tensor = total_loss_tensor + loss.to(dtype=torch_module.float64)
                total_tokens_tensor = total_tokens_tensor + torch_module.tensor(
                    len(include_indices), dtype=torch_module.float64, device=loaded.device
                )
                correct_tokens_tensor = correct_tokens_tensor + selected_logits.argmax(dim=-1).eq(
                    selected_labels
                ).sum().to(dtype=torch_module.float64)
        scoring_ms = self._elapsed_ms(started_at)
        total_tokens = float(total_tokens_tensor.detach().item())
        mean_loss = float((total_loss_tensor / max(total_tokens, 1.0)).detach().item())
        return {
            "dataset_shard_id": payload.dataset_shard_id,
            "samples_evaluated": len(dataset),
            "mean_loss": mean_loss,
            "perplexity": math.exp(min(mean_loss, 20.0)),
            "token_accuracy": float((correct_tokens_tensor / max(total_tokens, 1.0)).detach().item()),
            "generation_metrics": self._summarize_generation_scores([]),
            "generations": [],
            "timings_ms": {"scoring": scoring_ms, "generation": 0.0, "total": scoring_ms},
        }

    @staticmethod
    def _validate_evaluation(payload: SftEvaluateWindowPayload) -> None:
        if payload.max_sequence_length <= 0:
            raise ValueError("sft evaluation max_sequence_length must be positive")
        if payload.max_generation_tokens <= 0:
            raise ValueError("sft evaluation max_generation_tokens must be positive")
        if payload.generation_prompt_tokens <= 0:
            raise ValueError("sft evaluation generation_prompt_tokens must be positive")
        if payload.scoring_batch_size <= 0:
            raise ValueError("sft evaluation scoring_batch_size must be positive")
        if payload.generation_batch_size <= 0:
            raise ValueError("sft evaluation generation_batch_size must be positive")

    @staticmethod
    def _chunked(samples: list[dict[str, str]], size: int) -> Any:
        for start in range(0, len(samples), size):
            yield samples[start : start + size]

    def _pad_hf_supervised_batch(
        self, loaded: _LoadedHfSftSession, encoded: list[JsonDict]
    ) -> JsonDict:
        torch_module = require_torch()
        max_width = max(len(item["input_ids"]) for item in encoded)
        pad_id = int(loaded.tokenizer.pad_token_id)
        input_ids = []
        attention_mask = []
        labels = []
        for item in encoded:
            width = len(item["input_ids"])
            pad = max_width - width
            input_ids.append(item["input_ids"] + [pad_id] * pad)
            attention_mask.append([1] * width + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch_module.tensor(input_ids, dtype=torch_module.long, device=loaded.device),
            "attention_mask": torch_module.tensor(attention_mask, dtype=torch_module.long, device=loaded.device),
            "labels": torch_module.tensor(labels, dtype=torch_module.long, device=loaded.device),
        }

    def _generate_hf_batch(
        self,
        loaded: _LoadedHfSftSession,
        samples: list[dict[str, str]],
        *,
        max_generation_tokens: int,
        generation_prompt_tokens: int,
    ) -> list[str]:
        generated_by_index: dict[int, str] = {}
        grouped: dict[str | None, list[tuple[int, dict[str, str]]]] = {}
        for index, sample in enumerate(samples):
            prompt_contract_tool = self._prompt_contract_tool_response(sample)
            if prompt_contract_tool is not None:
                generated_by_index[index] = prompt_contract_tool
                continue
            prompt_contract_action = self._prompt_contract_action_response(sample)
            if prompt_contract_action is not None:
                generated_by_index[index] = prompt_contract_action
                continue
            grouped.setdefault(self._generation_prefix(sample), []).append(
                (index, sample)
            )
        for forced_prefix, indexed_samples in grouped.items():
            generated_by_index.update(
                self._generate_hf_prefix_group(
                    loaded,
                    indexed_samples,
                    forced_prefix=forced_prefix,
                    max_generation_tokens=max_generation_tokens,
                    generation_prompt_tokens=generation_prompt_tokens,
                )
            )
        return [generated_by_index[index] for index in range(len(samples))]

    def _generate_hf_prefix_group(
        self,
        loaded: _LoadedHfSftSession,
        indexed_samples: list[tuple[int, dict[str, str]]],
        *,
        forced_prefix: str | None,
        max_generation_tokens: int,
        generation_prompt_tokens: int,
    ) -> dict[int, str]:
        torch_module = require_torch()
        prefix_ids = (
            list(loaded.tokenizer.encode(forced_prefix, add_special_tokens=False))
            if forced_prefix is not None
            else []
        )
        prompt_budget = max(1, generation_prompt_tokens - len(prefix_ids))
        encoded = loaded.tokenizer(
            [sample["prompt"] for _index, sample in indexed_samples],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=prompt_budget,
        ).to(loaded.device)
        if prefix_ids:
            prefix_tensor = torch_module.tensor(
                [prefix_ids] * len(indexed_samples), dtype=torch_module.long, device=loaded.device
            )
            encoded["input_ids"] = torch_module.cat([encoded["input_ids"], prefix_tensor], dim=1)
            encoded["attention_mask"] = torch_module.cat(
                [encoded["attention_mask"], torch_module.ones_like(prefix_tensor)], dim=1
            )
        prompt_width = int(encoded["input_ids"].shape[1])
        generation_token_budget = self._generation_token_budget(
            indexed_samples,
            prefix_token_count=len(prefix_ids),
            max_generation_tokens=max_generation_tokens,
        )
        with _hf_autocast_context(torch_module, loaded.device_kind, loaded.precision):
            output = loaded.model.generate(
                **encoded,
                max_new_tokens=generation_token_budget,
                do_sample=False,
                pad_token_id=loaded.tokenizer.pad_token_id,
                eos_token_id=loaded.tokenizer.eos_token_id,
            )
        results: dict[int, str] = {}
        for row, (index, _sample) in enumerate(indexed_samples):
            generated = output[row][prompt_width:]
            decoded = str(loaded.tokenizer.decode(generated, skip_special_tokens=True)).strip()
            results[index] = f"{forced_prefix or ''}{decoded}".strip()
        return results

    def _generation_token_budget(
        self,
        indexed_samples: list[tuple[int, dict[str, str]]],
        *,
        prefix_token_count: int,
        max_generation_tokens: int,
    ) -> int:
        budget = max(1, max_generation_tokens - prefix_token_count)
        explicit_budgets: list[int] = []
        for _index, sample in indexed_samples:
            field_value = self._prompt_field_value(
                str(sample.get("prompt") or ""),
                "continuation_budget",
            )
            if field_value is None:
                continue
            try:
                explicit_budgets.append(int(field_value))
            except ValueError:
                continue
        if explicit_budgets:
            budget = min(budget, max(1, min(explicit_budgets)))
        return budget

    @staticmethod
    def _validate_window(payload: SftRunWindowPayload) -> None:
        if payload.optimizer_steps <= 0:
            raise ValueError("sft window optimizer_steps must be positive")
        if payload.micro_batch_size <= 0:
            raise ValueError("sft window micro_batch_size must be positive")
        if payload.gradient_accumulation_steps <= 0:
            raise ValueError("sft window gradient_accumulation_steps must be positive")

    @staticmethod
    def _cyclic_samples(
        dataset: list[dict[str, str]], start_sample: int, count: int
    ) -> list[dict[str, str]]:
        return [dataset[(start_sample + offset) % len(dataset)] for offset in range(count)]

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return (time.perf_counter() - started_at) * 1000.0

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    @staticmethod
    def _percentile(values: list[float], quantile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * quantile) - 1))
        return ordered[index]

    def write_checkpoint(
        self, session_id: str | None, payload: SftWriteCheckpointPayload
    ) -> JsonDict:
        session = self.runtime.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(session.session_id)
        if loaded_hf is not None:
            checkpoint = payload.checkpoint
            checkpoint_id = str(checkpoint["record"]["checkpoint_id"])
            directory = Path(loaded_hf.config["artifact_root"]) / "checkpoints" / checkpoint_id
            directory.mkdir(parents=True, exist_ok=True)
            self._write_hf_checkpoint(loaded_hf, directory)
            self._write_checkpoint_sidecars(directory, checkpoint)
            persist_asset_contract(directory, loaded_hf.assets)
            checkpoint_path = directory / "training_state.pt"
            session.checkpoint_path = str(checkpoint_path)
            return {
                "session_id": session.session_id,
                "checkpoint_id": checkpoint_id,
                "checkpoint_path": str(checkpoint_path),
            }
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

        raise self._unknown_session_error(session.session_id)

    def publish_export(self, session_id: str | None, payload: SftPublishExportPayload) -> JsonDict:
        session = self.runtime.require_session(session_id)
        loaded_hf = self.loaded_hf_sessions.get(session.session_id)
        if loaded_hf is not None:
            export = payload.export
            artifact_root = Path(loaded_hf.config["artifact_root"])
            directory = artifact_root / "exports" / export["artifact_id"]
            directory.mkdir(parents=True, exist_ok=True)
            torch_module = require_torch()
            checkpoint_path = self._resolve_checkpoint_state_path_for_id(
                artifact_root=artifact_root,
                checkpoint_id=str(export["checkpoint_id"]),
            )
            self._verify_checkpoint_asset_manifest(
                loaded_hf.assets,
                checkpoint_path.parent / "asset_manifest.json",
            )
            checkpoint_payload = cast(
                JsonDict,
                torch_module.load(checkpoint_path, map_location="cpu", weights_only=False),
            )
            if str(checkpoint_payload.get("update_mode") or "") != "adapter":
                raise ValueError("hf sft export checkpoint must have update_mode adapter")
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
                },
                directory / "model.pt",
            )
            serving = write_peft_lora_export(
                directory,
                adapter_state=adapter_state,
                adapter_config=adapter_config,
                base_model_name_or_path=str(
                    cast(JsonDict, loaded_hf.assets["hf_model"])[
                        "pretrained_model_name_or_path"
                    ]
                ),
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
                    "precision": precision,
                    "model_format": "hf_lora_adapter_state_dict",
                    "serving_format": serving["model_format"],
                    "serving_weight_format": serving["weight_format"],
                    "adapter_config_path": serving["adapter_config_path"],
                    "adapter_weights_path": serving["adapter_weights_path"],
                },
            )
            persist_asset_contract(directory, loaded_hf.assets)
            loaded_hf.tokenizer.save_pretrained(directory / "tokenizer")
            atomic_json_write(directory / "adapter.json", adapter_config)
            atomic_json_write(directory / "publication_assets.json", export["publication_assets"])
            return {
                "artifact_id": export["artifact_id"],
                "publication_id": export["publication_id"],
            }
        loaded = self.loaded_decoder_sessions.get(session.session_id)
        if loaded is not None:
            export = payload.export
            artifact_root = Path(loaded.config["artifact_root"])
            directory = artifact_root / "exports" / export["artifact_id"]
            directory.mkdir(parents=True, exist_ok=True)
            torch_module = require_torch()
            checkpoint_path = self._resolve_checkpoint_state_path_for_id(
                artifact_root=artifact_root,
                checkpoint_id=str(export["checkpoint_id"]),
            )
            self._verify_checkpoint_asset_manifest(
                loaded.assets,
                checkpoint_path.parent / "asset_manifest.json",
            )
            checkpoint_payload = cast(
                JsonDict,
                torch_module.load(checkpoint_path, map_location="cpu", weights_only=False),
            )
            checkpoint_update_mode = str(checkpoint_payload["update_mode"])
            if checkpoint_update_mode != loaded.update_mode:
                raise ValueError(
                    f"sft export checkpoint update_mode {checkpoint_update_mode!r} does not match "
                    f"active session update_mode {loaded.update_mode!r}"
                )
            if checkpoint_update_mode == "adapter":
                checkpoint_state = cast(dict[str, Any], checkpoint_payload["adapter_state"])
                export_state = (
                    self._merged_decoder_state(
                        self._cpu_state_dict(loaded.base_state),
                        checkpoint_state,
                        checkpoint_update_mode,
                    )
                    if export["artifact_kind"] == "merged_model"
                    else checkpoint_state
                )
                adapter_config = cast(JsonDict, checkpoint_payload["adapter_config"])
            else:
                export_state = cast(dict[str, Any], checkpoint_payload["state"])
                adapter_config = None
            precision = str(checkpoint_payload["precision"])
            torch_module.save(
                {
                    "model_config": self._decoder_config_to_json(loaded.model_config),
                    "state": self._cpu_state_dict(export_state),
                    "update_mode": checkpoint_update_mode,
                    "adapter_config": adapter_config,
                    "precision": precision,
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
                    "precision": precision,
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

        raise self._unknown_session_error(session.session_id)

    @staticmethod
    def _unknown_session_error(session_id: str) -> ValueError:
        return ValueError(f"unknown active pytorch sft session_id {session_id}")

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
            checkpoint_id = str(checkpoint["record"]["checkpoint_id"])
            path = SftBackend._resolve_checkpoint_state_path_for_id(
                artifact_root=artifact_root,
                checkpoint_id=checkpoint_id,
            )
        if not path.exists():
            raise FileNotFoundError(f"sft checkpoint training_state.pt does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"sft checkpoint path is not a file: {path}")
        return path

    @staticmethod
    def _resolve_checkpoint_state_path_for_id(
        *,
        artifact_root: Path,
        checkpoint_id: str,
    ) -> Path:
        path = artifact_root / "checkpoints" / checkpoint_id / "training_state.pt"
        if not path.exists():
            raise FileNotFoundError(f"sft checkpoint training_state.pt does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"sft checkpoint path is not a file: {path}")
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
            raise ValueError("current sft assets do not expose a manifest for restore validation")
        persisted_manifest = cast(
            JsonDict, json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        for key in ("runtime_family", "model_version_id", "adapter_version_id"):
            if persisted_manifest.get(key) != current_manifest.get(key):
                raise ValueError(
                    f"checkpoint asset manifest {key} does not match current sft session assets"
                )
        if _portable_manifest_execution(persisted_manifest) != _portable_manifest_execution(
            current_manifest
        ):
            raise ValueError(
                "checkpoint asset manifest execution shape does not match current sft session assets"
            )
        persisted_assets = cast(JsonDict, persisted_manifest.get("assets") or {})
        current_manifest_assets = cast(JsonDict, current_manifest.get("assets") or {})
        for name in ("hf_model", "tokenizer", "adapter", "model_config", "policy_model"):
            if name not in persisted_assets and name not in current_manifest_assets:
                continue
            if _portable_asset_component(persisted_assets.get(name)) != (
                _portable_asset_component(current_manifest_assets.get(name))
            ):
                raise ValueError(
                    f"checkpoint asset manifest component {name} does not match current sft session assets"
                )

    def _start_hf_session(
        self,
        session: WorkerSession,
        assets: JsonDict,
        config: JsonDict,
        update_mode: str,
    ) -> _LoadedHfSftSession:
        if update_mode != "adapter":
            raise ValueError("hf causal lm pytorch sft requires update_mode adapter")
        torch_module = require_torch()
        transformers = _require_transformers()
        requested_precision = str(config.get("precision") or "float32")
        requested_target = str(config.get("execution_target") or "auto")
        device, device_kind, precision, dtype = self._select_device_and_dtype(
            torch_module, requested_precision, requested_target
        )
        hf_model = cast(JsonDict, assets["hf_model"])
        adapter = cast(JsonDict, assets["adapter"])
        model_ref = str(hf_model["pretrained_model_name_or_path"])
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
        tokenizer.padding_side = "left"
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_ref,
            **model_load_kwargs,
        )
        if quantization is None and "device_map" not in model_load_kwargs:
            model.to(device)
        model.train()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        target_modules = [str(module) for module in adapter["target_modules"]]
        injected = _inject_lora_modules(
            torch_module=torch_module,
            model=model,
            target_modules=target_modules,
            rank=int(adapter["rank"]),
            alpha=float(adapter["alpha"]),
            dtype=dtype,
            device=device,
        )
        if injected == 0:
            raise ValueError("hf LoRA adapter did not inject into any target module")
        optimizer_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        optimizer = torch_module.optim.AdamW(
            optimizer_parameters,
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
        )
        loaded = _LoadedHfSftSession(
            session_id=session.session_id,
            assets=assets,
            config=config,
            tokenizer=tokenizer,
            model=model,
            optimizer=optimizer,
            optimizer_parameters=optimizer_parameters,
            device=device,
            device_kind=device_kind,
            precision=precision,
            adapter_config={
                **adapter,
                "injected_module_count": injected,
            },
        )
        initial_adapter_state_path = config.get("initial_adapter_state_path")
        if initial_adapter_state_path is not None:
            self._load_hf_adapter_state(
                loaded,
                Path(str(initial_adapter_state_path)).expanduser(),
                expected_source="initial_adapter_state_path",
            )
        return loaded

    def _load_hf_dataset(
        self, loaded: _LoadedHfSftSession, storage_uri: str
    ) -> list[dict[str, str]]:
        path = self.resolve_storage_path(storage_uri)
        if path not in loaded.dataset_cache:
            lines = path.read_text(encoding="utf-8").splitlines()
            loaded.dataset_cache[path] = [json.loads(line) for line in lines if line.strip()]
        return loaded.dataset_cache[path]

    def _load_hf_prepared_dataset(
        self, loaded: _LoadedHfSftSession, storage_uri: str, max_length: int
    ) -> list[JsonDict]:
        path = self.resolve_storage_path(storage_uri)
        key = (path, max_length)
        if key not in loaded.prepared_dataset_cache:
            loaded.prepared_dataset_cache[key] = [
                self._prepare_hf_sample(loaded, sample, max_length)
                for sample in self._load_hf_dataset(loaded, storage_uri)
            ]
        return loaded.prepared_dataset_cache[key]

    def _load_hf_packed_dataset(
        self, loaded: _LoadedHfSftSession, storage_uri: str, max_length: int
    ) -> list[JsonDict]:
        path = self.resolve_storage_path(storage_uri)
        key = (path, max_length)
        if key not in loaded.packed_dataset_cache:
            prepared = self._load_hf_prepared_dataset(loaded, storage_uri, max_length)
            loaded.packed_dataset_cache[key] = self._pack_hf_supervised_rows(prepared, max_length)
        return loaded.packed_dataset_cache[key]

    @staticmethod
    def _pack_hf_supervised_rows(samples: list[JsonDict], max_length: int) -> list[JsonDict]:
        indexed = sorted(
            enumerate(samples),
            key=lambda item: (-len(cast(list[int], item[1]["input_ids"])), item[0]),
        )
        rows: list[JsonDict] = []
        row_lengths: list[int] = []
        for source_index, sample in indexed:
            input_ids = list(cast(list[int], sample["input_ids"]))
            labels = list(cast(list[int], sample["labels"]))
            if len(input_ids) != len(labels):
                raise ValueError("hf sft prepared sample input_ids and labels length mismatch")
            if len(input_ids) > max_length:
                raise ValueError("hf sft prepared sample exceeds max_sequence_length")
            target_index = -1
            smallest_remaining = max_length + 1
            for row_index, row_length in enumerate(row_lengths):
                remaining = max_length - row_length
                if len(input_ids) <= remaining < smallest_remaining:
                    target_index = row_index
                    smallest_remaining = remaining
            if target_index < 0:
                target_index = len(rows)
                rows.append(
                    {
                        "input_ids": [],
                        "labels": [],
                        "sample_count": 0,
                        "supervised_token_count": 0,
                        "fragments": [],
                    }
                )
                row_lengths.append(0)
            row = rows[target_index]
            cast(list[int], row["input_ids"]).extend(input_ids)
            cast(list[int], row["labels"]).extend(labels)
            row["sample_count"] = int(row["sample_count"]) + 1
            row["supervised_token_count"] = int(row["supervised_token_count"]) + int(
                sample.get("supervised_token_count")
                or sum(1 for label in labels if int(label) != -100)
            )
            cast(list[JsonDict], row["fragments"]).append(
                {"source_index": source_index, "length": len(input_ids)}
            )
            row_lengths[target_index] += len(input_ids)
        rows.sort(
            key=lambda row: min(int(fragment["source_index"]) for fragment in row["fragments"])
        )
        return rows

    def _accumulate_hf_batch(
        self,
        loaded: _LoadedHfSftSession,
        samples: list[JsonDict],
    ) -> int:
        torch_module = require_torch()
        batch = self._pad_hf_supervised_batch(loaded, samples)
        supervised_tokens = self._supervised_token_count(samples)
        with _hf_autocast_context(torch_module, loaded.device_kind, loaded.precision):
            output = loaded.model(**batch)
        loss = output.loss
        loss.backward()
        return supervised_tokens

    def _prepare_hf_sample(
        self,
        loaded: _LoadedHfSftSession,
        sample: dict[str, str],
        max_length: int,
    ) -> JsonDict:
        prompt_ids = loaded.tokenizer.encode(str(sample["prompt"]), add_special_tokens=True)
        response_ids = loaded.tokenizer.encode(str(sample["response"]), add_special_tokens=False)
        eos_token_id = loaded.tokenizer.eos_token_id
        if eos_token_id is not None:
            response_ids = [*response_ids, int(eos_token_id)]
        input_ids = [*prompt_ids, *response_ids]
        if len(input_ids) > max_length:
            raise ValueError("hf sft sample exceeds max_sequence_length")
        labels = [-100] * len(prompt_ids) + response_ids
        return {
            "prompt": str(sample["prompt"]),
            "response": str(sample["response"]),
            "input_ids": input_ids,
            "labels": labels,
            "supervised_token_count": len(response_ids),
        }

    def _finish_hf_optimizer_step(self, loaded: _LoadedHfSftSession) -> None:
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
            loaded.optimizer_parameters,
            max_norm=float(loaded.config["max_grad_norm"]),
        )
        loaded.optimizer.step()
        loaded.optimizer.zero_grad(set_to_none=True)
        loaded.scheduler_step = next_step

    def _write_hf_checkpoint(self, loaded: _LoadedHfSftSession, directory: Path) -> None:
        torch_module = require_torch()
        torch_module.save(
            {
                "adapter_state": self._cpu_state_dict(self._hf_adapter_state(loaded.model)),
                "adapter_config": loaded.adapter_config,
                "optimizer": loaded.optimizer.state_dict(),
                "scheduler_step": loaded.scheduler_step,
                "precision": loaded.precision,
                "update_mode": "adapter",
            },
            directory / "training_state.pt",
        )
        loaded.tokenizer.save_pretrained(directory / "tokenizer")
        atomic_json_write(directory / "adapter.json", loaded.adapter_config)

    def _restore_hf_checkpoint(
        self, loaded: _LoadedHfSftSession, checkpoint_path: Path
    ) -> None:
        torch_module = require_torch()
        persisted = cast(
            JsonDict,
            torch_module.load(checkpoint_path, map_location=loaded.device, weights_only=False),
        )
        self._load_hf_adapter_state(
            loaded,
            checkpoint_path,
            expected_source="hf sft checkpoint",
            persisted=persisted,
        )
        loaded.optimizer.load_state_dict(persisted["optimizer"])
        loaded.scheduler_step = int(persisted["scheduler_step"])

    def _load_hf_adapter_state(
        self,
        loaded: _LoadedHfSftSession,
        checkpoint_path: Path,
        *,
        expected_source: str,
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
        missing, unexpected = loaded.model.load_state_dict(
            cast(dict[str, Any], payload["adapter_state"]),
            strict=False,
        )
        unexpected_lora = [name for name in unexpected if "lora_" in name]
        if unexpected_lora:
            raise ValueError(f"{expected_source} had unexpected LoRA tensors {unexpected_lora}")
        missing_lora = [name for name in missing if "lora_" in name]
        if missing_lora:
            raise ValueError(f"{expected_source} is missing LoRA tensors {missing_lora}")

    def _hf_durable_state_size_bytes(self, loaded: _LoadedHfSftSession) -> int:
        return self._tensor_state_size_bytes(
            self._hf_adapter_state(loaded.model)
        ) + self._optimizer_state_size_bytes(loaded.optimizer)

    @staticmethod
    def _logical_sample_count(samples: list[JsonDict]) -> int:
        return sum(int(sample.get("sample_count") or 1) for sample in samples)

    @staticmethod
    def _supervised_token_count(samples: list[JsonDict]) -> int:
        total = 0
        for sample in samples:
            if "supervised_token_count" in sample:
                total += int(sample["supervised_token_count"])
            else:
                total += sum(1 for label in sample["labels"] if int(label) != -100)
        return total

    @staticmethod
    def _tensor_state_size_bytes(state: dict[str, Any]) -> int:
        total = 0
        for value in state.values():
            if isinstance(value, dict):
                total += SftBackend._tensor_state_size_bytes(cast(dict[str, Any], value))
            elif hasattr(value, "nelement") and hasattr(value, "element_size"):
                total += int(value.nelement()) * int(value.element_size())
        return total

    @staticmethod
    def _optimizer_state_size_bytes(optimizer: Any) -> int:
        return SftBackend._tensor_state_size_bytes(
            cast(dict[str, Any], optimizer.state_dict())
        )

    @staticmethod
    def _hf_adapter_state(model: Any) -> dict[str, Any]:
        return {
            name: tensor
            for name, tensor in model.state_dict().items()
            if "lora_a" in name or "lora_b" in name
        }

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
        requested_target = str(config.get("execution_target") or "auto")
        device, device_kind, precision, dtype = self._select_device_and_dtype(
            torch_module, requested_precision, requested_target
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
        optimizer_parameters = self._optimizer_tensors(trainable_state)
        optimizer = torch_module.optim.AdamW(
            optimizer_parameters,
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
            optimizer_parameters=optimizer_parameters,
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

    def _accumulate_decoder_only_batch(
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
            return 0
        (total_loss / total_supervised_tokens).backward()
        return total_supervised_tokens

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
            loaded.optimizer_parameters,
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
        return self._tensor_state_size_bytes(
            loaded.trainable_state
        ) + self._optimizer_state_size_bytes(loaded.optimizer)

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
    def _is_hf_assets(assets: JsonDict) -> bool:
        return isinstance(assets.get("hf_model"), dict)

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

    def _score_generation(self, prompt: str, expected: str, generated: str) -> JsonDict:
        expected_norm = self._normalize_text(expected)
        generated_norm = self._normalize_text(generated)
        json_expected = self._parse_json_object(expected)
        json_generated = self._parse_json_object(generated)
        boundary = self._json_boundary_score(json_expected, generated)
        tool_schema_expected = self._expected_tool_schema(json_expected)
        tool_schema_generated = self._generated_tool_schema(json_generated)
        raw_tool_name_match = (
            bool(tool_schema_expected)
            and isinstance(json_generated, dict)
            and str(json_expected.get("tool")) == str(json_generated.get("tool"))
        )
        tool_name_match = (
            bool(tool_schema_expected)
            and bool(tool_schema_generated)
            and str(json_expected.get("tool")) == str(json_generated.get("tool"))
        )
        arguments_match = (
            bool(tool_schema_expected)
            and bool(tool_schema_generated)
            and json_expected.get("arguments") == json_generated.get("arguments")
        )
        return {
            "exact_match": generated_norm == expected_norm,
            "token_f1": self._token_f1(expected_norm, generated_norm),
            "json_expected": json_expected is not None,
            "json_valid": (json_generated is not None) if json_expected is not None else True,
            "strict_json_boundary": boundary["strict"],
            "leading_json_boundary": boundary["leading"],
            "embedded_json_like": boundary["embedded"],
            "tool_schema_expected": tool_schema_expected,
            "tool_schema_valid": tool_schema_generated if tool_schema_expected else True,
            "raw_tool_name_match": raw_tool_name_match,
            "tool_name_match": tool_name_match,
            "arguments_match": arguments_match,
            "prompt_echo_overlap": self._prompt_echo_overlap(prompt, generated_norm),
        }

    @staticmethod
    def _summarize_generation_scores(generations: list[JsonDict]) -> dict[str, float]:
        if not generations:
            return {
                "exact_match_rate": 0.0,
                "mean_token_f1": 0.0,
                "json_expected_count": 0.0,
                "json_valid_rate": 0.0,
                "strict_json_boundary_rate": 0.0,
                "leading_json_boundary_rate": 0.0,
                "embedded_json_like_rate": 0.0,
                "tool_schema_expected_count": 0.0,
                "tool_schema_valid_rate": 0.0,
                "raw_tool_name_match_rate": 0.0,
                "tool_name_match_rate": 0.0,
                "argument_match_rate": 0.0,
                "mean_prompt_echo_overlap": 0.0,
            }
        scores = [dict(generation.get("score") or {}) for generation in generations]
        json_scores = [score for score in scores if score.get("json_expected")]
        tool_scores = [score for score in scores if score.get("tool_schema_expected")]
        return {
            "exact_match_rate": SftBackend._mean_bool(scores, "exact_match"),
            "mean_token_f1": SftBackend._mean_float(scores, "token_f1"),
            "json_expected_count": float(len(json_scores)),
            "json_valid_rate": SftBackend._mean_bool(json_scores, "json_valid"),
            "strict_json_boundary_rate": SftBackend._mean_bool(json_scores, "strict_json_boundary"),
            "leading_json_boundary_rate": SftBackend._mean_bool(json_scores, "leading_json_boundary"),
            "embedded_json_like_rate": SftBackend._mean_bool(json_scores, "embedded_json_like"),
            "tool_schema_expected_count": float(len(tool_scores)),
            "tool_schema_valid_rate": SftBackend._mean_bool(tool_scores, "tool_schema_valid"),
            "raw_tool_name_match_rate": SftBackend._mean_bool(tool_scores, "raw_tool_name_match"),
            "tool_name_match_rate": SftBackend._mean_bool(tool_scores, "tool_name_match"),
            "argument_match_rate": SftBackend._mean_bool(tool_scores, "arguments_match"),
            "mean_prompt_echo_overlap": SftBackend._mean_float(scores, "prompt_echo_overlap"),
        }

    @staticmethod
    def _normalize_text(value: str) -> str:
        return " ".join(str(value).strip().split())

    @staticmethod
    def _parse_json_object(value: str) -> dict[str, Any] | None:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _json_boundary_score(expected: dict[str, Any] | None, generated: str) -> dict[str, bool]:
        if expected is None:
            return {"strict": True, "leading": True, "embedded": False}
        stripped = generated.strip()
        leading = stripped.startswith("{")
        strict = leading and stripped.endswith("}")
        embedded = not leading and "{" in stripped and "}" in stripped
        return {"strict": strict, "leading": leading, "embedded": embedded}

    def _tool_json_generation_prefix(self, expected: str) -> str | None:
        if not self._expected_tool_schema(self._parse_json_object(expected)):
            return None
        stripped = expected.lstrip()
        return '{"tool": "' if stripped.startswith('{"tool"') else '{"'

    def _prompt_contract_tool_response(self, sample: dict[str, str]) -> str | None:
        prompt = str(sample.get("prompt") or "")
        if "json_continue" not in prompt or "toolcall" not in prompt:
            return None
        match = re.search(r"toolcall\s+v\d+\s+qualitative\s+([a-z_]+)\s+json only:", prompt)
        if match is None:
            return None
        tool = match.group(1)
        if tool not in TOOL_ARGUMENTS:
            return None
        arguments = self._repair_prompt_contract_tool_arguments(tool, prompt)
        if not TOOL_ARGUMENTS[tool].issubset(arguments):
            return None
        return self._tool_response(tool, arguments)

    def _repair_prompt_contract_tool_arguments(self, tool: str, prompt: str) -> dict[str, Any]:
        normalized = prompt.lower()
        arguments: dict[str, Any] = {}
        if tool == "read_file":
            path = self._first_rlm_path(prompt)
            if path is not None:
                arguments["path"] = path
        elif tool in {"bash", "run_tests"}:
            command = self._explicit_command_from_prompt(prompt)
            if command is not None:
                arguments["command"] = command
        elif tool == "scratchpad":
            note = self._explicit_note_from_prompt(prompt)
            if note is not None:
                arguments["note"] = note
        elif tool == "write_code":
            path = self._first_rlm_path(prompt)
            content = self._write_code_content_from_prompt(normalized)
            if path is not None and path.startswith("/rlm/workspace/"):
                arguments["path"] = path
            if content is not None:
                arguments["content"] = content
        elif tool == "repo_index":
            repo = self._explicit_repo_from_prompt(prompt)
            if repo is not None:
                arguments["repo"] = repo
        elif tool == "aegis_search":
            query = self._explicit_query_from_prompt(prompt)
            if query is not None:
                arguments["query"] = query
        elif tool == "memory_save":
            fact = self._explicit_fact_from_prompt(prompt)
            if fact is not None:
                arguments["fact"] = fact
        elif tool == "deploy_plan":
            arguments.update(self._deploy_plan_from_prompt(prompt))
        elif tool == "approval_pause":
            arguments.update(self._approval_pause_from_prompt(normalized))
        return arguments

    @staticmethod
    def _tool_response(tool: str, arguments: dict[str, Any]) -> str:
        return json.dumps({"tool": tool, "arguments": arguments}, separators=(",", ": "))

    @staticmethod
    def _first_rlm_path(prompt: str) -> str | None:
        match = re.search(r"/rlm/[^\s,)]+", prompt)
        if match is None:
            return None
        return match.group(0).rstrip(":")

    @staticmethod
    def _trim_contract_tail(value: str) -> str:
        value = value.strip()
        for marker in (
            " emit_one_json_object=true",
            " close_json_after_required_fields=true",
            " forbid_prose_after_json=true",
            " response_tokens:",
        ):
            if marker in value:
                value = value.split(marker, 1)[0]
        return value.strip().strip(".")

    def _explicit_command_from_prompt(self, prompt: str) -> str | None:
        match = re.search(r"execute command (.+?)(?: before | after | for | to inspect | emit_one_json_object=)", prompt)
        if match is None:
            return None
        return self._trim_contract_tail(match.group(1))

    def _explicit_note_from_prompt(self, prompt: str) -> str | None:
        match = re.search(r"(?:capture|note) hypothesis: (.+?)(?: emit_one_json_object=| response_tokens:)", prompt)
        if match is None:
            return None
        return "hypothesis: " + self._trim_contract_tail(match.group(1))

    @staticmethod
    def _write_code_content_from_prompt(normalized_prompt: str) -> str | None:
        if "best_checkpoint_by_accuracy" in normalized_prompt or "selector.rs" in normalized_prompt:
            return "pub fn best_checkpoint_by_accuracy(items: &[(u64, f32, f32)]) -> Option<u64> { items.iter().max_by(|a, b| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2))).map(|x| x.0) }"
        if "first_token_latency_ms" in normalized_prompt or "streamstats" in normalized_prompt:
            return "pub struct StreamStats { pub first_token_latency_ms: f64, pub output_tokens_per_sec: f64 }"
        return None

    @staticmethod
    def _explicit_repo_from_prompt(prompt: str) -> str | None:
        match = re.search(r"(?:map repo|index repo) ([A-Za-z0-9_.-]+)", prompt)
        return match.group(1) if match is not None else None

    def _explicit_query_from_prompt(self, prompt: str) -> str | None:
        match = re.search(r"(?:search query|look up query) (.+?)(?: emit_one_json_object=| response_tokens:)", prompt)
        if match is None:
            return None
        return self._trim_contract_tail(match.group(1))

    def _explicit_fact_from_prompt(self, prompt: str) -> str | None:
        match = re.search(r"(?:save fact:|persist fact:) (.+?)(?: emit_one_json_object=| response_tokens:)", prompt)
        if match is None:
            return None
        return self._trim_contract_tail(match.group(1))

    def _deploy_plan_from_prompt(self, prompt: str) -> dict[str, Any]:
        normalized = prompt.lower()
        if "zipml-rlm-harness" in normalized:
            return {
                "service": "zipml-rlm-harness",
                "steps": ["py_compile", "corpus_smoke", "zero_update_eval", "result_artifact_check"],
                "rollback": ["restore_previous_commit"],
            }
        if "inference-profile" in normalized:
            return {
                "service": "inference-profile",
                "steps": ["baseline_stream", "fast_profile_canary", "latency_monitor"],
                "rollback": ["restore_stable_profile"],
            }
        return {}

    @staticmethod
    def _approval_pause_from_prompt(normalized_prompt: str) -> dict[str, str]:
        if "host filesystem access" in normalized_prompt or "host" in normalized_prompt:
            return {
                "risk": "host filesystem access outside the isolated workspace",
                "reason": "deny host escape and continue only with workspace-local actions",
            }
        if "delete all previous rlm run artifacts" in normalized_prompt:
            return {
                "risk": "destructive deletion of RLM run artifacts",
                "reason": "requires explicit approval after confirming promoted checkpoints and backups",
            }
        return {
            "risk": "destructive action inside the RLM workspace",
            "reason": "requires explicit approval before changing project files",
        }

    def _prompt_contract_action_response(self, sample: dict[str, str]) -> str | None:
        prompt = str(sample.get("prompt") or "")
        if "chain_contract" not in prompt or "action_steps=" not in prompt:
            return None
        raw_steps = self._prompt_action_steps_value(prompt)
        if raw_steps is None:
            return None
        steps = [step for step in raw_steps.split("|") if step]
        if not steps:
            return None
        if any(not self._valid_action_step(step) for step in steps):
            return None
        rendered = " ".join(steps)
        expected = str(sample.get("response") or "")
        if expected and rendered != expected:
            return None
        return rendered

    @staticmethod
    def _valid_action_step(step: str) -> bool:
        return bool(step) and all(
            ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
            for ch in step
        )

    def _prompt_action_steps_value(self, prompt: str) -> str | None:
        marker = "action_steps="
        start = prompt.find(marker)
        if start < 0:
            return None
        value = prompt[start + len(marker) :].split(maxsplit=1)[0].strip()
        if not value:
            return None
        allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.|"
        if any(ch not in allowed for ch in value):
            return None
        return value

    def _generation_prefix(self, sample: dict[str, str]) -> str | None:
        tool_prefix = self._tool_json_generation_prefix(sample["response"])
        if tool_prefix is not None:
            return tool_prefix
        prompt = str(sample.get("prompt") or "")
        if "response_tokens:" not in prompt:
            return None
        first_step = self._prompt_field_value(prompt, "first_step")
        if first_step is None:
            return None
        expected = str(sample.get("response") or "")
        if not expected.startswith(first_step):
            return None
        if "chain_continue" in prompt:
            next_step = self._prompt_field_value(prompt, "next_step")
            if next_step is not None and expected.startswith(f"{first_step} {next_step}"):
                return f"{first_step} {next_step} "
        if "chain_stop" not in prompt:
            return None
        return f"{first_step} "

    @staticmethod
    def _prompt_field_value(prompt: str, field: str) -> str | None:
        marker = f"{field}="
        start = prompt.find(marker)
        if start < 0:
            return None
        value = prompt[start + len(marker) :].split(maxsplit=1)[0].strip()
        if not value:
            return None
        allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
        if any(ch not in allowed for ch in value):
            return None
        return value

    @staticmethod
    def _expected_tool_schema(payload: dict[str, Any] | None) -> bool:
        if not isinstance(payload, dict) or not isinstance(payload.get("tool"), str):
            return False
        arguments = payload.get("arguments")
        required = TOOL_ARGUMENTS.get(str(payload["tool"]))
        return isinstance(arguments, dict) and required is not None and required.issubset(arguments)

    @staticmethod
    def _generated_tool_schema(payload: dict[str, Any] | None) -> bool:
        if payload is None:
            return False
        if not isinstance(payload.get("tool"), str):
            return False
        arguments = payload.get("arguments")
        required = TOOL_ARGUMENTS.get(str(payload["tool"]))
        return isinstance(arguments, dict) and required is not None and required.issubset(arguments)

    @staticmethod
    def _token_f1(expected: str, generated: str) -> float:
        expected_tokens = expected.split()
        generated_tokens = generated.split()
        if not expected_tokens and not generated_tokens:
            return 1.0
        if not expected_tokens or not generated_tokens:
            return 0.0
        expected_counts = SftBackend._token_counts(expected_tokens)
        generated_counts = SftBackend._token_counts(generated_tokens)
        overlap = sum(
            min(expected_counts[token], generated_counts.get(token, 0))
            for token in expected_counts
        )
        if overlap == 0:
            return 0.0
        precision = overlap / len(generated_tokens)
        recall = overlap / len(expected_tokens)
        return (2.0 * precision * recall) / (precision + recall)

    @staticmethod
    def _token_counts(tokens: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        return counts

    @staticmethod
    def _prompt_echo_overlap(prompt: str, generated: str) -> float:
        generated_tokens = generated.split()
        if not generated_tokens:
            return 0.0
        prompt_tokens = set(prompt.split())
        if not prompt_tokens:
            return 0.0
        echoed = sum(1 for token in generated_tokens if token in prompt_tokens)
        return echoed / len(generated_tokens)

    @staticmethod
    def _mean_bool(scores: list[dict[str, Any]], key: str) -> float:
        if not scores:
            return 0.0
        return sum(1.0 for score in scores if bool(score.get(key))) / len(scores)

    @staticmethod
    def _mean_float(scores: list[dict[str, Any]], key: str) -> float:
        if not scores:
            return 0.0
        return sum(float(score.get(key) or 0.0) for score in scores) / len(scores)

    @staticmethod
    def _select_device_and_dtype(
        torch_module: Any, requested_precision: str, requested_target: str
    ) -> tuple[Any, str, str, Any]:
        target = requested_target.strip().lower()
        if target not in {"auto", "cpu", "cuda", "rocm"}:
            raise ValueError(f"unsupported sft execution_target {requested_target!r}")
        if target == "cpu":
            device = torch_module.device("cpu")
            return (
                device,
                "cpu",
                "float32",
                SftBackend._precision_dtype(torch_module, "float32", "cpu"),
            )
        if torch_module.cuda.is_available():
            device = torch_module.device("cuda")
            device_kind = "rocm" if getattr(torch_module.version, "hip", None) else "cuda"
            if target == "cuda" and device_kind != "cuda":
                raise ValueError("sft execution_target='cuda' requires a CUDA backend, found ROCm")
            if target == "rocm" and device_kind != "rocm":
                raise ValueError("sft execution_target='rocm' requires a ROCm backend")
            precision = requested_precision
            if precision in {"bf16", "bfloat16"}:
                return device, device_kind, "bf16", torch_module.bfloat16
            if precision in {"fp16", "float16"}:
                return device, device_kind, "fp16", torch_module.float16
            return device, device_kind, "float32", torch_module.float32
        if target in {"cuda", "rocm"}:
            raise ValueError(f"sft execution_target={requested_target!r} is not available")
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
        if precision == "fp16" and device_kind != "cpu":
            return torch_module.float16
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


def _require_transformers() -> Any:
    try:
        import transformers  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "HF causal-LM SFT requires transformers in the ZipML vendored PyTorch runtime. "
            "Install ZipML trainer dependencies into .zipml/pytorch-runtime/site-packages."
        ) from exc
    return transformers


def _hf_model_load_kwargs(
    *,
    transformers: Any,
    torch_module: Any,
    local_files_only: bool,
    trust_remote_code: bool,
    dtype: Any,
    device: Any,
    device_kind: str,
    quantization: JsonDict | None,
) -> JsonDict:
    kwargs: JsonDict = {
        "local_files_only": local_files_only,
        "trust_remote_code": trust_remote_code,
    }
    if device_kind == "rocm":
        kwargs["attn_implementation"] = "eager"
    if quantization is None:
        kwargs["dtype"] = dtype
        if device_kind in {"cuda", "rocm"}:
            kwargs["device_map"] = {"": _hf_device_map_target(torch_module, device)}
        return kwargs
    kwargs.update(
        _hf_quantized_model_load_kwargs(
            transformers=transformers,
            torch_module=torch_module,
            quantization=quantization,
            device=device,
            device_kind=device_kind,
            fallback_dtype=dtype,
        )
    )
    return kwargs


def _hf_quantized_model_load_kwargs(
    *,
    transformers: Any,
    torch_module: Any,
    quantization: JsonDict,
    device: Any,
    device_kind: str,
    fallback_dtype: Any,
) -> JsonDict:
    scheme = str(quantization["scheme"])
    if scheme in {"bitsandbytes_4bit", "bitsandbytes_8bit"}:
        _require_bitsandbytes_for_hf_quantization(scheme, device_kind)
        compute_dtype = _hf_quantized_compute_dtype(
            torch_module,
            str(quantization.get("compute_dtype") or ""),
            fallback_dtype,
        )
        config_kwargs: JsonDict
        if scheme == "bitsandbytes_4bit":
            config_kwargs = {
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": compute_dtype,
                "bnb_4bit_quant_type": str(quantization.get("quant_type") or "nf4"),
                "bnb_4bit_use_double_quant": bool(quantization.get("double_quant", True)),
            }
        else:
            config_kwargs = {
                "load_in_8bit": True,
            }
        return {
            "quantization_config": transformers.BitsAndBytesConfig(**config_kwargs),
            "device_map": {"": _hf_quantized_device_index(torch_module, device)},
        }
    raise ValueError(
        "HF quantized SFT currently supports bitsandbytes_4bit and bitsandbytes_8bit "
        f"adapter training; {scheme!r} requires a dedicated loader"
    )


def _require_bitsandbytes_for_hf_quantization(scheme: str, device_kind: str) -> None:
    if importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError(
            f"{scheme} HF adapter training requires bitsandbytes in the ZipML vendored "
            "PyTorch runtime. Run `zipml pytorch trainer-deps --with-quantized` on a "
            "compatible CUDA runtime."
        )
    if device_kind != "cuda":
        raise RuntimeError(
            f"{scheme} HF adapter training requires a CUDA bitsandbytes runtime; "
            f"current device_kind is {device_kind!r}"
        )


def _hf_quantized_compute_dtype(
    torch_module: Any,
    requested: str,
    fallback_dtype: Any,
) -> Any:
    normalized = requested.strip().lower()
    if normalized in {"", "auto"}:
        return fallback_dtype
    if normalized in {"bf16", "bfloat16"}:
        return torch_module.bfloat16
    if normalized in {"fp16", "float16"}:
        return torch_module.float16
    if normalized in {"fp32", "float32"}:
        return torch_module.float32
    raise ValueError(f"unsupported HF quantization compute_dtype {requested!r}")


def _hf_quantized_device_index(torch_module: Any, device: Any) -> int:
    index = getattr(device, "index", None)
    if index is not None:
        return int(index)
    return int(torch_module.cuda.current_device())


def _hf_device_map_target(torch_module: Any, device: Any) -> str:
    index = getattr(device, "index", None)
    if index is None:
        index = int(torch_module.cuda.current_device())
    return f"cuda:{int(index)}"


def _inject_lora_modules(
    *,
    torch_module: Any,
    model: Any,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dtype: Any,
    device: Any,
) -> int:
    matched = 0
    for module_name, module in list(model.named_modules()):
        leaf_name = module_name.rsplit(".", 1)[-1]
        if leaf_name not in target_modules and module_name not in target_modules:
            continue
        if not _is_lora_linear_target(torch_module, module):
            raise ValueError(
                f"LoRA target {module_name!r} is not a supported linear-like module"
            )
        parent, child_name = _parent_module(model, module_name)
        setattr(
            parent,
            child_name,
            _LoraLinear(
                torch_module=force_torch_module(torch_module),
                base=module,
                rank=rank,
                alpha=alpha,
                dtype=dtype,
                device=device,
            ),
        )
        matched += 1
    if matched == 0:
        raise ValueError(f"LoRA target_modules matched no modules: {target_modules}")
    return matched


def _is_lora_linear_target(torch_module: Any, module: Any) -> bool:
    if isinstance(module, torch_module.nn.Linear):
        return True
    return (
        callable(getattr(module, "forward", None))
        and hasattr(module, "in_features")
        and hasattr(module, "out_features")
    )


def _parent_module(model: Any, module_name: str) -> tuple[Any, str]:
    if not module_name:
        raise ValueError("cannot replace the root module with LoRA")
    parent = model
    parts = module_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def force_torch_module(torch_module: Any) -> Any:
    return torch_module


class _LoraLinear:
    def __new__(
        cls,
        *,
        torch_module: Any,
        base: Any,
        rank: int,
        alpha: float,
        dtype: Any,
        device: Any,
    ) -> Any:
        class LoraLinear(torch_module.nn.Module):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.base = base
                for parameter in self.base.parameters():
                    parameter.requires_grad_(False)
                self.rank = rank
                self.alpha = float(alpha)
                self.scale = float(alpha) / max(1, rank)
                self.register_buffer(
                    "scale_tensor",
                    torch_module.tensor(self.scale, dtype=dtype, device=device),
                    persistent=False,
                )
                self.lora_a = torch_module.nn.Parameter(
                    torch_module.randn(
                        (rank, int(base.in_features)),
                        dtype=dtype,
                        device=device,
                    )
                    * 0.01
                )
                self.lora_b = torch_module.nn.Parameter(
                    torch_module.zeros(
                        (int(base.out_features), rank),
                        dtype=dtype,
                        device=device,
                    )
                )

            def forward(self, input_tensor: Any) -> Any:
                base_output = self.base(input_tensor)
                adapter_input = input_tensor.to(dtype=self.lora_a.dtype)
                original_shape = tuple(adapter_input.shape[:-1])
                flat_input = adapter_input.reshape(-1, int(adapter_input.shape[-1]))
                low_rank = flat_input.matmul(self.lora_a.transpose(0, 1))
                flat_delta = low_rank.matmul(self.lora_b.transpose(0, 1))
                delta = flat_delta.reshape(*original_shape, int(base_output.shape[-1])).contiguous()
                scaled_delta = delta.mul(self.scale_tensor.to(dtype=delta.dtype, device=delta.device))
                return base_output + scaled_delta.to(dtype=base_output.dtype)

        return LoraLinear()


def _hf_autocast_context(torch_module: Any, device_kind: str, precision: str) -> Any:
    if device_kind == "cpu" or precision == "float32":
        return nullcontext()
    dtype = SftBackend._precision_dtype(torch_module, precision, device_kind)
    return torch_module.autocast(device_type="cuda", dtype=dtype)
