from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

from .common import optional_env, required_env

JsonDict: TypeAlias = dict[str, Any]
TensorizeFn: TypeAlias = Callable[[Any], Any]
TrainerWorkerKind: TypeAlias = Literal["sft", "preference", "rl", "rollout"]


def _empty_json_dict() -> JsonDict:
    return {}


def _empty_dataset_cache() -> dict[Path, list[dict[str, str]]]:
    return {}


def _empty_checkpoint_registry() -> dict[str, JsonDict]:
    return {}


def _empty_string_list() -> list[str]:
    return []


def _empty_json_dict_list() -> list[JsonDict]:
    return []


def _default_rollout_memory_regions() -> JsonDict:
    return {
        "kv_cache": {"resident": False, "bytes_reserved": None},
        "weights": {"resident": False, "bytes_reserved": None},
        "activations": {"resident": False, "bytes_reserved": None},
        "routing_cache": {"resident": False, "bytes_reserved": None},
    }


def _default_rollout_scheduler() -> JsonDict:
    return {
        "max_batch_size": 4,
        "max_concurrent_batches": 1,
        "decode_step_token_budget": 32,
        "overlap_factor_micros": 0,
    }


def _default_rollout_asset_validation() -> JsonDict:
    return {
        "validated": False,
        "manifest_identity": None,
        "failure_mode": "asset_manifest_missing",
    }


def _default_rollout_execution_surface() -> JsonDict:
    return {
        "mode": "unknown",
        "synthetic": True,
        "device_kind": None,
        "device_id": None,
        "precision": None,
        "active_weight_version_label": None,
        "failure_mode": None,
        "asset_validation": _default_rollout_asset_validation(),
    }


def _default_rollout_asset_inventory() -> JsonDict:
    return {}


@dataclass(slots=True)
class WorkerPaths:
    home: Path
    control_dir: Path
    requests_dir: Path
    responses_dir: Path
    heartbeat_path: Path
    health_path: Path
    metrics_path: Path
    terminal_state_path: Path
    checkpoints_dir: Path

    @classmethod
    def from_env(cls) -> WorkerPaths:
        return cls(
            home=Path(required_env("ZIPML_HOME")),
            control_dir=Path(required_env("ZIPML_WORKER_CONTROL_DIR")),
            requests_dir=Path(required_env("ZIPML_WORKER_REQUESTS_DIR")),
            responses_dir=Path(required_env("ZIPML_WORKER_RESPONSES_DIR")),
            heartbeat_path=Path(required_env("ZIPML_WORKER_HEARTBEAT_PATH")),
            health_path=Path(required_env("ZIPML_WORKER_HEALTH_PATH")),
            metrics_path=Path(required_env("ZIPML_WORKER_METRICS_PATH")),
            terminal_state_path=Path(required_env("ZIPML_WORKER_TERMINAL_STATE_PATH")),
            checkpoints_dir=Path(required_env("ZIPML_WORKER_CHECKPOINTS_DIR")),
        )

    def ensure(self) -> None:
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.responses_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    @property
    def rollout_state_path(self) -> Path:
        return self.control_dir / "rollout-state.json"


@dataclass(slots=True)
class WorkerSession:
    session_id: str
    runtime_family: str
    model_ref: str | None = None
    checkpoint_path: str | None = None
    optimizer_step: int = 0
    processed_items: int = 0
    started_at: str | None = None
    metadata: JsonDict = field(default_factory=_empty_json_dict)

    def to_json(self) -> JsonDict:
        return {
            "session_id": self.session_id,
            "runtime_family": self.runtime_family,
            "model_ref": self.model_ref,
            "checkpoint_path": self.checkpoint_path,
            "optimizer_step": self.optimizer_step,
            "processed_items": self.processed_items,
            "started_at": self.started_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_json(cls, payload: JsonDict) -> WorkerSession:
        return cls(
            session_id=str(payload["session_id"]),
            runtime_family=str(payload["runtime_family"]),
            model_ref=(
                None if payload.get("model_ref") is None else str(payload["model_ref"])
            ),
            checkpoint_path=(
                None
                if payload.get("checkpoint_path") is None
                else str(payload["checkpoint_path"])
            ),
            optimizer_step=int(payload.get("optimizer_step", 0)),
            processed_items=int(payload.get("processed_items", 0)),
            started_at=(
                None if payload.get("started_at") is None else str(payload["started_at"])
            ),
            metadata=dict(payload.get("metadata") or {}),
        )


@dataclass(slots=True)
class TrainingAssignmentBootstrap:
    worker_id: str
    job: JsonDict
    lease: JsonDict
    artifact_root: Path
    startup_request: JsonDict | None = None

    @classmethod
    def from_env(cls) -> TrainingAssignmentBootstrap | None:
        path = optional_env("ZIPML_TRAINER_BOOTSTRAP_PATH")
        if path is None:
            return None
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            worker_id=str(payload["worker_id"]),
            job=dict(payload["job"]),
            lease=dict(payload["lease"]),
            artifact_root=Path(payload["artifact_root"]),
            startup_request=(
                dict(payload["startup_request"])
                if payload.get("startup_request") is not None
                else None
            ),
        )


@dataclass(slots=True)
class WorkerRpcRequest:
    request_id: str
    protocol: str
    runtime_generation: str
    method: str
    session_id: str | None
    payload: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> WorkerRpcRequest:
        return cls(
            request_id=str(payload["request_id"]),
            protocol=str(payload["protocol"]),
            runtime_generation=str(payload["runtime_generation"]),
            method=str(payload["method"]),
            session_id=(
                None
                if payload.get("session_id") is None
                else str(payload["session_id"])
            ),
            payload=dict(payload.get("payload") or {}),
        )


@dataclass(slots=True)
class WorkerRpcError:
    code: str
    message: str
    retriable: bool

    def to_json(self) -> JsonDict:
        return {
            "code": self.code,
            "message": self.message,
            "retriable": self.retriable,
        }


@dataclass(slots=True)
class WorkerRpcResponse:
    request_id: str
    protocol: str
    runtime_generation: str
    worker_version: str
    success: bool
    payload: JsonDict | None
    error: WorkerRpcError | None

    def to_json(self) -> JsonDict:
        return {
            "request_id": self.request_id,
            "protocol": self.protocol,
            "runtime_generation": self.runtime_generation,
            "worker_version": self.worker_version,
            "success": self.success,
            "payload": self.payload,
            "error": None if self.error is None else self.error.to_json(),
        }


@dataclass(slots=True)
class TrainerWorkerEnvelope:
    trainer_kind: TrainerWorkerKind
    body: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> TrainerWorkerEnvelope:
        trainer_kind = str(payload.get("trainer_kind") or "").strip()
        if trainer_kind not in {"sft", "preference", "rl", "rollout"}:
            raise ValueError(f"unsupported trainer_kind {trainer_kind!r}")
        body = dict(payload)
        body.pop("trainer_kind", None)
        return cls(trainer_kind=cast(TrainerWorkerKind, trainer_kind), body=body)

    def require_kind(self, expected: TrainerWorkerKind) -> JsonDict:
        if self.trainer_kind != expected:
            raise ValueError(
                f"request requires trainer_kind={expected}, got {self.trainer_kind}"
            )
        return self.body


@dataclass(slots=True)
class SftStartSessionPayload:
    request: JsonDict
    assets: JsonDict
    config: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> SftStartSessionPayload:
        return cls(
            request=dict(payload["request"]),
            assets=dict(payload["assets"]),
            config=dict(payload["config"]),
        )


@dataclass(slots=True)
class SftRestoreCheckpointPayload:
    checkpoint: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> SftRestoreCheckpointPayload:
        return cls(checkpoint=dict(payload["checkpoint"]))


@dataclass(slots=True)
class SftRunWindowPayload:
    window_id: str
    dataset_shard_id: str
    storage_uri: str
    start_sample: int
    optimizer_steps: int
    micro_batch_size: int
    gradient_accumulation_steps: int

    @classmethod
    def from_json(cls, payload: JsonDict) -> SftRunWindowPayload:
        window = dict(payload["window"])
        return cls(
            window_id=str(window["window_id"]),
            dataset_shard_id=str(window["dataset_shard_id"]),
            storage_uri=str(window["storage_uri"]),
            start_sample=int(window.get("start_sample", 0)),
            optimizer_steps=int(window["optimizer_steps"]),
            micro_batch_size=int(window["micro_batch_size"]),
            gradient_accumulation_steps=int(window.get("gradient_accumulation_steps", 1)),
        )


@dataclass(slots=True)
class SftEvaluateWindowPayload:
    dataset_shard_id: str
    storage_uri: str
    max_sequence_length: int
    max_generation_tokens: int
    generation_prompt_tokens: int
    scoring_batch_size: int
    generation_batch_size: int

    @classmethod
    def from_json(cls, payload: JsonDict) -> SftEvaluateWindowPayload:
        evaluation = dict(payload["evaluation"])
        return cls(
            dataset_shard_id=str(evaluation["dataset_shard_id"]),
            storage_uri=str(evaluation["storage_uri"]),
            max_sequence_length=int(evaluation["max_sequence_length"]),
            max_generation_tokens=int(evaluation["max_generation_tokens"]),
            generation_prompt_tokens=int(evaluation["generation_prompt_tokens"]),
            scoring_batch_size=int(evaluation.get("scoring_batch_size", 8)),
            generation_batch_size=int(evaluation.get("generation_batch_size", 4)),
        )


@dataclass(slots=True)
class SftWriteCheckpointPayload:
    checkpoint: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> SftWriteCheckpointPayload:
        return cls(checkpoint=dict(payload["checkpoint"]))


@dataclass(slots=True)
class SftPublishExportPayload:
    export: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> SftPublishExportPayload:
        return cls(export=dict(payload["export"]))


@dataclass(slots=True)
class PreferenceStartSessionPayload:
    request: JsonDict
    assets: JsonDict
    config: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> PreferenceStartSessionPayload:
        return cls(
            request=dict(payload["request"]),
            assets=dict(payload["assets"]),
            config=dict(payload["config"]),
        )


@dataclass(slots=True)
class PreferenceRestoreCheckpointPayload:
    checkpoint: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> PreferenceRestoreCheckpointPayload:
        return cls(checkpoint=dict(payload["checkpoint"]))


@dataclass(slots=True)
class PreferenceRunWindowPayload:
    request: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> PreferenceRunWindowPayload:
        return cls(request=dict(payload["request"]))


@dataclass(slots=True)
class PreferenceWriteCheckpointPayload:
    checkpoint: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> PreferenceWriteCheckpointPayload:
        return cls(checkpoint=dict(payload["checkpoint"]))


@dataclass(slots=True)
class PreferencePublishMetricsPayload:
    publication: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> PreferencePublishMetricsPayload:
        return cls(publication=dict(payload["publication"]))


@dataclass(slots=True)
class RlStartSessionPayload:
    request: JsonDict
    assets: JsonDict
    config: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlStartSessionPayload:
        return cls(
            request=dict(payload["request"]),
            assets=dict(payload["assets"]),
            config=dict(payload["config"]),
        )


@dataclass(slots=True)
class RlRestoreCheckpointPayload:
    checkpoint: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlRestoreCheckpointPayload:
        return cls(checkpoint=dict(payload["checkpoint"]))


@dataclass(slots=True)
class RlRunUpdatePayload:
    request: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlRunUpdatePayload:
        return cls(request=dict(payload["request"]))


@dataclass(slots=True)
class RlWriteCheckpointPayload:
    checkpoint: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlWriteCheckpointPayload:
        return cls(checkpoint=dict(payload["checkpoint"]))


@dataclass(slots=True)
class RlPublishPolicyPayload:
    publication: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlPublishPolicyPayload:
        return cls(publication=dict(payload["publication"]))


@dataclass(slots=True)
class RlPublishExportPayload:
    export: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlPublishExportPayload:
        return cls(export=dict(payload["export"]))


@dataclass(slots=True)
class RolloutStartSessionPayload:
    request: JsonDict
    assets: JsonDict
    config: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutStartSessionPayload:
        return cls(
            request=dict(payload["request"]),
            assets=dict(payload["assets"]),
            config=dict(payload["config"]),
        )


@dataclass(slots=True)
class RolloutActivatePolicyPayload:
    publication: JsonDict
    routing: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutActivatePolicyPayload:
        return cls(
            publication=dict(payload["publication"]),
            routing=dict(payload["routing"]),
        )


@dataclass(slots=True)
class RolloutRefreshWeightsPayload:
    request: JsonDict

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutRefreshWeightsPayload:
        return cls(request=dict(payload["request"]))


@dataclass(slots=True)
class RolloutGenerateBatchPayload:
    shard: JsonDict
    prompts: list[JsonDict]

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutGenerateBatchPayload:
        prompts = cast(list[JsonDict], payload.get("prompts") or [])
        return cls(
            shard=dict(payload["shard"]),
            prompts=[dict(prompt) for prompt in prompts],
        )


@dataclass(slots=True)
class RolloutRewardBatchPayload:
    shard: JsonDict
    prompts: list[JsonDict]

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutRewardBatchPayload:
        prompts = cast(list[JsonDict], payload.get("prompts") or [])
        return cls(
            shard=dict(payload["shard"]),
            prompts=[dict(prompt) for prompt in prompts],
        )


@dataclass(slots=True)
class RolloutVerifyBatchPayload:
    shard: JsonDict
    prompts: list[JsonDict]

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutVerifyBatchPayload:
        prompts = cast(list[JsonDict], payload.get("prompts") or [])
        return cls(
            shard=dict(payload["shard"]),
            prompts=[dict(prompt) for prompt in prompts],
        )


@dataclass(slots=True)
class RolloutBuildLearnerHandoffPayload:
    shard: JsonDict
    prompts: list[JsonDict]

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutBuildLearnerHandoffPayload:
        prompts = cast(list[JsonDict], payload.get("prompts") or [])
        return cls(
            shard=dict(payload["shard"]),
            prompts=[dict(prompt) for prompt in prompts],
        )


@dataclass(slots=True)
class RolloutSessionState:
    session: WorkerSession
    assets: JsonDict
    config: JsonDict
    binding: JsonDict
    active_policy: JsonDict | None = None
    active_routing: JsonDict = field(default_factory=_empty_json_dict)
    active_weight_version_label: str | None = None
    refresh_history: list[JsonDict] = field(default_factory=_empty_json_dict_list)
    lifecycle_state: str = "waiting_for_policy"
    memory_regions: JsonDict = field(default_factory=_default_rollout_memory_regions)
    active_batch_count: int = 0
    pending_prompt_count: int = 0
    draining: bool = False
    scheduler: JsonDict = field(default_factory=_default_rollout_scheduler)
    last_schedule: JsonDict = field(default_factory=_empty_json_dict)
    execution_surface: JsonDict = field(default_factory=_default_rollout_execution_surface)
    asset_inventory: JsonDict = field(default_factory=_default_rollout_asset_inventory)

    def to_json(self) -> JsonDict:
        return {
            "session": self.session.to_json(),
            "assets": dict(self.assets),
            "config": dict(self.config),
            "binding": dict(self.binding),
            "active_policy": (
                None if self.active_policy is None else dict(self.active_policy)
            ),
            "active_routing": dict(self.active_routing),
            "active_weight_version_label": self.active_weight_version_label,
            "refresh_history": [dict(item) for item in self.refresh_history],
            "lifecycle_state": self.lifecycle_state,
            "memory_regions": {
                region: dict(value)
                for region, value in self.memory_regions.items()
            },
            "active_batch_count": self.active_batch_count,
            "pending_prompt_count": self.pending_prompt_count,
            "draining": self.draining,
            "scheduler": dict(self.scheduler),
            "last_schedule": dict(self.last_schedule),
            "execution_surface": dict(self.execution_surface),
            "asset_inventory": dict(self.asset_inventory),
            "recovery_contract": {
                "inflight_generation_resumable": False,
                "preserved_state": [
                    "policy_identity",
                    "weight_version_label",
                    "routing_provenance",
                    "processed_items",
                    "refit_history",
                ],
                "non_resumable_state": [
                    "inflight_generation_batches",
                    "partial_decode_steps",
                    "kv_cache_residency",
                    "activation_buffers",
                ],
            },
        }

    @classmethod
    def from_json(cls, payload: JsonDict) -> RolloutSessionState:
        return cls(
            session=WorkerSession.from_json(dict(payload["session"])),
            assets=dict(payload["assets"]),
            config=dict(payload["config"]),
            binding=dict(payload["binding"]),
            active_policy=(
                None
                if payload.get("active_policy") is None
                else dict(cast(JsonDict, payload["active_policy"]))
            ),
            active_routing=dict(payload.get("active_routing") or {}),
            active_weight_version_label=(
                None
                if payload.get("active_weight_version_label") is None
                else str(payload["active_weight_version_label"])
            ),
            refresh_history=[
                dict(cast(JsonDict, item)) for item in payload.get("refresh_history", [])
            ],
            lifecycle_state=str(payload.get("lifecycle_state") or "waiting_for_policy"),
            memory_regions={
                str(region): dict(cast(JsonDict, value))
                for region, value in cast(
                    JsonDict,
                    payload.get("memory_regions") or _default_rollout_memory_regions(),
                ).items()
            },
            active_batch_count=int(payload.get("active_batch_count", 0)),
            pending_prompt_count=int(payload.get("pending_prompt_count", 0)),
            draining=bool(payload.get("draining", False)),
            scheduler=dict(payload.get("scheduler") or _default_rollout_scheduler()),
            last_schedule=dict(payload.get("last_schedule") or {}),
            execution_surface=dict(
                payload.get("execution_surface") or _default_rollout_execution_surface()
            ),
            asset_inventory=dict(
                payload.get("asset_inventory") or _default_rollout_asset_inventory()
            ),
        )


@dataclass(slots=True)
class SftSessionState:
    session: WorkerSession
    assets: JsonDict
    config: JsonDict
    trainer_state: SftTrainerState
    gradients: SftGradientState
    token_to_id: dict[str, int]
    base_weights: Any
    dataset_cache: dict[Path, list[dict[str, str]]] = field(
        default_factory=_empty_dataset_cache
    )


@dataclass(slots=True)
class SftAdamTensorState:
    first_moment: Any
    second_moment: Any

    @classmethod
    def from_json(cls, payload: JsonDict, tensorize: TensorizeFn) -> SftAdamTensorState:
        return cls(
            first_moment=tensorize(payload["first_moment"]),
            second_moment=tensorize(payload["second_moment"]),
        )

    def to_json(self) -> JsonDict:
        return {
            "first_moment": self.first_moment.tolist(),
            "second_moment": self.second_moment.tolist(),
        }


@dataclass(slots=True)
class SftAdapterState:
    rank: int
    alpha: float
    left: Any
    right: Any

    @classmethod
    def from_json(cls, payload: JsonDict, tensorize: TensorizeFn) -> SftAdapterState:
        return cls(
            rank=int(payload["rank"]),
            alpha=float(payload["alpha"]),
            left=tensorize(payload["left"]),
            right=tensorize(payload["right"]),
        )

    def to_json(self) -> JsonDict:
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "left": self.left.tolist(),
            "right": self.right.tolist(),
        }


@dataclass(slots=True)
class SftOptimizerState:
    step: int
    full_weight: SftAdamTensorState | None
    adapter_left: SftAdamTensorState | None
    adapter_right: SftAdamTensorState | None

    @classmethod
    def from_json(cls, payload: JsonDict, tensorize: TensorizeFn) -> SftOptimizerState:
        return cls(
            step=int(payload["step"]),
            full_weight=(
                None
                if payload.get("full_weight") is None
                else SftAdamTensorState.from_json(payload["full_weight"], tensorize)
            ),
            adapter_left=(
                None
                if payload.get("adapter_left") is None
                else SftAdamTensorState.from_json(payload["adapter_left"], tensorize)
            ),
            adapter_right=(
                None
                if payload.get("adapter_right") is None
                else SftAdamTensorState.from_json(payload["adapter_right"], tensorize)
            ),
        )

    def to_json(self) -> JsonDict:
        return {
            "step": self.step,
            "full_weight": None if self.full_weight is None else self.full_weight.to_json(),
            "adapter_left": None if self.adapter_left is None else self.adapter_left.to_json(),
            "adapter_right": None if self.adapter_right is None else self.adapter_right.to_json(),
        }


@dataclass(slots=True)
class SftTrainerState:
    update_mode: str
    full_weights: Any | None
    adapter: SftAdapterState | None
    optimizer: SftOptimizerState

    @classmethod
    def from_json(cls, payload: JsonDict, tensorize: TensorizeFn) -> SftTrainerState:
        return cls(
            update_mode=str(payload["update_mode"]),
            full_weights=(
                None if payload.get("full_weights") is None else tensorize(payload["full_weights"])
            ),
            adapter=(
                None
                if payload.get("adapter") is None
                else SftAdapterState.from_json(payload["adapter"], tensorize)
            ),
            optimizer=SftOptimizerState.from_json(payload["optimizer"], tensorize),
        )

    def to_json(self) -> JsonDict:
        return {
            "update_mode": self.update_mode,
            "full_weights": None if self.full_weights is None else self.full_weights.tolist(),
            "adapter": None if self.adapter is None else self.adapter.to_json(),
            "optimizer": self.optimizer.to_json(),
        }


@dataclass(slots=True)
class SftGradientState:
    full_weight: Any | None
    adapter_left: Any | None
    adapter_right: Any | None


@dataclass(slots=True)
class PreferenceSessionState:
    session: WorkerSession
    artifact_root: Path
    assets: JsonDict
    config: JsonDict
    method: str
    optimizer_steps: int = 0
    windows_processed: int = 0
    checkpoint_registry: dict[str, JsonDict] = field(default_factory=_empty_checkpoint_registry)


@dataclass(slots=True)
class RlUpdateSummary:
    update_id: str
    algorithm: str
    optimizer_step: int
    optimizer_steps_applied: int
    admitted_replay_count: int
    sample_count: int
    minibatch_count: int
    effective_learning_rate: float
    policy_loss: float
    value_loss: float
    kl_penalty: float
    entropy_bonus: float
    reward_mean: float
    reward_stddev: float
    normalized_advantage_mean: float
    importance_weight_mean: float
    gradient_norm: float
    clipped_gradient_norm: float
    value_bias: float
    off_policy_corrections: int

    def to_json(self) -> JsonDict:
        return {
            "update_id": self.update_id,
            "algorithm": self.algorithm,
            "optimizer_step": self.optimizer_step,
            "optimizer_steps_applied": self.optimizer_steps_applied,
            "admitted_replay_count": self.admitted_replay_count,
            "sample_count": self.sample_count,
            "minibatch_count": self.minibatch_count,
            "effective_learning_rate": self.effective_learning_rate,
            "policy_loss": self.policy_loss,
            "value_loss": self.value_loss,
            "kl_penalty": self.kl_penalty,
            "entropy_bonus": self.entropy_bonus,
            "reward_mean": self.reward_mean,
            "reward_stddev": self.reward_stddev,
            "normalized_advantage_mean": self.normalized_advantage_mean,
            "importance_weight_mean": self.importance_weight_mean,
            "gradient_norm": self.gradient_norm,
            "clipped_gradient_norm": self.clipped_gradient_norm,
            "value_bias": self.value_bias,
            "off_policy_corrections": self.off_policy_corrections,
        }

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlUpdateSummary:
        return cls(
            update_id=str(payload["update_id"]),
            algorithm=str(payload["algorithm"]),
            optimizer_step=int(payload["optimizer_step"]),
            optimizer_steps_applied=int(payload["optimizer_steps_applied"]),
            admitted_replay_count=int(payload["admitted_replay_count"]),
            sample_count=int(payload["sample_count"]),
            minibatch_count=int(payload["minibatch_count"]),
            effective_learning_rate=float(payload["effective_learning_rate"]),
            policy_loss=float(payload["policy_loss"]),
            value_loss=float(payload["value_loss"]),
            kl_penalty=float(payload["kl_penalty"]),
            entropy_bonus=float(payload["entropy_bonus"]),
            reward_mean=float(payload["reward_mean"]),
            reward_stddev=float(payload["reward_stddev"]),
            normalized_advantage_mean=float(payload["normalized_advantage_mean"]),
            importance_weight_mean=float(payload["importance_weight_mean"]),
            gradient_norm=float(payload["gradient_norm"]),
            clipped_gradient_norm=float(payload["clipped_gradient_norm"]),
            value_bias=float(payload["value_bias"]),
            off_policy_corrections=int(payload["off_policy_corrections"]),
        )


@dataclass(slots=True)
class RlSessionSnapshot:
    session_id: str
    job_id: str
    policy_sequence: int = 0
    optimizer_step: int = 0
    published_policy_count: int = 0
    processed_replay_count: int = 0
    processed_sample_count: int = 0
    processed_token_count: int = 0
    running_reward_mean: float = 0.0
    running_reward_variance: float = 0.0
    running_kl_mean: float = 0.0
    value_bias: float = 0.0
    optimizer_momentum: float = 0.0
    loss_scale: float = 1.0
    last_backend_state_reference: str = ""
    last_checkpoint_id: str | None = None
    last_update: RlUpdateSummary | None = None
    published_policy_ids: list[str] = field(default_factory=_empty_string_list)

    def to_json(self) -> JsonDict:
        return {
            "session_id": self.session_id,
            "job_id": self.job_id,
            "policy_sequence": self.policy_sequence,
            "optimizer_step": self.optimizer_step,
            "published_policy_count": self.published_policy_count,
            "processed_replay_count": self.processed_replay_count,
            "processed_sample_count": self.processed_sample_count,
            "processed_token_count": self.processed_token_count,
            "running_reward_mean": self.running_reward_mean,
            "running_reward_variance": self.running_reward_variance,
            "running_kl_mean": self.running_kl_mean,
            "value_bias": self.value_bias,
            "optimizer_momentum": self.optimizer_momentum,
            "loss_scale": self.loss_scale,
            "last_backend_state_reference": self.last_backend_state_reference,
            "last_checkpoint_id": self.last_checkpoint_id,
            "last_update": None if self.last_update is None else self.last_update.to_json(),
            "published_policy_ids": list(self.published_policy_ids),
        }

    @classmethod
    def from_json(cls, payload: JsonDict) -> RlSessionSnapshot:
        last_update = payload.get("last_update")
        return cls(
            session_id=str(payload["session_id"]),
            job_id=str(payload["job_id"]),
            policy_sequence=int(payload["policy_sequence"]),
            optimizer_step=int(payload["optimizer_step"]),
            published_policy_count=int(payload["published_policy_count"]),
            processed_replay_count=int(payload["processed_replay_count"]),
            processed_sample_count=int(payload["processed_sample_count"]),
            processed_token_count=int(payload["processed_token_count"]),
            running_reward_mean=float(payload["running_reward_mean"]),
            running_reward_variance=float(payload["running_reward_variance"]),
            running_kl_mean=float(payload["running_kl_mean"]),
            value_bias=float(payload["value_bias"]),
            optimizer_momentum=float(payload["optimizer_momentum"]),
            loss_scale=float(payload["loss_scale"]),
            last_backend_state_reference=str(payload["last_backend_state_reference"]),
            last_checkpoint_id=(
                None
                if payload.get("last_checkpoint_id") is None
                else str(payload["last_checkpoint_id"])
            ),
            last_update=(
                None if last_update is None else RlUpdateSummary.from_json(dict(last_update))
            ),
            published_policy_ids=[str(value) for value in payload.get("published_policy_ids", [])],
        )


@dataclass(slots=True)
class RlSessionState:
    session: WorkerSession
    assets: JsonDict
    config: JsonDict
    snapshot: RlSessionSnapshot
    checkpoints: dict[str, JsonDict] = field(default_factory=_empty_checkpoint_registry)
