from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

from .common import atomic_json_write, require_torch, torch_is_available
from .decoder_only_transformer import (
    DecoderOnlyTransformerConfig,
    DecoderOnlyTransformerKvCache,
    DecoderOnlyTransformerLm,
    DecoderOnlyTransformerScalarHead,
)
from .models import (
    JsonDict,
    RolloutActivatePolicyPayload,
    RolloutBuildLearnerHandoffPayload,
    RolloutGenerateBatchPayload,
    RolloutRefreshWeightsPayload,
    RolloutRewardBatchPayload,
    RolloutSessionState,
    RolloutStartSessionPayload,
    RolloutVerifyBatchPayload,
    WorkerSession,
)
from .torch_ops import (
    available_execution_targets,
    cuda_available,
    mps_available,
    torch_version,
)

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


def _coerce_bool(payload: JsonDict, key: str, default: bool) -> bool:
    value = payload.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def _coerce_int(payload: JsonDict, key: str, default: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        return int(value)
    return default


def _optional_string(payload: JsonDict, key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    resolved = str(value).strip()
    return resolved or None


def _require_json_dict(payload: JsonDict, key: str) -> JsonDict:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"rollout assets must include object field {key}")
    return cast(JsonDict, value)


def _require_tokenizers_module() -> Any:
    try:
        import tokenizers  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "tokenizers is required for pytorch rollout worker execution"
        ) from exc
    return tokenizers


def _require_safetensors_module() -> Any:
    try:
        import safetensors  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "safetensors is required for pytorch rollout worker execution"
        ) from exc
    return safetensors


def _shape_list(tensor: Any) -> list[int]:
    return [int(dimension) for dimension in tensor.shape]


def _tensor_bytes(tensor: Any) -> int:
    return int(tensor.element_size() * tensor.numel())


def _metadata_string(metadata: dict[str, str], key: str) -> str:
    value = metadata.get(key, "").strip()
    if not value:
        raise ValueError(f"rollout safetensors metadata missing {key}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_generation_cache() -> dict[str, _GenerationRecord]:
    return {}


def _empty_int_dict() -> dict[str, int]:
    return {}


def _empty_string_dict() -> dict[str, str]:
    return {}


def _empty_tensor_list() -> list[Any]:
    return []


@dataclass(slots=True)
class _ResolvedAsset:
    name: str
    path: Path
    revision_identity: str
    content_hash: str
    metadata: JsonDict
    tensor_shapes: JsonDict

    def inventory_entry(self) -> JsonDict:
        return {
            "path": str(self.path),
            "revision_identity": self.revision_identity,
            "content_hash": self.content_hash,
            "metadata": dict(self.metadata),
            "tensor_shapes": dict(self.tensor_shapes),
        }


@dataclass(slots=True)
class _TokenizerHandle:
    tokenizer: Any
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int
    unk_token_id: int

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.get_vocab_size())

    def encode_prompt(self, prompt_text: str) -> list[int]:
        encoding = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        ids = [int(token_id) for token_id in encoding.ids]
        return [self.bos_token_id, *ids]

    def decode_completion(self, token_ids: list[int]) -> str:
        filtered = [
            token_id
            for token_id in token_ids
            if token_id not in {self.bos_token_id, self.eos_token_id, self.pad_token_id}
        ]
        return str(self.tokenizer.decode(filtered, skip_special_tokens=True))


@dataclass(slots=True)
class _GenerationRecord:
    completion_token_ids: list[int]
    completion_text: str
    policy_logprob_micros: int
    reference_logprob_micros: int | None

    def to_json(self) -> JsonDict:
        return {
            "completion_token_ids": list(self.completion_token_ids),
            "completion_text": self.completion_text,
            "policy_logprob_micros": self.policy_logprob_micros,
            "reference_logprob_micros": self.reference_logprob_micros,
        }

    @classmethod
    def from_json(cls, payload: JsonDict) -> _GenerationRecord:
        raw_token_ids = payload["completion_token_ids"]
        if not isinstance(raw_token_ids, list):
            raise ValueError("rollout generation record completion_token_ids must be a list")
        token_ids = cast(list[Any], raw_token_ids)
        return cls(
            completion_token_ids=[int(token_id) for token_id in token_ids],
            completion_text=str(payload["completion_text"]),
            policy_logprob_micros=int(payload["policy_logprob_micros"]),
            reference_logprob_micros=(
                None
                if payload.get("reference_logprob_micros") is None
                else int(payload["reference_logprob_micros"])
            ),
        )


@dataclass(slots=True)
class _LoadedRolloutSession:
    session_id: str
    tokenizer: _TokenizerHandle
    device: Any
    device_kind: str
    device_name: str
    dtype: Any
    precision: str
    max_sequence_length: int
    policy_asset: _ResolvedAsset
    config_asset: _ResolvedAsset
    model_config: DecoderOnlyTransformerConfig
    reference_asset: _ResolvedAsset | None
    reward_asset: _ResolvedAsset | None
    verifier_asset: _ResolvedAsset | None
    adapter_asset: _ResolvedAsset | None
    policy_model: DecoderOnlyTransformerLm
    reference_model: DecoderOnlyTransformerLm | None
    reward_model: DecoderOnlyTransformerScalarHead | None
    verifier_model: DecoderOnlyTransformerScalarHead | None
    asset_root: Path
    allow_cpu_fallback: bool
    latest_generations: dict[str, _GenerationRecord] = field(
        default_factory=_empty_generation_cache
    )
    latest_reward_scores: dict[str, int] = field(default_factory=_empty_int_dict)
    latest_verifier_verdicts: dict[str, str] = field(default_factory=_empty_string_dict)
    routing_cache_tensors: list[Any] = field(default_factory=_empty_tensor_list)
    activation_tensors: list[Any] = field(default_factory=_empty_tensor_list)
    kv_cache_tensors: list[Any] = field(default_factory=_empty_tensor_list)

    def weights_bytes(self) -> int:
        total = self.policy_model.parameter_bytes()
        if self.reference_model is not None:
            total += self.reference_model.parameter_bytes()
        if self.reward_model is not None:
            total += self.reward_model.parameter_bytes()
        if self.verifier_model is not None:
            total += self.verifier_model.parameter_bytes()
        return total

    def kv_cache_bytes(self) -> int:
        return sum(_tensor_bytes(tensor) for tensor in self.kv_cache_tensors)

    def activations_bytes(self) -> int:
        return sum(_tensor_bytes(tensor) for tensor in self.activation_tensors)

    def routing_cache_bytes(self) -> int:
        return sum(_tensor_bytes(tensor) for tensor in self.routing_cache_tensors)

    def clear_transient_tensors(self) -> None:
        self.activation_tensors.clear()
        self.kv_cache_tensors.clear()
        self.routing_cache_tensors.clear()


@dataclass(slots=True)
class _ActiveGenerationState:
    prompt_id: str
    prompt_text: str
    prompt_token_ids: list[int]
    token_ids: list[int]
    max_output_tokens: int
    completion_token_ids: list[int]
    policy_logprob: float
    reference_logprob: float
    policy_cache: DecoderOnlyTransformerKvCache | None
    reference_cache: DecoderOnlyTransformerKvCache | None
    route_margin: float | None = None

    def is_finished(self, eos_token_id: int) -> bool:
        if len(self.completion_token_ids) >= self.max_output_tokens:
            return True
        return bool(self.completion_token_ids and self.completion_token_ids[-1] == eos_token_id)


class RolloutBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime
        self.loaded_sessions: dict[str, _LoadedRolloutSession] = {}

    @staticmethod
    def _framework_name(assets: JsonDict) -> str:
        return str(assets.get("framework", "pytorch")).strip().lower()

    @staticmethod
    def _set_region_state(
        state: RolloutSessionState,
        region: str,
        *,
        resident: bool,
        bytes_reserved: int | None,
    ) -> None:
        region_state = dict(state.memory_regions.get(region) or {})
        region_state["resident"] = resident
        region_state["bytes_reserved"] = bytes_reserved
        state.memory_regions[region] = region_state

    def inspect_runtime(self, session_id: str | None) -> JsonDict:
        state = self.require_session(session_id)
        self._sync_runtime_state(state)
        return {
            "binding": dict(state.binding),
            "lifecycle_state": state.lifecycle_state,
            "active_weight_version_label": state.active_weight_version_label,
            "active_routing_artifact_id": state.active_routing.get("routing_artifact_id"),
            "active_batch_count": state.active_batch_count,
            "pending_prompt_count": state.pending_prompt_count,
            "draining": state.draining,
            "scheduler": dict(state.scheduler),
            "last_schedule": dict(state.last_schedule),
            "execution_surface": dict(state.execution_surface),
            "asset_inventory": dict(state.asset_inventory),
            "memory_regions": [
                {
                    "region": region,
                    "resident": bool(region_state.get("resident", False)),
                    "bytes_reserved": region_state.get("bytes_reserved"),
                }
                for region, region_state in state.memory_regions.items()
            ],
        }

    @staticmethod
    def _manifest_identity(assets: JsonDict) -> str | None:
        manifest = cast(JsonDict, assets.get("manifest") or {})
        candidates = (
            manifest.get("revision_identity"),
            manifest.get("manifest_id"),
            assets.get("model_version_id"),
            assets.get("revision_identity"),
        )
        for candidate in candidates:
            if candidate is None:
                continue
            value = str(candidate).strip()
            if value:
                return value
        return None

    @staticmethod
    def _resolve_asset_path(asset_root: Path, location: str) -> Path:
        parsed = urlparse(location)
        if parsed.scheme == "file":
            return Path(parsed.path)
        candidate = Path(location)
        if candidate.is_absolute():
            return candidate
        return asset_root / candidate

    @staticmethod
    def _decode_asset_revision_identity(path: Path) -> str | None:
        if path.suffix == ".safetensors":
            safetensors = _require_safetensors_module()
            with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
                metadata = dict(handle.metadata() or {})
            value = metadata.get("revision_identity")
            return None if value is None else str(value).strip() or None
        if path.suffix == ".json":
            raw_payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw_payload, dict):
                payload = cast(dict[str, Any], raw_payload)
                for key in ("zipml_revision_identity", "revision_identity"):
                    value = payload.get(key)
                    if value is not None and str(value).strip():
                        return str(value).strip()
            sidecar = path.with_suffix(f"{path.suffix}.revision")
            if sidecar.exists():
                value = sidecar.read_text(encoding="utf-8").strip()
                return value or None
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("revision_identity="):
                    value = line.partition("=")[2].strip()
                    return value or None
        except UnicodeDecodeError as exc:
            raise ValueError(f"asset {path} is not readable for rollout validation") from exc
        return None

    @classmethod
    def _read_asset_metadata(
        cls, asset_name: str, path: Path, revision_identity: str
    ) -> _ResolvedAsset:
        content_hash = _sha256(path)
        if path.suffix == ".safetensors":
            torch_module = require_torch()
            safetensors = _require_safetensors_module()
            with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
                metadata = dict(handle.metadata() or {})
                tensor_shapes: JsonDict = {
                    key: _shape_list(handle.get_tensor(key)) for key in handle.keys()
                }
            metadata.setdefault("asset_name", asset_name)
            metadata.setdefault("framework", "pt")
            metadata.setdefault("observed_device", "cpu")
            if metadata.get("revision_identity", "").strip() != revision_identity:
                raise ValueError(
                    "rollout asset "
                    f"{asset_name} revision mismatch: expected {revision_identity}, "
                    f"found {metadata.get('revision_identity') or 'missing'}"
                )
            _ = torch_module
            return _ResolvedAsset(
                name=asset_name,
                path=path,
                revision_identity=revision_identity,
                content_hash=content_hash,
                metadata=cast(JsonDict, metadata),
                tensor_shapes=tensor_shapes,
            )
        return _ResolvedAsset(
            name=asset_name,
            path=path,
            revision_identity=revision_identity,
            content_hash=content_hash,
            metadata={},
            tensor_shapes={},
        )

    @classmethod
    def _resolve_asset_spec(
        cls, asset_root: Path, asset_name: str, spec: JsonDict
    ) -> _ResolvedAsset:
        location = _optional_string(spec, "path")
        if location is None:
            raise ValueError(f"rollout asset spec {asset_name} is missing path")
        revision_identity = _optional_string(spec, "revision_identity")
        if revision_identity is None:
            raise ValueError(
                f"rollout asset spec {asset_name} is missing revision_identity"
            )
        path = cls._resolve_asset_path(asset_root, location)
        if not path.exists():
            raise ValueError(f"rollout asset {asset_name} missing at {path}")
        observed_revision_identity = cls._decode_asset_revision_identity(path)
        if observed_revision_identity != revision_identity:
            raise ValueError(
                "rollout asset "
                f"{asset_name} revision mismatch: expected {revision_identity}, "
                f"found {observed_revision_identity or 'missing'}"
            )
        return cls._read_asset_metadata(asset_name, path, revision_identity)

    @classmethod
    def _resolve_asset_inventory(cls, assets: JsonDict, asset_root: Path) -> JsonDict:
        manifest = _require_json_dict(assets, "manifest")
        manifest_identity = _optional_string(manifest, "revision_identity")
        if manifest_identity is None:
            raise ValueError("rollout asset manifest missing revision_identity")
        execution = cast(JsonDict, assets.get("execution") or {})
        inventory: JsonDict = {
            "manifest_identity": manifest_identity,
            "execution": {
                "target": _optional_string(execution, "target"),
                "device_id": _optional_string(execution, "device_id"),
                "dtype": _optional_string(execution, "dtype"),
                "max_sequence_length": execution.get("max_sequence_length"),
                "allow_cpu_fallback": _coerce_bool(
                    execution, "allow_cpu_fallback", False
                ),
            },
            "model_config": cls._resolve_asset_spec(
                asset_root, "model_config", _require_json_dict(manifest, "model_config")
            ).inventory_entry(),
            "tokenizer": cls._resolve_asset_spec(
                asset_root, "tokenizer", _require_json_dict(manifest, "tokenizer")
            ).inventory_entry(),
            "policy_model": cls._resolve_asset_spec(
                asset_root, "policy_model", _require_json_dict(manifest, "policy_model")
            ).inventory_entry(),
        }
        for optional_name in (
            "adapter",
            "reference_model",
            "reward_model",
            "verifier_model",
        ):
            optional_spec = manifest.get(optional_name)
            if optional_spec is None:
                continue
            if not isinstance(optional_spec, dict):
                raise ValueError(
                    f"rollout asset manifest field {optional_name} must be an object"
                )
            inventory[optional_name] = cls._resolve_asset_spec(
                asset_root, optional_name, cast(JsonDict, optional_spec)
            ).inventory_entry()
        return inventory

    @staticmethod
    def _asset_validation_from_inventory(inventory: JsonDict) -> JsonDict:
        return {
            "validated": True,
            "manifest_identity": inventory["manifest_identity"],
            "failure_mode": None,
        }

    @staticmethod
    def _require_inventory_asset(state: RolloutSessionState, asset_name: str) -> JsonDict:
        asset = state.asset_inventory.get(asset_name)
        if not isinstance(asset, dict):
            raise ValueError(f"rollout asset {asset_name} is required but not available")
        return cast(JsonDict, asset)

    @classmethod
    def _validate_assets(cls, assets: JsonDict, asset_root: Path) -> tuple[JsonDict, JsonDict]:
        inventory = cls._resolve_asset_inventory(assets, asset_root)
        return cls._asset_validation_from_inventory(inventory), inventory

    @staticmethod
    def _torch_dtype(precision: str, torch_module: Any) -> Any:
        normalized = precision.strip().lower()
        if normalized in {"fp32", "float32"}:
            return torch_module.float32
        if normalized in {"fp16", "float16"}:
            return torch_module.float16
        if normalized in {"bf16", "bfloat16"}:
            return torch_module.bfloat16
        raise ValueError(f"unsupported rollout precision {precision!r}")

    @staticmethod
    def _normalize_precision(precision: str | None) -> str:
        if precision is None:
            return "float32"
        normalized = precision.strip().lower()
        if normalized == "fp32":
            return "float32"
        if normalized == "fp16":
            return "float16"
        if normalized == "bf16":
            return "bfloat16"
        return normalized

    @staticmethod
    def _select_device(
        *,
        requested_target: str | None,
        requested_device_id: str | None,
        allow_cpu_fallback: bool,
        torch_module: Any,
    ) -> tuple[Any, str, str]:
        requested = None if requested_target is None else requested_target.strip().lower()
        device_id = None if requested_device_id is None else requested_device_id.strip().lower()
        if requested in {None, "", "auto"}:
            targets = available_execution_targets()
            if "rocm" in targets:
                resolved = device_id or "cuda"
                return torch_module.device(resolved), "rocm", resolved
            if "cuda" in targets:
                resolved = device_id or "cuda"
                return torch_module.device(resolved), "cuda", resolved
            if "mps" in targets:
                return torch_module.device("mps"), "mps", "mps"
            return torch_module.device("cpu"), "cpu", "cpu"
        if requested == "cuda":
            if "cuda" not in available_execution_targets():
                if allow_cpu_fallback:
                    return torch_module.device("cpu"), "cpu", "cpu"
                raise ValueError("rollout asset execution requested CUDA but CUDA is unavailable")
            resolved = device_id or "cuda"
            return torch_module.device(resolved), "cuda", resolved
        if requested == "rocm":
            if "rocm" not in available_execution_targets():
                if allow_cpu_fallback:
                    return torch_module.device("cpu"), "cpu", "cpu"
                raise ValueError("rollout asset execution requested ROCm but ROCm is unavailable")
            resolved = device_id or "cuda"
            return torch_module.device(resolved), "rocm", resolved
        if requested == "mps":
            if not mps_available():
                if allow_cpu_fallback:
                    return torch_module.device("cpu"), "cpu", "cpu"
                raise ValueError("rollout asset execution requested MPS but MPS is unavailable")
            return torch_module.device("mps"), "mps", "mps"
        if requested == "cpu":
            return torch_module.device("cpu"), "cpu", "cpu"
        raise ValueError(f"unsupported rollout execution target {requested_target!r}")

    @staticmethod
    def _asset_from_inventory_entry(name: str, entry: JsonDict) -> _ResolvedAsset:
        metadata = cast(JsonDict, entry.get("metadata") or {})
        tensor_shapes = cast(JsonDict, entry.get("tensor_shapes") or {})
        return _ResolvedAsset(
            name=name,
            path=Path(str(entry["path"])),
            revision_identity=str(entry["revision_identity"]),
            content_hash=str(entry["content_hash"]),
            metadata=dict(metadata),
            tensor_shapes=dict(tensor_shapes),
        )

    def _load_tokenizer(self, asset: _ResolvedAsset) -> _TokenizerHandle:
        tokenizers = _require_tokenizers_module()
        tokenizer = tokenizers.Tokenizer.from_file(str(asset.path))
        special_tokens = {
            "bos_token_id": tokenizer.token_to_id("<bos>"),
            "eos_token_id": tokenizer.token_to_id("<eos>"),
            "pad_token_id": tokenizer.token_to_id("<pad>"),
            "unk_token_id": tokenizer.token_to_id("<unk>"),
        }
        missing = [name for name, token_id in special_tokens.items() if token_id is None]
        if missing:
            raise ValueError(
                "rollout tokenizer is missing required special tokens: "
                + ", ".join(missing)
            )
        return _TokenizerHandle(
            tokenizer=tokenizer,
            bos_token_id=int(special_tokens["bos_token_id"]),
            eos_token_id=int(special_tokens["eos_token_id"]),
            pad_token_id=int(special_tokens["pad_token_id"]),
            unk_token_id=int(special_tokens["unk_token_id"]),
        )

    def _load_model_config(self, asset: _ResolvedAsset) -> DecoderOnlyTransformerConfig:
        config = DecoderOnlyTransformerConfig.from_path(asset.path)
        if config.model_family != "decoder_only_transformer_v1":
            raise ValueError(f"unsupported rollout model family {config.model_family!r}")
        return config

    def _load_state_dict(
        self,
        *,
        asset: _ResolvedAsset,
        device: Any,
        dtype: Any,
        expected_asset_kind: str,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        safetensors = _require_safetensors_module()
        with safetensors.safe_open(asset.path, framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
            tensors = {
                key: handle.get_tensor(key).to(device=device, dtype=dtype)
                for key in handle.keys()
            }
        asset_kind = _metadata_string(metadata, "asset_kind")
        if asset_kind != expected_asset_kind:
            raise ValueError(
                f"rollout asset {asset.name} expected {expected_asset_kind}, found {asset_kind}"
            )
        model_family = _metadata_string(metadata, "model_family")
        if model_family != "decoder_only_transformer_v1":
            raise ValueError(f"unsupported rollout model family {model_family!r}")
        return metadata, tensors

    def _apply_adapter(
        self,
        *,
        base_state: dict[str, Any],
        adapter_asset: _ResolvedAsset,
        device: Any,
        dtype: Any,
    ) -> dict[str, Any]:
        safetensors = _require_safetensors_module()
        with safetensors.safe_open(adapter_asset.path, framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
            asset_kind = _metadata_string(metadata, "asset_kind")
            if asset_kind != "adapter":
                raise ValueError(
                    f"rollout adapter asset expected adapter, found {asset_kind}"
                )
            target = _metadata_string(metadata, "target_asset")
            if target != "policy_model":
                raise ValueError(
                    f"rollout adapter asset targets unsupported base asset {target}"
                )
            updated_state = {name: tensor.clone() for name, tensor in base_state.items()}
            for key in handle.keys():
                if not key.startswith("delta."):
                    raise ValueError(
                        f"rollout adapter tensor {key} must be prefixed with delta."
                    )
                target_key = key.removeprefix("delta.")
                if target_key not in updated_state:
                    raise ValueError(
                        f"rollout adapter tensor {key} targets missing base tensor {target_key}"
                    )
                updated_state[target_key] = (
                    updated_state[target_key]
                    + handle.get_tensor(key).to(device=device, dtype=dtype)
                )
        return updated_state

    def _load_policy_runtime(
        self,
        *,
        model_config: DecoderOnlyTransformerConfig,
        asset: _ResolvedAsset,
        adapter_asset: _ResolvedAsset | None,
        device: Any,
        dtype: Any,
    ) -> tuple[dict[str, str], DecoderOnlyTransformerLm]:
        metadata, state = self._load_state_dict(
            asset=asset,
            device=device,
            dtype=dtype,
            expected_asset_kind="policy_model",
        )
        if adapter_asset is not None:
            state = self._apply_adapter(
                base_state=state,
                adapter_asset=adapter_asset,
                device=device,
                dtype=dtype,
            )
        torch_module = require_torch()
        return metadata, DecoderOnlyTransformerLm.from_state(
            torch_module=torch_module,
            config=model_config,
            state=state,
        )

    def _load_reference_runtime(
        self,
        *,
        model_config: DecoderOnlyTransformerConfig,
        asset: _ResolvedAsset,
        device: Any,
        dtype: Any,
    ) -> tuple[dict[str, str], DecoderOnlyTransformerLm]:
        metadata, state = self._load_state_dict(
            asset=asset,
            device=device,
            dtype=dtype,
            expected_asset_kind="reference_model",
        )
        torch_module = require_torch()
        return metadata, DecoderOnlyTransformerLm.from_state(
            torch_module=torch_module,
            config=model_config,
            state=state,
        )

    def _load_reward_runtime(
        self,
        *,
        model_config: DecoderOnlyTransformerConfig,
        asset: _ResolvedAsset,
        device: Any,
        dtype: Any,
    ) -> tuple[dict[str, str], DecoderOnlyTransformerScalarHead]:
        metadata, state = self._load_state_dict(
            asset=asset,
            device=device,
            dtype=dtype,
            expected_asset_kind="reward_model",
        )
        torch_module = require_torch()
        return metadata, DecoderOnlyTransformerScalarHead.from_state(
            torch_module=torch_module,
            config=model_config,
            state=state,
            head_prefix="reward_head",
        )

    def _load_verifier_runtime(
        self,
        *,
        model_config: DecoderOnlyTransformerConfig,
        asset: _ResolvedAsset,
        device: Any,
        dtype: Any,
    ) -> tuple[dict[str, str], DecoderOnlyTransformerScalarHead]:
        metadata, state = self._load_state_dict(
            asset=asset,
            device=device,
            dtype=dtype,
            expected_asset_kind="verifier_model",
        )
        torch_module = require_torch()
        return metadata, DecoderOnlyTransformerScalarHead.from_state(
            torch_module=torch_module,
            config=model_config,
            state=state,
            head_prefix="verifier_head",
        )

    def _load_runtime_from_inventory(
        self, session_id: str, state: RolloutSessionState
    ) -> _LoadedRolloutSession:
        inventory = state.asset_inventory
        execution = cast(JsonDict, inventory.get("execution") or {})
        torch_module = require_torch()
        requested_precision = (
            _optional_string(execution, "dtype")
            or _optional_string(state.config, "precision")
            or _optional_string(state.config, "precision_recipe")
            or "float32"
        )
        precision = self._normalize_precision(requested_precision)
        dtype = self._torch_dtype(precision, torch_module)
        allow_cpu_fallback = _coerce_bool(execution, "allow_cpu_fallback", False)
        device, device_kind, device_name = self._select_device(
            requested_target=_optional_string(execution, "target"),
            requested_device_id=_optional_string(execution, "device_id"),
            allow_cpu_fallback=allow_cpu_fallback,
            torch_module=torch_module,
        )
        config_asset = self._asset_from_inventory_entry(
            "model_config", cast(JsonDict, inventory["model_config"])
        )
        model_config = self._load_model_config(config_asset)
        tokenizer_asset = self._asset_from_inventory_entry(
            "tokenizer", cast(JsonDict, inventory["tokenizer"])
        )
        policy_asset = self._asset_from_inventory_entry(
            "policy_model", cast(JsonDict, inventory["policy_model"])
        )
        adapter_entry = inventory.get("adapter")
        adapter_asset = (
            None
            if not isinstance(adapter_entry, dict)
            else self._asset_from_inventory_entry("adapter", cast(JsonDict, adapter_entry))
        )
        tokenizer = self._load_tokenizer(tokenizer_asset)
        _, policy_model = self._load_policy_runtime(
            model_config=model_config,
            asset=policy_asset,
            adapter_asset=adapter_asset,
            device=device,
            dtype=dtype,
        )
        if model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                "rollout tokenizer vocab_size does not match policy model vocab_size"
            )
        max_sequence_length = model_config.max_sequence_length
        if execution.get("max_sequence_length") is not None:
            declared_limit = _coerce_int(execution, "max_sequence_length", max_sequence_length)
            if declared_limit != max_sequence_length:
                raise ValueError(
                    "rollout asset execution max_sequence_length does not match policy "
                    f"model metadata: expected {max_sequence_length}, found {declared_limit}"
                )
        reference_model: DecoderOnlyTransformerLm | None = None
        reference_asset: _ResolvedAsset | None = None
        if isinstance(inventory.get("reference_model"), dict):
            reference_asset = self._asset_from_inventory_entry(
                "reference_model", cast(JsonDict, inventory["reference_model"])
            )
            _, reference_model = self._load_reference_runtime(
                model_config=model_config,
                asset=reference_asset,
                device=device,
                dtype=dtype,
            )
        reward_model: DecoderOnlyTransformerScalarHead | None = None
        reward_asset: _ResolvedAsset | None = None
        if isinstance(inventory.get("reward_model"), dict):
            reward_asset = self._asset_from_inventory_entry(
                "reward_model", cast(JsonDict, inventory["reward_model"])
            )
            _, reward_model = self._load_reward_runtime(
                model_config=model_config,
                asset=reward_asset,
                device=device,
                dtype=dtype,
            )
        verifier_model: DecoderOnlyTransformerScalarHead | None = None
        verifier_asset: _ResolvedAsset | None = None
        if isinstance(inventory.get("verifier_model"), dict):
            verifier_asset = self._asset_from_inventory_entry(
                "verifier_model", cast(JsonDict, inventory["verifier_model"])
            )
            _, verifier_model = self._load_verifier_runtime(
                model_config=model_config,
                asset=verifier_asset,
                device=device,
                dtype=dtype,
            )
        loaded = _LoadedRolloutSession(
            session_id=session_id,
            tokenizer=tokenizer,
            device=device,
            device_kind=device_kind,
            device_name=device_name,
            dtype=dtype,
            precision=precision,
            max_sequence_length=max_sequence_length,
            policy_asset=policy_asset,
            config_asset=config_asset,
            model_config=model_config,
            reference_asset=reference_asset,
            reward_asset=reward_asset,
            verifier_asset=verifier_asset,
            adapter_asset=adapter_asset,
            policy_model=policy_model,
            reference_model=reference_model,
            reward_model=reward_model,
            verifier_model=verifier_model,
            asset_root=Path(str(self.runtime.rollout_sessions[session_id].config["artifact_root"])),
            allow_cpu_fallback=allow_cpu_fallback,
        )
        persisted_generations = cast(
            JsonDict, state.session.metadata.get("latest_generations") or {}
        )
        loaded.latest_generations = {
            prompt_id: _GenerationRecord.from_json(cast(JsonDict, record))
            for prompt_id, record in persisted_generations.items()
            if isinstance(record, dict)
        }
        persisted_reward_scores = cast(
            JsonDict, state.session.metadata.get("latest_reward_scores") or {}
        )
        loaded.latest_reward_scores = {
            str(prompt_id): int(score)
            for prompt_id, score in persisted_reward_scores.items()
            if isinstance(score, int)
        }
        persisted_verifier_verdicts = cast(
            JsonDict, state.session.metadata.get("latest_verifier_verdicts") or {}
        )
        loaded.latest_verifier_verdicts = {
            str(prompt_id): str(verdict)
            for prompt_id, verdict in persisted_verifier_verdicts.items()
            if isinstance(verdict, str)
        }
        return loaded

    @staticmethod
    def _persist_generation_cache(
        state: RolloutSessionState, loaded: _LoadedRolloutSession | None
    ) -> None:
        if loaded is None:
            return
        state.session.metadata["latest_generations"] = {
            prompt_id: record.to_json()
            for prompt_id, record in loaded.latest_generations.items()
        }
        state.session.metadata["latest_reward_scores"] = {
            prompt_id: score
            for prompt_id, score in loaded.latest_reward_scores.items()
        }
        state.session.metadata["latest_verifier_verdicts"] = {
            prompt_id: verdict
            for prompt_id, verdict in loaded.latest_verifier_verdicts.items()
        }

    def _sync_runtime_state(self, state: RolloutSessionState) -> None:
        loaded = self.loaded_sessions.get(state.session.session_id)
        if loaded is None:
            self._set_region_state(state, "weights", resident=False, bytes_reserved=0)
            if state.lifecycle_state == "ready":
                state.lifecycle_state = "waiting_for_policy"
            return
        self._set_region_state(
            state,
            "weights",
            resident=True,
            bytes_reserved=loaded.weights_bytes(),
        )
        self._set_region_state(
            state,
            "kv_cache",
            resident=loaded.kv_cache_bytes() > 0,
            bytes_reserved=loaded.kv_cache_bytes(),
        )
        self._set_region_state(
            state,
            "activations",
            resident=loaded.activations_bytes() > 0,
            bytes_reserved=loaded.activations_bytes(),
        )
        self._set_region_state(
            state,
            "routing_cache",
            resident=loaded.routing_cache_bytes() > 0,
            bytes_reserved=loaded.routing_cache_bytes(),
        )
        execution_surface = dict(state.execution_surface)
        execution_surface.update(
            {
                "mode": "native_torch",
                "synthetic": False,
                "device_kind": loaded.device_kind,
                "device_id": loaded.device_name,
                "precision": loaded.precision,
                "torch_version": torch_version(),
                "cuda_available": cuda_available(),
                "max_sequence_length": loaded.max_sequence_length,
            }
        )
        state.execution_surface = execution_surface

    def _require_loaded_session(
        self, session_id: str, state: RolloutSessionState
    ) -> _LoadedRolloutSession:
        loaded = self.loaded_sessions.get(session_id)
        if loaded is None:
            loaded = self._load_runtime_from_inventory(session_id, state)
            self.loaded_sessions[session_id] = loaded
        self._sync_runtime_state(state)
        return loaded

    def release_memory(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self.loaded_sessions.get(state.session.session_id)
        regions = cast(list[object], payload.get("regions") or [])
        for region in regions:
            region_name = str(region)
            if region_name == "weights":
                self._persist_generation_cache(state, loaded)
                self.loaded_sessions.pop(state.session.session_id, None)
                self._set_region_state(state, "weights", resident=False, bytes_reserved=0)
            elif loaded is not None and region_name == "kv_cache":
                loaded.kv_cache_tensors.clear()
            elif loaded is not None and region_name == "activations":
                loaded.activation_tensors.clear()
            elif loaded is not None and region_name == "routing_cache":
                loaded.routing_cache_tensors.clear()
        self._sync_runtime_state(state)
        self._persist_generation_cache(state, loaded)
        self.runtime.persist_rollout_state(state.session.session_id)
        return self.inspect_runtime(state.session.session_id)

    def resume_memory(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        regions = cast(list[object], payload.get("regions") or [])
        if "weights" in {str(region) for region in regions}:
            self.loaded_sessions[state.session.session_id] = self._load_runtime_from_inventory(
                state.session.session_id,
                state,
            )
        loaded = self.loaded_sessions.get(state.session.session_id)
        if loaded is not None:
            if "routing_cache" in {str(region) for region in regions}:
                routing_artifact_id = _optional_string(state.active_routing, "routing_artifact_id")
                if routing_artifact_id is not None:
                    torch_module = require_torch()
                    loaded.routing_cache_tensors = [
                        torch_module.arange(4, dtype=torch_module.int64, device=loaded.device)
                    ]
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(state.session.session_id)
        return self.inspect_runtime(state.session.session_id)

    def start_session(self, payload: RolloutStartSessionPayload) -> JsonDict:
        request = payload.request
        identity = dict(request["identity"])
        config = dict(request["config"])
        actor_device_id = str(identity["actor_device_id"])
        if actor_device_id != str(config["actor_device_id"]):
            raise ValueError(
                "rollout identity actor_device_id does not match runtime config actor_device_id"
            )
        framework = self._framework_name(payload.assets)
        if framework != "pytorch":
            raise ValueError(
                "unsupported rollout framework "
                f"{payload.assets.get('framework')!r}; production rollout requires pytorch"
            )
        binding_id = f"binding-{actor_device_id}"
        actor_mode = str(config["actor_mode"]).strip()
        workload_kind = str(identity["workload_kind"]).strip()
        tokenizer_id = f"zipml-pytorch:{workload_kind}:{actor_mode}"
        session = WorkerSession(
            session_id=f"rollout:{identity['network_id']}:{actor_device_id}",
            runtime_family="rollout",
            model_ref=None,
            metadata={
                "network_id": identity["network_id"],
                "actor_device_id": actor_device_id,
                "role": identity["role"],
                "workload_kind": workload_kind,
                "framework": "pytorch",
                "execution_mode": "native_torch",
            },
            started_at=request.get("started_at"),
        )
        binding = {
            "binding_id": binding_id,
            "tokenizer_id": tokenizer_id,
            "runtime_family": "pytorch-rollout",
        }
        asset_root = Path(str(payload.config["artifact_root"]))
        asset_validation, asset_inventory = self._validate_assets(payload.assets, asset_root)
        state = RolloutSessionState(
            session=session,
            assets=dict(payload.assets),
            config={**config, "artifact_root": str(asset_root)},
            binding=binding,
        )
        state.scheduler = {
            "max_batch_size": max(1, _coerce_int(config, "max_batch_size", 4)),
            "max_concurrent_batches": max(
                1, _coerce_int(config, "max_concurrent_batches", 1)
            ),
            "decode_step_token_budget": max(
                1, _coerce_int(config, "decode_step_token_budget", 32)
            ),
            "overlap_factor_micros": max(
                0, _coerce_int(config, "overlap_factor_micros", 0)
            ),
        }
        state.execution_surface = {
            "mode": "native_torch",
            "synthetic": False,
            "device_kind": None,
            "device_id": None,
            "precision": None,
            "active_weight_version_label": None,
            "failure_mode": asset_validation.get("failure_mode"),
            "asset_validation": asset_validation,
            "torch_version": torch_version(),
            "cuda_available": cuda_available(),
        }
        state.asset_inventory = asset_inventory
        if not torch_is_available():
            raise RuntimeError("torch is required for live pytorch rollout execution")
        self.runtime.sessions[session.session_id] = session
        self.runtime.rollout_sessions[session.session_id] = state
        self.loaded_sessions[session.session_id] = self._load_runtime_from_inventory(
            session.session_id,
            state,
        )
        atomic_json_write(asset_root / "asset_manifest.json", payload.assets.get("manifest", {}))
        atomic_json_write(
            asset_root / "asset_inventory.json",
            {
                "validated": bool(asset_validation.get("validated")),
                "manifest_identity": asset_validation.get("manifest_identity"),
                "assets": asset_inventory,
            },
        )
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(session.session_id)
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_rollout",
            "binding": binding,
        }

    def activate_policy(
        self, session_id: str | None, payload: RolloutActivatePolicyPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self._require_loaded_session(state.session.session_id, state)
        publication = dict(payload.publication)
        state.active_policy = publication
        state.active_routing = dict(payload.routing)
        state.active_weight_version_label = publication.get("weight_version_label")
        state.execution_surface["active_weight_version_label"] = (
            state.active_weight_version_label
        )
        state.execution_surface["failure_mode"] = None
        state.session.model_ref = publication.get("model_version_id")
        state.lifecycle_state = "ready"
        if _optional_string(state.active_routing, "routing_artifact_id") is not None:
            torch_module = require_torch()
            loaded.routing_cache_tensors = [
                torch_module.arange(4, dtype=torch_module.int64, device=loaded.device)
            ]
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(state.session.session_id)
        return {
            "binding": dict(state.binding),
            "active_weight_version_label": state.active_weight_version_label,
        }

    def _resolve_refit_source_path(
        self, loaded: _LoadedRolloutSession, source: JsonDict
    ) -> tuple[Path, bool]:
        source_kind = _optional_string(source, "source_kind")
        if source_kind == "from_disk":
            storage_uri = _optional_string(source, "storage_uri")
            if storage_uri is None:
                raise ValueError("rollout weight refresh from_disk source is missing storage_uri")
            return self._resolve_asset_path(Path("/"), storage_uri), False
        if source_kind == "from_tensor":
            tensor_bundle_id = _optional_string(source, "tensor_bundle_id")
            if tensor_bundle_id is None:
                raise ValueError(
                    "rollout weight refresh from_tensor source is missing tensor_bundle_id"
                )
            return (
                loaded.asset_root / "tensor-bundles" / f"{tensor_bundle_id}.safetensors",
                False,
            )
        if source_kind == "from_distributed":
            update_group_id = _optional_string(source, "update_group_id")
            if update_group_id is None:
                raise ValueError(
                    "rollout weight refresh from_distributed source is missing update_group_id"
                )
            return (
                loaded.asset_root / "distributed" / f"{update_group_id}.safetensors",
                True,
            )
        raise ValueError(f"unsupported rollout weight refresh source_kind {source_kind!r}")

    def refresh_weights(
        self, session_id: str | None, payload: RolloutRefreshWeightsPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self._require_loaded_session(state.session.session_id, state)
        request = dict(payload.request)
        source = cast(JsonDict, request.get("source") or {})
        source_path, routing_cache_resident = self._resolve_refit_source_path(loaded, source)
        if not source_path.exists():
            raise ValueError(f"rollout weight refresh source missing at {source_path}")
        expected_hash = _optional_string(source, "content_hash")
        observed_hash = _sha256(source_path)
        if expected_hash is not None:
            if len(expected_hash) != 64 or any(
                char not in "0123456789abcdef" for char in expected_hash.lower()
            ):
                raise ValueError("rollout weight refresh content_hash must be a 64-byte hex sha256")
            if observed_hash != expected_hash.lower():
                raise ValueError(
                    "rollout weight refresh content hash mismatch: "
                    f"expected {expected_hash}, found {observed_hash}"
                )
        old_policy_model = loaded.policy_model
        old_policy_asset = loaded.policy_asset
        old_weight_label = state.active_weight_version_label
        old_routing_cache = list(loaded.routing_cache_tensors)
        try:
            temp_asset = _ResolvedAsset(
                name="refit_policy_model",
                path=source_path,
                revision_identity=old_policy_asset.revision_identity,
                content_hash=observed_hash,
                metadata={},
                tensor_shapes={},
            )
            _, new_policy_model = self._load_policy_runtime(
                model_config=loaded.model_config,
                asset=temp_asset,
                adapter_asset=None,
                device=loaded.device,
                dtype=loaded.dtype,
            )
            loaded.policy_model = new_policy_model
            loaded.policy_asset = temp_asset
            state.active_weight_version_label = str(request["target_weight_version_label"])
            state.execution_surface["active_weight_version_label"] = (
                state.active_weight_version_label
            )
            flush_cache = bool(request.get("policy", {}).get("flush_cache", False))
            recapture_execution_graph = bool(
                request.get("policy", {}).get("recapture_execution_graph", False)
            )
            if flush_cache:
                loaded.kv_cache_tensors.clear()
                loaded.activation_tensors.clear()
                loaded.routing_cache_tensors.clear()
            if routing_cache_resident:
                torch_module = require_torch()
                loaded.routing_cache_tensors = [
                    torch_module.arange(8, dtype=torch_module.int64, device=loaded.device)
                ]
            if recapture_execution_graph:
                loaded.activation_tensors = [
                    loaded.policy_model.next_logits(
                        [loaded.tokenizer.bos_token_id], loaded.device
                    ).reshape(1, -1)
                ]
            result = {
                "backend_version": self.backend_version(),
                "refreshed_weight_label": state.active_weight_version_label,
                "routing_cache_resident": routing_cache_resident,
            }
        except Exception:
            loaded.policy_model = old_policy_model
            loaded.policy_asset = old_policy_asset
            loaded.routing_cache_tensors = old_routing_cache
            state.active_weight_version_label = old_weight_label
            state.execution_surface["active_weight_version_label"] = old_weight_label
            self._sync_runtime_state(state)
            raise
        state.lifecycle_state = "ready"
        state.active_batch_count = 0
        state.pending_prompt_count = 0
        state.draining = False
        state.refresh_history.append(
            {
                "refit_id": request["refit_id"],
                "policy_sequence": request["policy_sequence"],
                "result": result,
            }
        )
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(state.session.session_id)
        return result

    def _start_generation_state(
        self,
        *,
        loaded: _LoadedRolloutSession,
        prompt: JsonDict,
    ) -> _ActiveGenerationState:
        prompt_token_ids = loaded.tokenizer.encode_prompt(str(prompt["prompt_text"]))
        max_output_tokens = max(1, int(prompt["max_output_tokens"]))
        if len(prompt_token_ids) + max_output_tokens > loaded.max_sequence_length:
            raise ValueError(
                "rollout prompt exceeds model max_sequence_length: "
                f"{len(prompt_token_ids) + max_output_tokens} > {loaded.max_sequence_length}"
            )
        return _ActiveGenerationState(
            prompt_id=str(prompt["prompt_id"]),
            prompt_text=str(prompt["prompt_text"]),
            prompt_token_ids=prompt_token_ids,
            token_ids=list(prompt_token_ids),
            max_output_tokens=max_output_tokens,
            completion_token_ids=[],
            policy_logprob=0.0,
            reference_logprob=0.0,
            policy_cache=None,
            reference_cache=None,
        )

    def _advance_generation_state(
        self,
        *,
        loaded: _LoadedRolloutSession,
        state: _ActiveGenerationState,
        include_reference: bool,
    ) -> None:
        torch_module = require_torch()
        policy_logits, state.policy_cache = loaded.policy_model.next_logits_with_cache(
            state.token_ids,
            loaded.device,
            state.policy_cache,
        )
        loaded.activation_tensors = [policy_logits.reshape(1, -1)]
        policy_log_probs = torch_module.log_softmax(policy_logits.float(), dim=-1)
        next_token_id = int(torch_module.argmax(policy_log_probs).item())
        state.policy_logprob += float(policy_log_probs[next_token_id].item())
        if include_reference:
            if loaded.reference_model is None:
                raise ValueError(
                    "rollout asset reference_model is required for reference logprob capture"
                )
            reference_logits, state.reference_cache = (
                loaded.reference_model.next_logits_with_cache(
                    state.token_ids,
                    loaded.device,
                    state.reference_cache,
                )
            )
            reference_log_probs = torch_module.log_softmax(reference_logits.float(), dim=-1)
            state.reference_logprob += float(reference_log_probs[next_token_id].item())
        state.completion_token_ids.append(next_token_id)
        state.token_ids.append(next_token_id)
        topk = torch_module.topk(policy_log_probs.reshape(-1), k=min(2, policy_log_probs.numel()))
        if int(topk.values.numel()) >= 2:
            state.route_margin = float((topk.values[0] - topk.values[1]).item())
        kv_tensors = state.policy_cache.tensors()
        if state.reference_cache is not None:
            kv_tensors.extend(state.reference_cache.tensors())
        loaded.kv_cache_tensors = kv_tensors

    def _finalize_generation_state(
        self,
        *,
        loaded: _LoadedRolloutSession,
        state: _ActiveGenerationState,
        include_reference: bool,
    ) -> _GenerationRecord:
        completion_text = loaded.tokenizer.decode_completion(state.completion_token_ids)
        return _GenerationRecord(
            completion_token_ids=list(state.completion_token_ids),
            completion_text=completion_text,
            policy_logprob_micros=int(round(state.policy_logprob * 1_000_000.0)),
            reference_logprob_micros=(
                int(round(state.reference_logprob * 1_000_000.0))
                if include_reference
                else None
            ),
        )

    def generate_batch(
        self, session_id: str | None, payload: RolloutGenerateBatchPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self._require_loaded_session(state.session.session_id, state)
        torch_module = require_torch()
        shard = payload.shard
        prompts = payload.prompts
        if shard.get("reference_model_version_id") is not None:
            self._require_inventory_asset(state, "reference_model")
        routing = cast(JsonDict, shard.get("routing_provenance") or {})
        expert_count = _coerce_int(routing, "expert_count", 1)
        scheduler = dict(state.scheduler)
        max_batch_size = max(1, _coerce_int(scheduler, "max_batch_size", 4))
        max_concurrent_batches = max(
            1, _coerce_int(scheduler, "max_concurrent_batches", 1)
        )
        decode_step_token_budget = max(
            1, _coerce_int(scheduler, "decode_step_token_budget", 32)
        )
        overlap_factor_micros = max(
            0, _coerce_int(scheduler, "overlap_factor_micros", 0)
        )
        state.lifecycle_state = "executing_rollout"
        state.pending_prompt_count = len(prompts)
        state.draining = False
        pending_queue = [dict(prompt) for prompt in prompts]
        scheduled_batch_sizes: list[int] = []
        queue_depth_before = len(pending_queue)
        peak_pending_prompt_count = queue_depth_before
        peak_active_batches = 0
        decode_steps = 0
        generated_prompts: list[JsonDict] = []
        actor_compute_ms = 0
        prompt_index = 0
        loaded.clear_transient_tensors()
        while pending_queue:
            batch_target = min(max_batch_size, len(pending_queue))
            current_batch = pending_queue[:batch_target]
            del pending_queue[:batch_target]
            scheduled_batch_sizes.append(len(current_batch))
            state.active_batch_count = min(
                max_concurrent_batches,
                max(1, math.ceil(len(pending_queue) / max_batch_size) + 1),
            )
            peak_active_batches = max(peak_active_batches, state.active_batch_count)
            peak_pending_prompt_count = max(peak_pending_prompt_count, len(pending_queue))
            batch_started = time.perf_counter()
            active_states = [
                self._start_generation_state(loaded=loaded, prompt=prompt)
                for prompt in current_batch
            ]
            include_reference = shard.get("reference_model_version_id") is not None
            while active_states:
                decode_steps += 1
                decode_budget = max(1, decode_step_token_budget)
                next_active_states: list[_ActiveGenerationState] = []
                for active_state in active_states:
                    if decode_budget <= 0:
                        next_active_states.append(active_state)
                        continue
                    self._advance_generation_state(
                        loaded=loaded,
                        state=active_state,
                        include_reference=include_reference,
                    )
                    decode_budget -= 1
                    if active_state.is_finished(loaded.tokenizer.eos_token_id):
                        generation = self._finalize_generation_state(
                            loaded=loaded,
                            state=active_state,
                            include_reference=include_reference,
                        )
                        loaded.latest_generations[active_state.prompt_id] = generation
                        route_instability_event = (
                            expert_count > 1
                            and active_state.route_margin is not None
                            and active_state.route_margin < 0.05
                        )
                        generated_prompts.append(
                            {
                                "prompt_id": active_state.prompt_id,
                                "completion_text": generation.completion_text,
                                "completion_token_ids": list(
                                    generation.completion_token_ids
                                ),
                                "output_token_count": len(generation.completion_token_ids),
                                "policy_logprob_micros": generation.policy_logprob_micros,
                                "reference_logprob_micros": generation.reference_logprob_micros,
                                "route_instability_event": route_instability_event,
                            }
                        )
                        prompt_index += 1
                    else:
                        next_active_states.append(active_state)
                active_states = next_active_states
            batch_elapsed_ms = max(
                1,
                int((time.perf_counter() - batch_started) * 1000.0),
            )
            overlap_discount_ms = (
                (batch_elapsed_ms * overlap_factor_micros) // 1_000_000
                if peak_active_batches > 1
                else 0
            )
            actor_compute_ms += max(1, batch_elapsed_ms - overlap_discount_ms)
            if expert_count > 1:
                loaded.routing_cache_tensors = [
                    torch_module.arange(
                        max(1, prompt_index),
                        dtype=torch_module.int64,
                        device=loaded.device,
                    )
                ]
            state.pending_prompt_count = len(pending_queue)
        state.last_schedule = {
            "queue_depth_before": queue_depth_before,
            "queue_depth_after": len(pending_queue),
            "batch_count": len(scheduled_batch_sizes),
            "scheduled_batch_sizes": scheduled_batch_sizes,
            "peak_pending_prompt_count": peak_pending_prompt_count,
            "peak_active_batches": peak_active_batches,
            "decode_steps": decode_steps,
            "overlap_factor_micros": overlap_factor_micros,
            "max_batch_size": max_batch_size,
            "max_concurrent_batches": max_concurrent_batches,
        }
        state.session.processed_items += len(prompts)
        self._persist_generation_cache(state, loaded)
        state.lifecycle_state = "ready"
        state.active_batch_count = 0
        state.pending_prompt_count = 0
        state.draining = False
        loaded.kv_cache_tensors.clear()
        loaded.activation_tensors.clear()
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(state.session.session_id)
        return {
            "prompts": generated_prompts,
            "actor_compute_ms": actor_compute_ms,
            "scheduler": dict(state.last_schedule),
            "execution": {
                "torch_version": torch_version(),
                "cuda_available": cuda_available(),
                "device_kind": loaded.device_kind,
                "precision": loaded.precision,
            },
        }

    def _sequence_for_prompt(
        self,
        *,
        loaded: _LoadedRolloutSession,
        prompt: JsonDict,
    ) -> list[int]:
        prompt_id = str(prompt["prompt_id"])
        prompt_token_ids = loaded.tokenizer.encode_prompt(str(prompt["prompt_text"]))
        generation = loaded.latest_generations.get(prompt_id)
        if generation is None:
            raise ValueError(
                "rollout reward/verifier inference requires prior generation "
                f"for prompt_id {prompt_id}"
            )
        token_ids = [*prompt_token_ids, *generation.completion_token_ids]
        if len(token_ids) > loaded.max_sequence_length:
            raise ValueError(
                f"rollout generated sequence for prompt_id {prompt_id} exceeds max_sequence_length"
            )
        return token_ids

    def score_reward_batch(
        self, session_id: str | None, payload: RolloutRewardBatchPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self._require_loaded_session(state.session.session_id, state)
        if payload.shard.get("reward_model_version_id") is not None:
            self._require_inventory_asset(state, "reward_model")
            if loaded.reward_model is None:
                raise ValueError("rollout reward_model was not loaded")
        if loaded.reward_model is None:
            return {"results": [], "latency_ms": 0}
        started = time.perf_counter()
        results: list[JsonDict] = []
        for prompt in payload.prompts:
            token_ids = self._sequence_for_prompt(loaded=loaded, prompt=prompt)
            score = loaded.reward_model.score_sequence(token_ids, loaded.device)
            score_micros = int(round(score * 1_000_000.0))
            loaded.latest_reward_scores[str(prompt["prompt_id"])] = score_micros
            results.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "score_micros": score_micros,
                }
            )
        latency_ms = max(1, int((time.perf_counter() - started) * 1000.0))
        self._persist_generation_cache(state, loaded)
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(state.session.session_id)
        return {
            "results": results,
            "latency_ms": latency_ms,
        }

    def verify_batch(
        self, session_id: str | None, payload: RolloutVerifyBatchPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self._require_loaded_session(state.session.session_id, state)
        if payload.shard.get("verifier_model_version_id") is not None:
            self._require_inventory_asset(state, "verifier_model")
            if loaded.verifier_model is None:
                raise ValueError("rollout verifier_model was not loaded")
        if loaded.verifier_model is None:
            return {"results": [], "latency_ms": 0}
        started = time.perf_counter()
        results: list[JsonDict] = []
        for prompt in payload.prompts:
            token_ids = self._sequence_for_prompt(loaded=loaded, prompt=prompt)
            score = loaded.verifier_model.score_sequence(token_ids, loaded.device)
            verdict = "pass" if score >= 0.0 else "reject"
            loaded.latest_verifier_verdicts[str(prompt["prompt_id"])] = verdict
            results.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "verdict": verdict,
                }
            )
        latency_ms = max(1, int((time.perf_counter() - started) * 1000.0))
        self._persist_generation_cache(state, loaded)
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(state.session.session_id)
        return {
            "results": results,
            "latency_ms": latency_ms,
        }

    def build_learner_handoff(
        self, session_id: str | None, payload: RolloutBuildLearnerHandoffPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        loaded = self._require_loaded_session(state.session.session_id, state)
        shard = payload.shard
        prompts = payload.prompts
        policy = cast(JsonDict, shard.get("policy") or {})
        policy_sequence = int(policy["policy_sequence"])
        rollout_shard_id = str(shard["rollout_shard_id"])
        segment_id = str(shard.get("segment_id") or rollout_shard_id)
        replay_trace_id = f"{rollout_shard_id}:{segment_id}:policy-{policy_sequence}"
        routing_provenance = dict(cast(JsonDict, shard.get("routing_provenance") or {}))
        rollout_samples: list[JsonDict] = []
        total_token_count = 0
        for prompt in prompts:
            prompt_id = str(prompt["prompt_id"])
            generation = loaded.latest_generations.get(prompt_id)
            if generation is None:
                raise ValueError(
                    f"rollout learner handoff requires prior generation for prompt_id {prompt_id}"
                )
            reward_score_micros = loaded.latest_reward_scores.get(prompt_id)
            if reward_score_micros is None:
                raise ValueError(
                    f"rollout learner handoff requires prior reward score for prompt_id {prompt_id}"
                )
            verifier_verdict = loaded.latest_verifier_verdicts.get(prompt_id)
            if verifier_verdict is None:
                raise ValueError(
                    f"rollout learner handoff requires prior verifier verdict for prompt_id {prompt_id}"
                )
            route_instability_event = False
            if isinstance(prompt.get("route_instability_event"), bool):
                route_instability_event = bool(prompt["route_instability_event"])
            final_reward_micros = reward_score_micros
            if verifier_verdict == "reject":
                final_reward_micros -= 1_000_000
            if route_instability_event:
                final_reward_micros -= 100_000
            output_token_count = len(generation.completion_token_ids)
            total_token_count += output_token_count
            rollout_samples.append(
                {
                    "prompt_id": prompt_id,
                    "prompt_text": str(prompt["prompt_text"]),
                    "completion_text": generation.completion_text,
                    "completion_token_ids": list(generation.completion_token_ids),
                    "output_token_count": output_token_count,
                    "policy_logprob_micros": generation.policy_logprob_micros,
                    "reference_logprob_micros": generation.reference_logprob_micros,
                    "reward_score_micros": reward_score_micros,
                    "verifier_verdict": verifier_verdict,
                    "route_instability_event": route_instability_event,
                    "final_reward_micros": final_reward_micros,
                }
            )
        replay = {
            "replay_trace_id": replay_trace_id,
            "rollout_shard_id": rollout_shard_id,
            "segment_id": segment_id,
            "rollout_session_id": str(shard["rollout_session_id"]),
            "job_id": str(shard["job_id"]),
            "actor_device_id": str(shard["actor_device_id"]),
            "policy_sequence": policy_sequence,
            "policy_publication_id": str(policy.get("publication_id") or ""),
            "reference_model_version_id": shard.get("reference_model_version_id"),
            "reward_model_version_id": shard.get("reward_model_version_id"),
            "verifier_model_version_id": shard.get("verifier_model_version_id"),
            "routing_provenance": routing_provenance,
            "sample_count": len(rollout_samples),
            "token_count": total_token_count,
            "rollout_samples": rollout_samples,
        }
        self._persist_generation_cache(state, loaded)
        self._sync_runtime_state(state)
        self.runtime.persist_rollout_state(state.session.session_id)
        return {
            "target_policy_sequence": policy_sequence,
            "admitted_replays": [replay],
        }

    def require_session(self, session_id: str | None) -> RolloutSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.rollout_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown rollout session_id {session.session_id}") from exc

    @staticmethod
    def backend_version() -> str:
        return "0.3.0"
