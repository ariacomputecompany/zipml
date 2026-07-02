from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.parse import urlparse

from .common import torch_is_available
from .models import (
    JsonDict,
    RolloutActivatePolicyPayload,
    RolloutGenerateBatchPayload,
    RolloutRefreshWeightsPayload,
    RolloutRewardBatchPayload,
    RolloutSessionState,
    RolloutStartSessionPayload,
    RolloutVerifyBatchPayload,
    WorkerSession,
)
from .torch_ops import cuda_available, torch_version

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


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


class RolloutBackend:
    def __init__(self, runtime: TrainerWorkerRuntime) -> None:
        self.runtime = runtime

    @staticmethod
    def _framework_name(assets: JsonDict) -> str:
        return str(assets.get("framework", "pytorch")).strip().lower()

    @staticmethod
    def _set_region_resident(
        state: RolloutSessionState, region: str, resident: bool
    ) -> None:
        region_state = dict(state.memory_regions.get(region) or {})
        region_state["resident"] = resident
        region_state.setdefault("bytes_reserved", None)
        state.memory_regions[region] = region_state

    def inspect_runtime(self, session_id: str | None) -> JsonDict:
        state = self.require_session(session_id)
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
    def _read_asset_revision_identity(path: Path) -> str | None:
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("revision_identity="):
                    value = line.partition("=")[2].strip()
                    return value or None
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"asset {path} is not UTF-8 readable for rollout fixture validation"
            ) from exc
        return None

    @classmethod
    def _resolve_asset_spec(
        cls, asset_root: Path, asset_name: str, spec: JsonDict
    ) -> JsonDict:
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
        observed_revision_identity = cls._read_asset_revision_identity(path)
        if observed_revision_identity != revision_identity:
            raise ValueError(
                "rollout asset "
                f"{asset_name} revision mismatch: expected {revision_identity}, "
                f"found {observed_revision_identity or 'missing'}"
            )
        return {
            "path": str(path),
            "revision_identity": revision_identity,
        }

    @classmethod
    def _resolve_asset_inventory(cls, assets: JsonDict, asset_root: Path) -> JsonDict:
        manifest = _require_json_dict(assets, "manifest")
        manifest_identity = _optional_string(manifest, "revision_identity")
        if manifest_identity is None:
            raise ValueError("rollout asset manifest missing revision_identity")
        inventory: JsonDict = {
            "manifest_identity": manifest_identity,
            "tokenizer": cls._resolve_asset_spec(
                asset_root, "tokenizer", _require_json_dict(manifest, "tokenizer")
            ),
            "policy_model": cls._resolve_asset_spec(
                asset_root, "policy_model", _require_json_dict(manifest, "policy_model")
            ),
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
            )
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

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def _validate_assets(cls, assets: JsonDict, asset_root: Path) -> tuple[JsonDict, JsonDict]:
        inventory = cls._resolve_asset_inventory(assets, asset_root)
        return cls._asset_validation_from_inventory(inventory), inventory

    def release_memory(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        regions = cast(list[object], payload.get("regions") or [])
        for region in regions:
            self._set_region_resident(state, str(region), False)
        self.runtime.persist_rollout_state(state.session.session_id)
        return self.inspect_runtime(state.session.session_id)

    def resume_memory(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        regions = cast(list[object], payload.get("regions") or [])
        for region in regions:
            self._set_region_resident(state, str(region), True)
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
        binding_id = f"binding-{actor_device_id}"
        actor_mode = str(config["actor_mode"]).strip()
        workload_kind = str(identity["workload_kind"]).strip()
        framework = self._framework_name(payload.assets)
        fixture_backend = framework == "pytorch_test_fixture"
        # Keep the synthetic path opt-in and explicit so the future Linux PyTorch
        # implementation can replace the production branch cleanly without untangling
        # hidden fallback behavior.
        if framework == "pytorch":
            raise ValueError(
                "real PyTorch rollout execution is not implemented in this worker build; "
                "refusing synthetic fallback for the production-selected backend"
            )
        if not fixture_backend:
            raise ValueError(
                "unsupported rollout framework "
                f"{payload.assets.get('framework')!r}; use the real PyTorch backend on Linux "
                "or the explicit pytorch_test_fixture for isolated tests"
            )
        tokenizer_id = f"zipml-pytorch-test-fixture:{workload_kind}:{actor_mode}"
        session = WorkerSession(
            session_id=f"rollout:{identity['network_id']}:{actor_device_id}",
            runtime_family="rollout",
            model_ref=None,
            metadata={
                "network_id": identity["network_id"],
                "actor_device_id": actor_device_id,
                "role": identity["role"],
                "workload_kind": workload_kind,
                "framework": payload.assets.get("framework", "pytorch"),
                "execution_mode": "test_fixture",
            },
            started_at=request.get("started_at"),
        )
        binding = {
            "binding_id": binding_id,
            "tokenizer_id": tokenizer_id,
            "runtime_family": "pytorch-rollout-test-fixture",
        }
        precision = (
            _optional_string(config, "precision")
            or _optional_string(config, "precision_recipe")
            or _optional_string(payload.assets, "precision")
        )
        asset_root = Path(str(payload.config["artifact_root"]))
        asset_validation, asset_inventory = self._validate_assets(payload.assets, asset_root)
        device_kind = "cuda" if torch_is_available() and cuda_available() else "cpu"
        execution_surface = {
            "mode": "test_fixture",
            "synthetic": True,
            "device_kind": device_kind,
            "device_id": actor_device_id,
            "precision": precision,
            "active_weight_version_label": None,
            "failure_mode": asset_validation.get("failure_mode"),
            "asset_validation": asset_validation,
        }
        state = RolloutSessionState(
            session=session,
            assets=dict(payload.assets),
            config=config,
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
        state.execution_surface = execution_surface
        state.asset_inventory = asset_inventory
        self._set_region_resident(state, "weights", False)
        self.runtime.sessions[session.session_id] = session
        self.runtime.rollout_sessions[session.session_id] = state
        self.runtime.persist_rollout_state(session.session_id)
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_rollout_test_fixture",
            "binding": binding,
        }

    def activate_policy(
        self, session_id: str | None, payload: RolloutActivatePolicyPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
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
        self._set_region_resident(state, "weights", True)
        self._set_region_resident(state, "routing_cache", False)
        self.runtime.persist_rollout_state(state.session.session_id)
        return {
            "binding": dict(state.binding),
            "active_weight_version_label": state.active_weight_version_label,
        }

    def refresh_weights(
        self, session_id: str | None, payload: RolloutRefreshWeightsPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        request = dict(payload.request)
        source = cast(JsonDict, request.get("source") or {})
        source_kind = _optional_string(source, "source_kind")
        if source_kind == "from_disk":
            storage_uri = _optional_string(source, "storage_uri")
            if storage_uri is None:
                raise ValueError("rollout weight refresh from_disk source is missing storage_uri")
            source_path = self._resolve_asset_path(Path("/"), storage_uri)
            if not source_path.exists():
                raise ValueError(f"rollout weight refresh source missing at {source_path}")
            expected_hash = _optional_string(source, "content_hash")
            if expected_hash is not None and len(expected_hash) == 64 and all(
                char in "0123456789abcdef" for char in expected_hash.lower()
            ):
                observed_hash = self._sha256(source_path)
                if observed_hash != expected_hash:
                    raise ValueError(
                        "rollout weight refresh content hash mismatch: "
                        f"expected {expected_hash}, found {observed_hash}"
                    )
        state.active_weight_version_label = str(request["target_weight_version_label"])
        state.execution_surface["active_weight_version_label"] = (
            state.active_weight_version_label
        )
        flush_cache = bool(request.get("policy", {}).get("flush_cache", False))
        recapture_execution_graph = bool(
            request.get("policy", {}).get("recapture_execution_graph", False)
        )
        if flush_cache:
            self._set_region_resident(state, "kv_cache", False)
            self._set_region_resident(state, "activations", False)
            self._set_region_resident(state, "routing_cache", False)
        # Preserve the refit result contract so the real backend can later replace this
        # fixture bookkeeping with actual weight materialization without changing the RPC shape.
        result = {
            "backend_version": self.backend_version(),
            "refreshed_weight_label": state.active_weight_version_label,
            "routing_cache_resident": request.get("source", {}).get("source_kind")
            == "from_distributed",
        }
        self._set_region_resident(state, "weights", True)
        self._set_region_resident(
            state, "routing_cache", bool(result["routing_cache_resident"])
        )
        self._set_region_resident(state, "activations", recapture_execution_graph)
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
        self.runtime.persist_rollout_state(state.session.session_id)
        return result

    def generate_batch(
        self, session_id: str | None, payload: RolloutGenerateBatchPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        shard = payload.shard
        if shard.get("reference_model_version_id") is not None:
            self._require_inventory_asset(state, "reference_model")
        prompts = payload.prompts
        generated_prompts: list[JsonDict] = []
        token_count = 0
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
        self._set_region_resident(state, "kv_cache", True)
        self._set_region_resident(state, "activations", True)
        self._set_region_resident(state, "weights", True)
        self._set_region_resident(
            state,
            "routing_cache",
            bool(routing.get("routing_artifact_id")) or expert_count > 1,
        )
        pending_queue = [dict(prompt) for prompt in prompts]
        scheduled_batch_sizes: list[int] = []
        queue_depth_before = len(pending_queue)
        peak_pending_prompt_count = queue_depth_before
        peak_active_batches = 0
        decode_steps = 0
        actor_compute_ms = 0
        prompt_index = 0
        while pending_queue:
            batch_target = min(max_batch_size, len(pending_queue))
            current_batch = pending_queue[:batch_target]
            del pending_queue[:batch_target]
            scheduled_batch_sizes.append(len(current_batch))
            # The fixture scheduler preserves the worker-owned queue/batch contract that the
            # Linux PyTorch implementation should keep while replacing this synthetic compute
            # model with real decode-step admission, overlap, and backpressure behavior.
            state.active_batch_count = min(
                max_concurrent_batches,
                max(1, math.ceil(len(pending_queue) / max_batch_size) + 1),
            )
            peak_active_batches = max(peak_active_batches, state.active_batch_count)
            peak_pending_prompt_count = max(peak_pending_prompt_count, len(pending_queue))
            batch_token_count = 0
            for prompt in current_batch:
                input_token_count = int(prompt["input_token_count"])
                output_token_count = int(prompt["max_output_tokens"])
                token_count += input_token_count + output_token_count
                batch_token_count += input_token_count + output_token_count
                # Preserve the completion/logprob payload contract for the future model-backed
                # implementation. The Linux execution pass should replace these formulas with
                # actual token generation and forward-pass logprob capture.
                base_logprob = -((input_token_count * 137) + (output_token_count * 97))
                route_bias = expert_count * 11
                policy_logprob_micros = base_logprob - route_bias - prompt_index
                reference_logprob_micros: int | None = None
                if shard.get("reference_model_version_id") is not None:
                    reference_logprob_micros = policy_logprob_micros - 23
                route_instability_event = (
                    expert_count > 1
                    and prompt_index + 1 == len(prompts)
                    and len(prompts) % 2 == 1
                )
                generated_prompts.append(
                    {
                        "prompt_id": prompt["prompt_id"],
                        "completion_text": (
                            f"[{state.binding['runtime_family']}:{state.binding['tokenizer_id']}] "
                            f"{prompt['prompt_text']} => {output_token_count} tokens "
                            f"@policy {shard['policy']['policy_sequence']}"
                        ),
                        "output_token_count": output_token_count,
                        "policy_logprob_micros": policy_logprob_micros,
                        "reference_logprob_micros": reference_logprob_micros,
                        "route_instability_event": route_instability_event,
                    }
                )
                prompt_index += 1
                decode_steps += max(1, math.ceil(output_token_count / decode_step_token_budget))
            batch_compute_ms = math.ceil((batch_token_count * 1000) / 1500) + expert_count
            overlap_discount_ms = (
                (batch_compute_ms * overlap_factor_micros) // 1_000_000
                if peak_active_batches > 1
                else 0
            )
            actor_compute_ms += max(1, batch_compute_ms - overlap_discount_ms)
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
        state.lifecycle_state = "ready"
        state.active_batch_count = 0
        state.pending_prompt_count = 0
        state.draining = False
        self._set_region_resident(state, "kv_cache", False)
        self._set_region_resident(state, "activations", False)
        self.runtime.persist_rollout_state(state.session.session_id)
        resolved_torch_version: str | None = None
        resolved_cuda_available = False
        if torch_is_available():
            resolved_torch_version = torch_version()
            resolved_cuda_available = cuda_available()
        return {
            "prompts": generated_prompts,
            "actor_compute_ms": actor_compute_ms,
            "scheduler": dict(state.last_schedule),
            "execution": {
                "torch_version": resolved_torch_version,
                "cuda_available": resolved_cuda_available,
            },
        }

    def score_reward_batch(
        self, session_id: str | None, payload: RolloutRewardBatchPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        shard = payload.shard
        if shard.get("reward_model_version_id") is not None:
            self._require_inventory_asset(state, "reward_model")
        routing = cast(JsonDict, shard.get("routing_provenance") or {})
        expert_count = _coerce_int(routing, "expert_count", 1)
        # Preserve the reward RPC shape for the future reward-model execution path.
        return {
            "results": [
                {
                    "prompt_id": prompt["prompt_id"],
                    "score_micros": int(prompt["input_token_count"]) * 1000
                    + int(prompt["max_output_tokens"]) * 250
                    + expert_count * 100,
                }
                for prompt in payload.prompts
            ],
            "latency_ms": 9,
        }

    def verify_batch(
        self, session_id: str | None, payload: RolloutVerifyBatchPayload
    ) -> JsonDict:
        state = self.require_session(session_id)
        if payload.shard.get("verifier_model_version_id") is not None:
            self._require_inventory_asset(state, "verifier_model")
        # Preserve the verifier RPC shape for the future verifier-model execution path.
        return {
            "results": [
                {
                    "prompt_id": prompt["prompt_id"],
                    "verdict": "reject"
                    if "unsafe" in str(prompt["prompt_text"])
                    else "pass",
                }
                for prompt in payload.prompts
            ],
            "latency_ms": 11,
        }

    def require_session(self, session_id: str | None) -> RolloutSessionState:
        session = self.runtime.require_session(session_id)
        try:
            return self.runtime.rollout_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown rollout session_id {session.session_id}") from exc

    @staticmethod
    def backend_version() -> str:
        return "0.2.0"
