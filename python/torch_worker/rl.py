from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .common import atomic_json_write, utc_now
from .models import JsonDict, RlSessionState, WorkerSession

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


class RlBackend:
    def __init__(self, runtime: "TrainerWorkerRuntime") -> None:
        self.runtime = runtime

    def start_session(self, payload: JsonDict) -> JsonDict:
        request = payload["request"]
        identity = request["identity"]
        config = payload["config"]
        assets = payload["assets"]
        job = identity["job"]
        if job["model_version_id"] != assets["model_version_id"]:
            raise ValueError(
                f"native rl assets model {assets['model_version_id']} does not match job model {job['model_version_id']}"
            )
        if job.get("adapter_version_id") != assets.get("adapter_version_id"):
            raise ValueError(
                f"native rl assets adapter {assets.get('adapter_version_id')} does not match job adapter {job.get('adapter_version_id')}"
            )
        artifact_root = Path(config["artifact_root"])
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "publications").mkdir(parents=True, exist_ok=True)
        session = WorkerSession(
            session_id=f"native-rl:{job['job_id']}:{identity['assignment']['device_id']}",
            runtime_family="rl",
            model_ref=job["model_version_id"],
            metadata={},
            started_at=utc_now(),
        )
        snapshot = {
            "session_id": session.session_id,
            "job_id": job["job_id"],
            "policy_sequence": 0,
            "optimizer_step": 0,
            "published_policy_count": 0,
            "processed_replay_count": 0,
            "processed_sample_count": 0,
            "processed_token_count": 0,
            "running_reward_mean": 0.0,
            "running_reward_variance": 0.0,
            "running_kl_mean": 0.0,
            "value_bias": 0.0,
            "optimizer_momentum": 0.0,
            "loss_scale": float(config["initial_loss_scale"]),
            "last_backend_state_reference": f"native-rl://{session.session_id}/boot",
            "last_checkpoint_id": None,
            "last_update": None,
            "published_policy_ids": [],
        }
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

    def restore_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload["checkpoint"]
        state_ref = checkpoint["backend_state_reference"]
        if state_ref in state.checkpoints:
            persisted = copy.deepcopy(state.checkpoints[state_ref])
        else:
            bundle_path = (
                Path(state.config["artifact_root"])
                / "checkpoints"
                / checkpoint["record"]["checkpoint_id"]
                / "state.json"
            )
            persisted = self._read_json(bundle_path)
        if persisted["backend_state_reference"] != state_ref:
            raise ValueError(
                f"checkpoint {checkpoint['record']['checkpoint_id']} backend reference drifted from {state_ref} to {persisted['backend_state_reference']}"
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
                f"checkpoint {checkpoint['record']['checkpoint_id']} assets do not match current native rl backend assets"
            )
        state.snapshot = copy.deepcopy(persisted["snapshot"])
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

    def run_update(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        request = payload["request"]
        admitted_replays = request["admitted_replays"]
        samples = self.replays_to_samples(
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
        current_optimizer_step = int(state.snapshot["optimizer_step"])
        current_value_bias = float(state.snapshot["value_bias"])
        minibatch_count = max(1, math.ceil(len(samples) / minibatch_target_samples))
        optimizer_steps_applied = max(
            1, math.ceil(minibatch_count / gradient_accumulation_steps)
        )
        next_optimizer_step = current_optimizer_step + optimizer_steps_applied
        summary = self.summarize_batch(
            state,
            request["update_id"],
            samples,
            len(admitted_replays),
            next_optimizer_step,
            optimizer_steps_applied,
            current_value_bias,
        )
        effective_learning_rate = float(summary["effective_learning_rate"])
        snapshot = state.snapshot
        snapshot["optimizer_momentum"] = (
            snapshot["optimizer_momentum"] * (1.0 - effective_learning_rate)
            + summary["clipped_gradient_norm"] * effective_learning_rate
        )
        snapshot["value_bias"] = (
            snapshot["value_bias"] * (1.0 - effective_learning_rate)
            + summary["reward_mean"] * effective_learning_rate
        )
        snapshot["running_reward_mean"] = (
            snapshot["running_reward_mean"] * 0.7 + summary["reward_mean"] * 0.3
        )
        snapshot["running_reward_variance"] = (
            snapshot["running_reward_variance"] * 0.7
            + (summary["reward_stddev"] ** 2) * 0.3
        )
        snapshot["running_kl_mean"] = (
            snapshot["running_kl_mean"] * 0.7 + summary["kl_penalty"] * 0.3
        )
        snapshot["loss_scale"] = max(
            snapshot["loss_scale"] * (1.0 - effective_learning_rate), 1.0
        ) + summary["entropy_bonus"] * effective_learning_rate
        snapshot["optimizer_step"] = next_optimizer_step
        snapshot["policy_sequence"] = int(request["target_policy_sequence"])
        snapshot["processed_replay_count"] += len(admitted_replays)
        snapshot["processed_sample_count"] += len(samples)
        snapshot["processed_token_count"] += sum(
            int(replay["token_count"]) for replay in admitted_replays
        )
        state.session.processed_items = int(snapshot["processed_sample_count"])
        state.session.optimizer_step = next_optimizer_step
        summary["value_bias"] = snapshot["value_bias"]
        snapshot["last_backend_state_reference"] = (
            f"native-rl://{state.session.session_id}/policy-"
            f"{request['target_policy_sequence']}/step-{next_optimizer_step}"
        )
        snapshot["last_update"] = summary
        return {
            "committed_step": next_optimizer_step,
            "backend_state_reference": snapshot["last_backend_state_reference"],
            "applied_replay_trace_ids": [
                replay["replay_trace_id"] for replay in admitted_replays
            ],
        }

    def write_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload["checkpoint"]
        bundle = {
            "checkpoint_id": checkpoint["record"]["checkpoint_id"],
            "session_id": state.session.session_id,
            "backend_state_reference": checkpoint["backend_state_reference"],
            "job_id": state.snapshot["job_id"],
            "model_version_id": state.assets["model_version_id"],
            "adapter_version_id": state.assets.get("adapter_version_id"),
            "reference_model_version_id": state.assets.get("reference_model_version_id"),
            "reward_model_version_id": state.assets.get("reward_model_version_id"),
            "verifier_model_version_id": state.assets.get("verifier_model_version_id"),
            "policy_sequence": checkpoint["policy_sequence"],
            "optimizer_step": checkpoint["committed_step"],
            "snapshot": copy.deepcopy(state.snapshot),
        }
        directory = (
            Path(state.config["artifact_root"])
            / "checkpoints"
            / checkpoint["record"]["checkpoint_id"]
        )
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json_write(directory / "state.json", bundle)
        state.checkpoints[checkpoint["backend_state_reference"]] = copy.deepcopy(bundle)
        state.snapshot["last_checkpoint_id"] = checkpoint["record"]["checkpoint_id"]
        state.snapshot["last_backend_state_reference"] = checkpoint[
            "backend_state_reference"
        ]
        state.session.checkpoint_path = str(directory / "state.json")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint["record"]["checkpoint_id"],
            "checkpoint_path": state.session.checkpoint_path,
        }

    def publish_policy(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        publication = payload["publication"]
        state.snapshot["policy_sequence"] = int(publication["policy"]["sequence"])
        state.snapshot["published_policy_count"] += 1
        state.snapshot["published_policy_ids"].append(publication["publication_id"])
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
        return publication

    def require_session(self, session_id: str | None) -> RlSessionState:
        session = self.runtime._require_session(session_id)
        try:
            return self.runtime.rl_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown rl session_id {session.session_id}") from exc

    def replays_to_samples(
        self,
        admitted_replays: list[JsonDict],
        target_policy_sequence: int,
        off_policy_clip_micros: int,
    ) -> list[JsonDict]:
        samples: list[JsonDict] = []
        for replay in admitted_replays:
            samples.extend(
                self.samples_from_metadata(
                    replay, target_policy_sequence, off_policy_clip_micros
                )
            )
        return samples

    def samples_from_metadata(
        self,
        replay: JsonDict,
        target_policy_sequence: int,
        off_policy_clip_micros: int,
    ) -> list[JsonDict]:
        synthetic_count = max(1, min(int(replay["sample_count"]), 8))
        reward_seed = self.stable_fraction(replay["content_hash"])
        base_reward = ((reward_seed * 2.0) - 1.0) + (
            1.0 if replay.get("reward_model_version_id") is not None else 0.0
        )
        value_target = (int(replay["token_count"]) / max(int(replay["sample_count"]), 1)) / 128.0
        kl_proxy = int(replay["max_logprob_drift_micros"]) / 1_000_000.0 + (
            target_policy_sequence * 0.0
        )
        off_policy_clip = self.micros_to_unit_positive(off_policy_clip_micros)
        importance_weight = max(
            1.0 - off_policy_clip,
            min(1.0 + off_policy_clip, 1.0 - min(kl_proxy * 0.1, 0.5)),
        )
        result: list[JsonDict] = []
        for index in range(synthetic_count):
            jitter = self.stable_fraction(f"{replay['replay_trace_id']}:{index}") - 0.5
            result.append(
                {
                    "replay_trace_id": replay["replay_trace_id"],
                    "reward": base_reward + jitter,
                    "value_target": value_target + (jitter * 0.1),
                    "kl_proxy": kl_proxy,
                    "entropy_proxy": 0.15 + ((int(replay["sample_count"]) % 5) * 0.01),
                    "importance_weight": importance_weight,
                }
            )
        return result

    def summarize_batch(
        self,
        state: RlSessionState,
        update_id: str,
        samples: list[JsonDict],
        admitted_replay_count: int,
        optimizer_step: int,
        optimizer_steps_applied: int,
        value_bias: float,
    ) -> JsonDict:
        reward_mean = self.mean(sample["reward"] for sample in samples)
        reward_stddev = self.stddev((sample["reward"] for sample in samples), reward_mean)
        advantage_denominator = max(
            reward_stddev,
            self.micros_to_unit_positive(
                int(state.config["reward_normalization_epsilon_micros"])
            ),
        )
        minibatch_count = max(
            1,
            math.ceil(len(samples) / max(1, int(state.config["minibatch_target_samples"]))),
        )
        clip = self.micros_to_unit_positive(int(state.config["clip_range_micros"]))
        value_coef = self.micros_to_unit_positive(
            int(state.config["value_loss_coef_micros"])
        )
        kl_coef = self.micros_to_unit_positive(int(state.config["kl_coef_micros"]))
        entropy_coef = self.micros_to_unit_positive(
            int(state.config["entropy_coef_micros"])
        )
        effective_learning_rate = self.micros_to_unit_positive(
            int(state.config["learning_rate_micros"])
        ) / max(1, int(state.config["gradient_accumulation_steps"]))

        policy_loss = 0.0
        value_loss = 0.0
        kl_penalty = 0.0
        entropy_bonus = 0.0
        normalized_advantage_mean = 0.0
        importance_weight_mean = 0.0
        off_policy_corrections = 0
        algorithm = state.config["algorithm"]

        grouped = self.group_mean_rewards(samples) if algorithm == "grpo" else {}
        for sample in samples:
            clipped_weight = max(
                1.0 - clip, min(1.0 + clip, sample["importance_weight"])
            )
            if algorithm == "ppo":
                advantage = (sample["reward"] - reward_mean) / advantage_denominator
                policy_loss += -advantage * clipped_weight
                value_loss += value_coef * ((sample["value_target"] - value_bias) ** 2)
            else:
                group_mean = grouped.get(sample["replay_trace_id"], reward_mean)
                advantage = (sample["reward"] - group_mean) / advantage_denominator
                policy_loss += -advantage * clipped_weight
                value_loss += value_coef * 0.5 * abs(sample["value_target"] - value_bias)
            kl_penalty += kl_coef * sample["kl_proxy"]
            entropy_bonus += entropy_coef * sample["entropy_proxy"]
            normalized_advantage_mean += advantage
            importance_weight_mean += sample["importance_weight"]
            if abs(sample["importance_weight"] - clipped_weight) > 1e-12:
                off_policy_corrections += 1

        count = max(len(samples), 1)
        policy_loss /= count
        value_loss /= count
        kl_penalty /= count
        entropy_bonus /= count
        normalized_advantage_mean /= count
        importance_weight_mean /= count
        gradient_norm = math.sqrt(abs(policy_loss) + value_loss + kl_penalty)
        clipped_gradient_norm = min(
            gradient_norm,
            self.micros_to_unit_positive(int(state.config["max_grad_norm_micros"])),
        )
        return {
            "update_id": update_id,
            "algorithm": algorithm,
            "optimizer_step": optimizer_step,
            "optimizer_steps_applied": optimizer_steps_applied,
            "admitted_replay_count": admitted_replay_count,
            "sample_count": len(samples),
            "minibatch_count": minibatch_count,
            "effective_learning_rate": effective_learning_rate,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "kl_penalty": kl_penalty,
            "entropy_bonus": entropy_bonus,
            "reward_mean": reward_mean,
            "reward_stddev": reward_stddev,
            "normalized_advantage_mean": normalized_advantage_mean,
            "importance_weight_mean": importance_weight_mean,
            "gradient_norm": gradient_norm,
            "clipped_gradient_norm": clipped_gradient_norm,
            "value_bias": value_bias,
            "off_policy_corrections": off_policy_corrections,
        }

    @staticmethod
    def stable_fraction(value: str) -> float:
        acc = 0
        for byte in value.encode("utf-8"):
            acc = ((acc * 131) + byte + 17) & 0xFFFFFFFFFFFFFFFF
        return (acc % 10000) / 10000.0

    @staticmethod
    def micros_to_unit_positive(micros: int) -> float:
        return micros / 1_000_000.0

    @staticmethod
    def mean(values: Any) -> float:
        materialized = list(values)
        if not materialized:
            return 0.0
        return sum(materialized) / len(materialized)

    @staticmethod
    def stddev(values: Any, mean: float) -> float:
        materialized = list(values)
        if len(materialized) <= 1:
            return 0.0
        return math.sqrt(sum((value - mean) ** 2 for value in materialized) / len(materialized))

    @staticmethod
    def group_mean_rewards(samples: list[JsonDict]) -> dict[str, float]:
        grouped: dict[str, tuple[float, int]] = {}
        for sample in samples:
            total, count = grouped.get(sample["replay_trace_id"], (0.0, 0))
            grouped[sample["replay_trace_id"]] = (total + sample["reward"], count + 1)
        return {
            replay_trace_id: total / count
            for replay_trace_id, (total, count) in grouped.items()
        }

    @staticmethod
    def _read_json(path: Path) -> JsonDict:
        return dict(__import__("json").loads(path.read_text(encoding="utf-8")))
