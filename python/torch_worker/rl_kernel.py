from __future__ import annotations

import math
from typing import Any

from .common import torch_is_available
from .models import JsonDict, RlSessionState, RlUpdateSummary
from .torch_ops import torch_module


class RlKernel:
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
    ) -> RlUpdateSummary:
        if torch_is_available():
            return self._summarize_batch_tensorized(
                state,
                update_id,
                samples,
                admitted_replay_count,
                optimizer_step,
                optimizer_steps_applied,
                value_bias,
            )
        return self._summarize_batch_scalar(
            state,
            update_id,
            samples,
            admitted_replay_count,
            optimizer_step,
            optimizer_steps_applied,
            value_bias,
        )

    def _summarize_batch_tensorized(
        self,
        state: RlSessionState,
        update_id: str,
        samples: list[JsonDict],
        admitted_replay_count: int,
        optimizer_step: int,
        optimizer_steps_applied: int,
        value_bias: float,
    ) -> RlUpdateSummary:
        torch = torch_module()
        rewards = torch.tensor([float(sample["reward"]) for sample in samples], dtype=torch.float32)
        value_targets = torch.tensor(
            [float(sample["value_target"]) for sample in samples],
            dtype=torch.float32,
        )
        kl_proxy = torch.tensor(
            [float(sample["kl_proxy"]) for sample in samples],
            dtype=torch.float32,
        )
        entropy_proxy = torch.tensor(
            [float(sample["entropy_proxy"]) for sample in samples],
            dtype=torch.float32,
        )
        importance_weights = torch.tensor(
            [float(sample["importance_weight"]) for sample in samples],
            dtype=torch.float32,
        )

        reward_mean = float(rewards.mean().item()) if len(samples) > 0 else 0.0
        reward_stddev = (
            float(rewards.std(unbiased=False).item()) if len(samples) > 1 else 0.0
        )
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

        clipped_weights = torch.clamp(importance_weights, 1.0 - clip, 1.0 + clip)
        if state.config["algorithm"] == "ppo":
            advantages = (rewards - reward_mean) / advantage_denominator
            policy_loss = -advantages * clipped_weights
            value_loss = value_coef * torch.square(value_targets - float(value_bias))
        else:
            group_means = self.group_mean_rewards(samples)
            grouped_rewards = torch.tensor(
                [group_means.get(str(sample["replay_trace_id"]), reward_mean) for sample in samples],
                dtype=torch.float32,
            )
            advantages = (rewards - grouped_rewards) / advantage_denominator
            policy_loss = -advantages * clipped_weights
            value_loss = value_coef * 0.5 * torch.abs(value_targets - float(value_bias))

        kl_penalty = kl_coef * kl_proxy
        entropy_bonus = entropy_coef * entropy_proxy
        count = max(len(samples), 1)
        policy_loss_mean = float(policy_loss.mean().item())
        value_loss_mean = float(value_loss.mean().item())
        kl_penalty_mean = float(kl_penalty.mean().item())
        entropy_bonus_mean = float(entropy_bonus.mean().item())
        normalized_advantage_mean = float(advantages.mean().item())
        importance_weight_mean = float(importance_weights.mean().item())
        off_policy_corrections = int(
            torch.count_nonzero(torch.abs(importance_weights - clipped_weights) > 1e-12).item()
        )
        gradient_norm = math.sqrt(abs(policy_loss_mean) + value_loss_mean + kl_penalty_mean)
        clipped_gradient_norm = min(
            gradient_norm,
            self.micros_to_unit_positive(int(state.config["max_grad_norm_micros"])),
        )
        return RlUpdateSummary(
            update_id=update_id,
            algorithm=str(state.config["algorithm"]),
            optimizer_step=optimizer_step,
            optimizer_steps_applied=optimizer_steps_applied,
            admitted_replay_count=admitted_replay_count,
            sample_count=count if samples else 0,
            minibatch_count=minibatch_count,
            effective_learning_rate=effective_learning_rate,
            policy_loss=policy_loss_mean,
            value_loss=value_loss_mean,
            kl_penalty=kl_penalty_mean,
            entropy_bonus=entropy_bonus_mean,
            reward_mean=reward_mean,
            reward_stddev=reward_stddev,
            normalized_advantage_mean=normalized_advantage_mean,
            importance_weight_mean=importance_weight_mean,
            gradient_norm=gradient_norm,
            clipped_gradient_norm=clipped_gradient_norm,
            value_bias=value_bias,
            off_policy_corrections=off_policy_corrections,
        )

    def _summarize_batch_scalar(
        self,
        state: RlSessionState,
        update_id: str,
        samples: list[JsonDict],
        admitted_replay_count: int,
        optimizer_step: int,
        optimizer_steps_applied: int,
        value_bias: float,
    ) -> RlUpdateSummary:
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
        return RlUpdateSummary(
            update_id=update_id,
            algorithm=algorithm,
            optimizer_step=optimizer_step,
            optimizer_steps_applied=optimizer_steps_applied,
            admitted_replay_count=admitted_replay_count,
            sample_count=len(samples),
            minibatch_count=minibatch_count,
            effective_learning_rate=effective_learning_rate,
            policy_loss=policy_loss,
            value_loss=value_loss,
            kl_penalty=kl_penalty,
            entropy_bonus=entropy_bonus,
            reward_mean=reward_mean,
            reward_stddev=reward_stddev,
            normalized_advantage_mean=normalized_advantage_mean,
            importance_weight_mean=importance_weight_mean,
            gradient_norm=gradient_norm,
            clipped_gradient_norm=clipped_gradient_norm,
            value_bias=value_bias,
            off_policy_corrections=off_policy_corrections,
        )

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
