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
        policy_params = torch.tensor(state.policy_params, dtype=torch.float32)
        value_params = torch.tensor(state.value_params, dtype=torch.float32)
        policy_first_moment = torch.tensor(state.policy_first_moment, dtype=torch.float32)
        policy_second_moment = torch.tensor(state.policy_second_moment, dtype=torch.float32)
        value_first_moment = torch.tensor(state.value_first_moment, dtype=torch.float32)
        value_second_moment = torch.tensor(state.value_second_moment, dtype=torch.float32)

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
        policy_features = torch.stack(
            (
                rewards,
                value_targets,
                kl_proxy,
                torch.ones_like(rewards),
            ),
            dim=1,
        )
        value_features = torch.stack(
            (
                value_targets,
                kl_proxy,
                torch.ones_like(value_targets),
            ),
            dim=1,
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
        gradient_accumulation_steps = max(1, int(state.config["gradient_accumulation_steps"]))
        minibatch_target_samples = max(1, int(state.config["minibatch_target_samples"]))

        group_means = self.group_mean_rewards(samples) if state.config["algorithm"] == "grpo" else {}
        grouped_rewards = torch.tensor(
            [group_means.get(str(sample["replay_trace_id"]), reward_mean) for sample in samples],
            dtype=torch.float32,
        )
        policy_loss_acc = 0.0
        value_loss_acc = 0.0
        kl_penalty_acc = 0.0
        entropy_bonus_acc = 0.0
        normalized_advantage_acc = 0.0
        importance_weight_acc = 0.0
        off_policy_corrections = 0
        minibatch_counter = 0
        optimizer_steps_applied_actual = 0
        policy_grad_accum = torch.zeros_like(policy_params)
        value_grad_accum = torch.zeros_like(value_params)

        for start in range(0, len(samples), minibatch_target_samples):
            end = min(start + minibatch_target_samples, len(samples))
            batch_rewards = rewards[start:end]
            batch_value_targets = value_targets[start:end]
            batch_kl = kl_proxy[start:end]
            batch_entropy = entropy_proxy[start:end]
            batch_importance = importance_weights[start:end]
            batch_policy_features = policy_features[start:end]
            batch_value_features = value_features[start:end]
            batch_grouped_rewards = grouped_rewards[start:end]

            policy_param_var = policy_params.detach().clone().requires_grad_(True)
            value_param_var = value_params.detach().clone().requires_grad_(True)
            policy_scores = batch_policy_features @ policy_param_var
            value_predictions = batch_value_features @ value_param_var
            policy_ratio = batch_importance * torch.exp(0.05 * torch.tanh(policy_scores))
            clipped_weights = torch.clamp(policy_ratio, 1.0 - clip, 1.0 + clip)

            if state.config["algorithm"] == "ppo":
                advantages = (batch_rewards - reward_mean) / advantage_denominator
                policy_loss = -advantages * clipped_weights
                value_loss = value_coef * torch.square(value_predictions - batch_value_targets)
            else:
                advantages = (batch_rewards - batch_grouped_rewards) / advantage_denominator
                policy_loss = -advantages * clipped_weights
                value_loss = value_coef * 0.5 * torch.abs(value_predictions - batch_value_targets)

            kl_penalty = kl_coef * (batch_kl + (0.01 * torch.abs(policy_scores)))
            entropy_signal = torch.sigmoid(policy_scores)
            entropy_bonus = entropy_coef * (
                batch_entropy + (entropy_signal * (1.0 - entropy_signal))
            )
            total_loss = (
                policy_loss.mean()
                + value_loss.mean()
                + kl_penalty.mean()
                - entropy_bonus.mean()
            )
            total_loss.backward()
            if policy_param_var.grad is None or value_param_var.grad is None:
                raise ValueError("rl tensor path did not produce gradients")
            policy_grad_accum = policy_grad_accum + policy_param_var.grad.detach()
            value_grad_accum = value_grad_accum + value_param_var.grad.detach()
            minibatch_counter += 1
            policy_loss_acc += float(policy_loss.mean().item())
            value_loss_acc += float(value_loss.mean().item())
            kl_penalty_acc += float(kl_penalty.mean().item())
            entropy_bonus_acc += float(entropy_bonus.mean().item())
            normalized_advantage_acc += float(advantages.mean().item())
            importance_weight_acc += float(policy_ratio.mean().item())
            off_policy_corrections += int(
                torch.count_nonzero(torch.abs(policy_ratio - clipped_weights) > 1e-12).item()
            )

            if (
                minibatch_counter % gradient_accumulation_steps == 0
                or end == len(samples)
            ):
                scale = float(min(gradient_accumulation_steps, minibatch_counter))
                policy_grad = policy_grad_accum / scale
                value_grad = value_grad_accum / scale
                policy_first_moment = (0.9 * policy_first_moment) + (0.1 * policy_grad)
                policy_second_moment = (0.999 * policy_second_moment) + (
                    0.001 * torch.square(policy_grad)
                )
                value_first_moment = (0.9 * value_first_moment) + (0.1 * value_grad)
                value_second_moment = (0.999 * value_second_moment) + (
                    0.001 * torch.square(value_grad)
                )
                step_index = optimizer_steps_applied_actual + 1
                policy_m_hat = policy_first_moment / (1.0 - (0.9**step_index))
                policy_v_hat = policy_second_moment / (1.0 - (0.999**step_index))
                value_m_hat = value_first_moment / (1.0 - (0.9**step_index))
                value_v_hat = value_second_moment / (1.0 - (0.999**step_index))
                policy_params = policy_params - (
                    effective_learning_rate
                    * policy_m_hat
                    / (torch.sqrt(policy_v_hat) + 1e-8)
                )
                value_params = value_params - (
                    effective_learning_rate
                    * value_m_hat
                    / (torch.sqrt(value_v_hat) + 1e-8)
                )
                policy_grad_accum = torch.zeros_like(policy_grad_accum)
                value_grad_accum = torch.zeros_like(value_grad_accum)
                optimizer_steps_applied_actual += 1

        count = max(minibatch_counter, 1)
        policy_loss_mean = policy_loss_acc / count
        value_loss_mean = value_loss_acc / count
        kl_penalty_mean = kl_penalty_acc / count
        entropy_bonus_mean = entropy_bonus_acc / count
        normalized_advantage_mean = normalized_advantage_acc / count
        importance_weight_mean = importance_weight_acc / count
        gradient_norm = math.sqrt(abs(policy_loss_mean) + value_loss_mean + kl_penalty_mean)
        clipped_gradient_norm = min(
            gradient_norm,
            self.micros_to_unit_positive(int(state.config["max_grad_norm_micros"])),
        )
        state.policy_params = [float(value) for value in policy_params.tolist()]
        state.value_params = [float(value) for value in value_params.tolist()]
        state.policy_first_moment = [float(value) for value in policy_first_moment.tolist()]
        state.policy_second_moment = [float(value) for value in policy_second_moment.tolist()]
        state.value_first_moment = [float(value) for value in value_first_moment.tolist()]
        state.value_second_moment = [float(value) for value in value_second_moment.tolist()]
        value_bias = state.value_params[-1]
        return RlUpdateSummary(
            update_id=update_id,
            algorithm=str(state.config["algorithm"]),
            optimizer_step=optimizer_step,
            optimizer_steps_applied=optimizer_steps_applied_actual,
            admitted_replay_count=admitted_replay_count,
            sample_count=len(samples),
            minibatch_count=max(1, math.ceil(len(samples) / minibatch_target_samples)),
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
