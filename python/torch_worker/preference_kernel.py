from __future__ import annotations

import math

from .common import torch_is_available
from .models import JsonDict, PreferenceSessionState
from .torch_ops import torch_module


class PreferenceKernel:
    def run_window(self, state: PreferenceSessionState, payload: JsonDict) -> JsonDict:
        request = payload["request"]
        batch = request["batch"]
        step = request["step"]
        if torch_is_available():
            return self._run_window_tensorized(state, request, batch, step)
        return self._run_window_scalar(state, request, batch, step)

    def _run_window_tensorized(
        self,
        state: PreferenceSessionState,
        request: JsonDict,
        batch: JsonDict,
        step: JsonDict,
    ) -> JsonDict:
        torch = torch_module()
        examples = batch["examples"]
        pair_count = len(examples)
        beta = self.beta_for_method(state.method)

        weights = torch.tensor(
            [max(int(example["preference_weight_micros"]), 1) / 1_000_000.0 for example in examples],
            dtype=torch.float32,
        )
        chosen_logprobs = torch.tensor(
            [self.micros_to_float(int(example["chosen_logprob_micros"])) for example in examples],
            dtype=torch.float32,
        )
        rejected_logprobs = torch.tensor(
            [self.micros_to_float(int(example["rejected_logprob_micros"])) for example in examples],
            dtype=torch.float32,
        )
        reference_chosen = torch.tensor(
            [
                self.micros_to_float(int(example["reference_chosen_logprob_micros"]))
                for example in examples
            ],
            dtype=torch.float32,
        )
        reference_rejected = torch.tensor(
            [
                self.micros_to_float(int(example["reference_rejected_logprob_micros"]))
                for example in examples
            ],
            dtype=torch.float32,
        )
        targets = torch.tensor(
            [1.0 if bool(example["chosen_is_desirable"]) else -1.0 for example in examples],
            dtype=torch.float32,
        )

        policy_gap = chosen_logprobs - rejected_logprobs + float(state.policy_bias)
        reference_gap = reference_chosen - reference_rejected
        reward_margin = policy_gap - reference_gap
        aligned_margin = reward_margin * targets

        if state.method in {"dpo", "online_dpo"}:
            scaled = beta * aligned_margin
            sigma = torch.sigmoid(-scaled)
            losses = torch.nn.functional.softplus(-scaled) * weights
            gradients = -beta * sigma * targets * weights
        elif state.method == "orpo":
            losses = (
                -torch.nn.functional.logsigmoid(policy_gap)
                + (0.25 * torch.nn.functional.softplus(reference_gap))
            ) * weights
            gradients = -(1.0 - torch.sigmoid(policy_gap)) * weights
        elif state.method == "kto":
            scaled = beta * aligned_margin
            tanh_value = torch.tanh(scaled)
            losses = (1.0 - tanh_value) * 0.5 * weights
            gradients = -0.5 * beta * (1.0 - (tanh_value * tanh_value)) * targets * weights
        else:
            raise ValueError(f"unsupported preference method {state.method}")

        total_loss = float(losses.sum().item())
        total_margin = float(reward_margin.sum().item())
        total_gradient = float(gradients.sum().item())
        chosen_wins = int((aligned_margin >= 0.0).sum().item())

        return self._finalize_window(
            state=state,
            step=step,
            request=request,
            batch=batch,
            pair_count=pair_count,
            total_loss=total_loss,
            total_margin=total_margin,
            total_gradient=total_gradient,
            chosen_wins=chosen_wins,
        )

    def _run_window_scalar(
        self,
        state: PreferenceSessionState,
        request: JsonDict,
        batch: JsonDict,
        step: JsonDict,
    ) -> JsonDict:
        total_loss = 0.0
        total_margin = 0.0
        total_gradient = 0.0
        chosen_wins = 0
        beta = self.beta_for_method(state.method)

        for example in batch["examples"]:
            weight = max(int(example["preference_weight_micros"]), 1) / 1_000_000.0
            policy_gap = (
                self.micros_to_float(example["chosen_logprob_micros"])
                - self.micros_to_float(example["rejected_logprob_micros"])
                + state.policy_bias
            )
            reference_gap = self.micros_to_float(
                example["reference_chosen_logprob_micros"]
            ) - self.micros_to_float(example["reference_rejected_logprob_micros"])
            reward_margin = policy_gap - reference_gap
            target = 1.0 if example["chosen_is_desirable"] else -1.0
            aligned_margin = reward_margin * target

            if state.method in {"dpo", "online_dpo"}:
                scaled = beta * aligned_margin
                sigma = self.sigmoid(-scaled)
                loss = self.softplus(-scaled) * weight
                gradient = -beta * sigma * target * weight
            elif state.method == "orpo":
                loss = (
                    -self.log_sigmoid(policy_gap)
                    + 0.25 * self.softplus(reference_gap)
                ) * weight
                gradient = -(1.0 - self.sigmoid(policy_gap)) * weight
            elif state.method == "kto":
                scaled = beta * aligned_margin
                tanh_value = math.tanh(scaled)
                loss = (1.0 - tanh_value) * 0.5 * weight
                gradient = -0.5 * beta * (1.0 - tanh_value * tanh_value) * target * weight
            else:
                raise ValueError(f"unsupported preference method {state.method}")

            if aligned_margin >= 0.0:
                chosen_wins += 1
            total_loss += loss
            total_margin += reward_margin
            total_gradient += gradient

        return self._finalize_window(
            state=state,
            step=step,
            request=request,
            batch=batch,
            pair_count=len(batch["examples"]),
            total_loss=total_loss,
            total_margin=total_margin,
            total_gradient=total_gradient,
            chosen_wins=chosen_wins,
        )

    def _finalize_window(
        self,
        *,
        state: PreferenceSessionState,
        step: JsonDict,
        request: JsonDict,
        batch: JsonDict,
        pair_count: int,
        total_loss: float,
        total_margin: float,
        total_gradient: float,
        chosen_wins: int,
    ) -> JsonDict:
        state.pending_gradient += total_gradient
        state.windows_processed += 1
        accumulation_slot = int(step["window"]["accumulation_slot"])
        grad_accum_steps = int(request["gradient_accumulation_steps"])
        if accumulation_slot + 1 == grad_accum_steps:
            pair_count = max(len(batch["examples"]), 1)
            grad = state.pending_gradient / pair_count
            state.first_moment = 0.9 * state.first_moment + 0.1 * grad
            state.second_moment = 0.999 * state.second_moment + 0.001 * grad * grad
            bias_step = state.optimizer_steps + 1
            m_hat = state.first_moment / (1.0 - 0.9**bias_step)
            v_hat = state.second_moment / (1.0 - 0.999**bias_step)
            lr = self.learning_rate_for_method(state.method)
            state.policy_bias -= lr * m_hat / (math.sqrt(v_hat) + 1e-8)
            state.pending_gradient = 0.0
            state.optimizer_steps += 1
            state.session.optimizer_step = state.optimizer_steps
        state.session.processed_items += pair_count

        safe_pair_count = max(pair_count, 1)
        mean_loss_micros = self.float_to_micros(total_loss / safe_pair_count)
        mean_margin_micros = self.float_to_signed_micros(total_margin / safe_pair_count)
        backend_state_reference = (
            f"{state.session.session_id}:{step['window']['window_id']}:"
            f"{state.optimizer_steps}:{state.policy_bias:.6f}"
        )
        return {
            "window_result": {
                "window_id": step["window"]["window_id"],
                "pair_count": pair_count,
                "chosen_wins": chosen_wins,
                "loss_micros": mean_loss_micros,
                "reward_margin_micros": mean_margin_micros,
            },
            "backend_state_reference": backend_state_reference,
            "optimizer_steps_completed": state.optimizer_steps,
        }

    @staticmethod
    def state_to_json(state: PreferenceSessionState) -> JsonDict:
        return {
            "method": state.method,
            "optimizer_steps": state.optimizer_steps,
            "policy_bias": state.policy_bias,
            "first_moment": state.first_moment,
            "second_moment": state.second_moment,
            "pending_gradient": state.pending_gradient,
            "windows_processed": state.windows_processed,
        }

    @staticmethod
    def beta_for_method(method: str) -> float:
        if method == "dpo":
            return 0.2
        if method == "orpo":
            return 0.15
        if method == "kto":
            return 0.25
        if method == "online_dpo":
            return 0.1
        raise ValueError(f"unsupported preference method {method}")

    @staticmethod
    def learning_rate_for_method(method: str) -> float:
        if method == "dpo":
            return 0.025
        if method == "orpo":
            return 0.02
        if method == "kto":
            return 0.03
        if method == "online_dpo":
            return 0.015
        raise ValueError(f"unsupported preference method {method}")

    @staticmethod
    def micros_to_float(value: int) -> float:
        return value / 1_000_000.0

    @staticmethod
    def float_to_micros(value: float) -> int:
        return int(round(max(value, 0.0) * 1_000_000.0))

    @staticmethod
    def float_to_signed_micros(value: float) -> int:
        return int(round(value * 1_000_000.0))

    @staticmethod
    def sigmoid(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    @classmethod
    def softplus(cls, value: float) -> float:
        if value > 20.0:
            return value
        if value < -20.0:
            return math.exp(value)
        return math.log1p(math.exp(value))

    @classmethod
    def log_sigmoid(cls, value: float) -> float:
        return -cls.softplus(-value)
