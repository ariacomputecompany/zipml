from __future__ import annotations

import math

from .models import JsonDict, PreferenceSessionState


class PreferenceKernel:
    def run_window(self, state: PreferenceSessionState, payload: JsonDict) -> JsonDict:
        request = payload["request"]
        batch = request["batch"]
        step = request["step"]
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
        state.session.processed_items += len(batch["examples"])

        pair_count = max(len(batch["examples"]), 1)
        mean_loss_micros = self.float_to_micros(total_loss / pair_count)
        mean_margin_micros = self.float_to_signed_micros(total_margin / pair_count)
        backend_state_reference = (
            f"{state.session.session_id}:{step['window']['window_id']}:"
            f"{state.optimizer_steps}:{state.policy_bias:.6f}"
        )
        return {
            "window_result": {
                "window_id": step["window"]["window_id"],
                "pair_count": len(batch["examples"]),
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
