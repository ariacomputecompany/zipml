from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import TYPE_CHECKING

from .common import atomic_json_write, utc_now
from .models import JsonDict, PreferenceSessionState, WorkerSession

if TYPE_CHECKING:
    from .runtime import TrainerWorkerRuntime


class PreferenceBackend:
    def __init__(self, runtime: "TrainerWorkerRuntime") -> None:
        self.runtime = runtime

    def start_session(self, payload: JsonDict) -> JsonDict:
        request = payload["request"]
        seed = request["seed"]
        method = seed["contract"]["method"]
        session_id = (
            f"{seed['job']['job_id']}-{seed['contract']['version_binding']['binding_id']}"
        )
        session = WorkerSession(
            session_id=session_id,
            runtime_family="preference",
            model_ref=seed["job"]["model_version_id"],
            metadata={"method": method},
            started_at=utc_now(),
        )
        artifact_root = Path(payload["artifact_root"])
        (artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (artifact_root / "metrics").mkdir(parents=True, exist_ok=True)
        self.runtime.sessions[session.session_id] = session
        self.runtime.preference_sessions[session.session_id] = PreferenceSessionState(
            session=session,
            artifact_root=artifact_root,
            method=method,
        )
        return {
            "session_id": session.session_id,
            "backend_name": "pytorch_preference",
            "method": method,
        }

    def restore_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload["checkpoint"]
        state_ref = checkpoint.get("backend_state_reference")
        if not state_ref:
            raise ValueError("preference checkpoint is missing backend_state_reference")
        if state_ref in state.checkpoint_registry:
            restored = copy.deepcopy(state.checkpoint_registry[state_ref])
        else:
            bundle_path = (
                state.artifact_root
                / "checkpoints"
                / checkpoint["checkpoint_record"]["checkpoint_id"]
                / "state.json"
            )
            bundle = self._read_json(bundle_path)
            if bundle["backend_state_reference"] != state_ref:
                raise ValueError(
                    f"backend state reference {state_ref} does not match persisted {bundle['backend_state_reference']}"
                )
            restored = bundle["state"]
        state.method = restored["method"]
        state.optimizer_steps = int(restored["optimizer_steps"])
        state.policy_bias = float(restored["policy_bias"])
        state.first_moment = float(restored["first_moment"])
        state.second_moment = float(restored["second_moment"])
        state.pending_gradient = float(restored["pending_gradient"])
        state.windows_processed = int(restored["windows_processed"])
        state.checkpoint_registry[state_ref] = copy.deepcopy(restored)
        state.session.checkpoint_path = str(
            state.artifact_root
            / "checkpoints"
            / checkpoint["checkpoint_record"]["checkpoint_id"]
            / "state.json"
        )
        return {
            "session_id": state.session.session_id,
            "checkpoint_path": state.session.checkpoint_path,
        }

    def run_window(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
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
        state.checkpoint_registry[backend_state_reference] = self.state_to_json(state)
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

    def write_checkpoint(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        checkpoint = payload["checkpoint"]
        state_ref = checkpoint.get("backend_state_reference")
        if not state_ref:
            raise ValueError("preference checkpoint is missing backend_state_reference")
        directory = (
            state.artifact_root
            / "checkpoints"
            / checkpoint["checkpoint_record"]["checkpoint_id"]
        )
        directory.mkdir(parents=True, exist_ok=True)
        bundle = {
            "checkpoint_id": checkpoint["checkpoint_record"]["checkpoint_id"],
            "session_id": state.session.session_id,
            "backend_state_reference": state_ref,
            "state": self.state_to_json(state),
        }
        state.checkpoint_registry[state_ref] = copy.deepcopy(bundle["state"])
        for name, content in [
            ("state.json", bundle),
            ("checkpoint.json", checkpoint["checkpoint_record"]),
            ("manifest.json", checkpoint["artifact_manifest"]),
            ("tier_locations.json", checkpoint["tier_locations"]),
            ("optimizer_shards.json", checkpoint["optimizer_state_shards"]),
            ("runtime_state.json", checkpoint["runtime_state"]),
        ]:
            atomic_json_write(directory / name, content)
        state.session.checkpoint_path = str(directory / "state.json")
        return {
            "session_id": state.session.session_id,
            "checkpoint_id": checkpoint["checkpoint_record"]["checkpoint_id"],
            "checkpoint_path": state.session.checkpoint_path,
        }

    def publish_metrics(self, session_id: str | None, payload: JsonDict) -> JsonDict:
        state = self.require_session(session_id)
        publication = payload["publication"]
        path = state.artifact_root / "metrics" / f"{publication['publication_id']}.json"
        bundle = {
            "publication": publication,
            "session_id": state.session.session_id,
            "backend_name": "pytorch_preference",
        }
        atomic_json_write(path, bundle)
        return publication

    def require_session(self, session_id: str | None) -> PreferenceSessionState:
        session = self.runtime._require_session(session_id)
        try:
            return self.runtime.preference_sessions[session.session_id]
        except KeyError as exc:
            raise ValueError(f"unknown preference session_id {session.session_id}") from exc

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

    @staticmethod
    def _read_json(path: Path) -> JsonDict:
        return dict(__import__("json").loads(path.read_text(encoding="utf-8")))
