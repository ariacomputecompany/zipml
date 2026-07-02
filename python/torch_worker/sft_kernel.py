from __future__ import annotations

from typing import Any

from .models import JsonDict, SftSessionState
from .torch_ops import arange, int64_tensor, softmax, stack, tensor, zeros


class SftKernel:
    @staticmethod
    def build_token_to_id(tokenizer: JsonDict) -> dict[str, int]:
        return {token: index for index, token in enumerate(tokenizer["vocab"])}

    @staticmethod
    def encode(tokenizer: JsonDict, token_map: dict[str, int], text: str) -> list[int]:
        unk = int(tokenizer["unk_token_id"])
        return [token_map.get(token, unk) for token in text.split()]

    def initial_state(self, update_mode: str, assets: JsonDict) -> JsonDict:
        vocab_size = len(assets["tokenizer"]["vocab"])
        if update_mode == "adapter":
            adapter = assets.get("adapter")
            if adapter is None:
                raise ValueError("adapter update mode requires adapter asset configuration")
            rank = int(adapter["rank"])
            return {
                "update_mode": update_mode,
                "full_weights": None,
                "adapter": {
                    "rank": rank,
                    "alpha": float(adapter["alpha"]),
                    "left": self.tensor_zeros((vocab_size, rank)),
                    "right": self.tensor_zeros((rank, vocab_size)),
                },
                "optimizer": {
                    "step": 0,
                    "full_weight": None,
                    "adapter_left": self.adam_state(vocab_size, rank),
                    "adapter_right": self.adam_state(rank, vocab_size),
                },
            }
        return {
            "update_mode": update_mode,
            "full_weights": self.tensor(assets["model"]["base_weights"]),
            "adapter": None,
            "optimizer": {
                "step": 0,
                "full_weight": self.adam_state(vocab_size, vocab_size),
                "adapter_left": None,
                "adapter_right": None,
            },
        }

    def empty_gradients(self, assets: JsonDict, trainer_state: JsonDict) -> JsonDict:
        vocab_size = len(assets["tokenizer"]["vocab"])
        if trainer_state["update_mode"] == "adapter":
            rank = int(trainer_state["adapter"]["rank"])
            return {
                "full_weight": None,
                "adapter_left": self.tensor_zeros((vocab_size, rank)),
                "adapter_right": self.tensor_zeros((rank, vocab_size)),
            }
        return {
            "full_weight": self.tensor_zeros((vocab_size, vocab_size)),
            "adapter_left": None,
            "adapter_right": None,
        }

    def prepare_packed_batch(
        self, state: SftSessionState, samples: list[dict[str, str]]
    ) -> JsonDict:
        tokenizer = state.assets["tokenizer"]
        token_map = state.token_to_id
        max_sequence_length = int(state.assets["model"]["sequence_length"])
        if max_sequence_length < 2:
            raise ValueError("sequence length must be at least two tokens")

        input_token_ids: list[int] = []
        label_token_ids: list[int] = []
        response_mask: list[bool] = []
        current_pack_len = 0

        for sample in samples:
            prompt_tokens = self.encode(tokenizer, token_map, sample["prompt"])
            response_tokens = self.encode(tokenizer, token_map, sample["response"])
            sequence = [int(tokenizer["bos_token_id"]), *prompt_tokens]
            response_start = len(sequence)
            sequence.extend(response_tokens)
            sequence.append(int(tokenizer["eos_token_id"]))

            if len(sequence) < 2:
                continue

            sample_pairs = len(sequence) - 1
            sample_response_mask = [
                index + 1 >= response_start for index in range(sample_pairs)
            ]
            if current_pack_len > 0 and current_pack_len + sample_pairs > max_sequence_length - 1:
                current_pack_len = 0

            for index, include_loss in enumerate(sample_response_mask):
                input_token_ids.append(sequence[index])
                label_token_ids.append(sequence[index + 1])
                response_mask.append(include_loss)
            current_pack_len += sample_pairs

        return {
            "input_token_ids": input_token_ids,
            "label_token_ids": label_token_ids,
            "response_mask": response_mask,
            "sample_count": len(samples),
        }

    def accumulate_batch_gradients(
        self,
        state: SftSessionState,
        trainer_state: JsonDict,
        gradients: JsonDict,
        packed: JsonDict,
    ) -> None:
        supervised_positions = sum(1 for masked in packed["response_mask"] if masked)
        if supervised_positions == 0:
            return

        merged_weights = self.merged_weights(state.base_weights, trainer_state)
        input_ids = int64_tensor(packed["input_token_ids"])
        target_ids = int64_tensor(packed["label_token_ids"])
        logits = merged_weights.index_select(0, input_ids)
        gradient_rows = softmax(logits, dim=1)
        gradient_rows[arange(int(target_ids.shape[0])), target_ids] -= 1.0
        gradient_rows *= 1.0 / supervised_positions

        if not all(packed["response_mask"]):
            include_indices = [
                index for index, include_loss in enumerate(packed["response_mask"]) if include_loss
            ]
            include_index_tensor = int64_tensor(include_indices)
            input_ids = input_ids.index_select(0, include_index_tensor)
            gradient_rows = gradient_rows.index_select(0, include_index_tensor)

        if trainer_state["update_mode"] == "full_weight":
            gradients["full_weight"].index_add_(0, input_ids, gradient_rows)
            return

        adapter = trainer_state["adapter"]
        rank = int(adapter["rank"])
        scale_factor = 0.0 if rank == 0 else float(adapter["alpha"]) / rank
        if scale_factor == 0.0:
            return

        left_grad_rows = gradient_rows @ adapter["right"].transpose(0, 1)
        gradients["adapter_left"].index_add_(0, input_ids, left_grad_rows * scale_factor)
        selected_left = adapter["left"].index_select(0, input_ids)
        gradients["adapter_right"] += selected_left.transpose(0, 1) @ gradient_rows * scale_factor

    def apply_optimizer_step(
        self,
        config: JsonDict,
        trainer_state: JsonDict,
        gradients: JsonDict,
    ) -> None:
        grad_norm = self.gradient_global_norm(gradients)
        max_grad_norm = float(config["max_grad_norm"])
        clip_scale = max_grad_norm / grad_norm if grad_norm > max_grad_norm else 1.0
        step = int(trainer_state["optimizer"]["step"]) + 1
        learning_rate = self.scheduled_learning_rate(
            float(config["learning_rate"]),
            int(config["warmup_steps"]),
            step,
        )

        if trainer_state["update_mode"] == "full_weight":
            self.adamw_update(
                trainer_state["full_weights"],
                gradients["full_weight"],
                trainer_state["optimizer"]["full_weight"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
        else:
            self.adamw_update(
                trainer_state["adapter"]["left"],
                gradients["adapter_left"],
                trainer_state["optimizer"]["adapter_left"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
            self.adamw_update(
                trainer_state["adapter"]["right"],
                gradients["adapter_right"],
                trainer_state["optimizer"]["adapter_right"],
                learning_rate,
                float(config["weight_decay"]),
                clip_scale,
                step,
            )
        trainer_state["optimizer"]["step"] = step

    @staticmethod
    def merged_weights(base_weights: Any, trainer_state: JsonDict) -> Any:
        if trainer_state["update_mode"] == "full_weight":
            return trainer_state["full_weights"].clone()
        adapter = trainer_state["adapter"]
        rank = int(adapter["rank"])
        if rank == 0:
            return base_weights.clone()
        scale = float(adapter["alpha"]) / rank
        return base_weights + (adapter["left"] @ adapter["right"]) * scale

    @staticmethod
    def gradient_global_norm(gradients: JsonDict) -> float:
        pieces = []
        for name in ["full_weight", "adapter_left", "adapter_right"]:
            maybe_tensor = gradients.get(name)
            if maybe_tensor is not None:
                pieces.append((maybe_tensor * maybe_tensor).sum())
        if not pieces:
            return 1e-12
        total = stack(pieces).sum().sqrt().item()
        return max(float(total), 1e-12)

    @staticmethod
    def scheduled_learning_rate(base_lr: float, warmup_steps: int, step: int) -> float:
        if warmup_steps == 0 or step > warmup_steps:
            return base_lr
        return base_lr * (step / warmup_steps)

    def adamw_update(
        self,
        params: Any,
        grads: Any,
        optimizer: JsonDict,
        learning_rate: float,
        weight_decay: float,
        clip_scale: float,
        step: int,
    ) -> None:
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        gradient = grads * clip_scale + weight_decay * params
        optimizer["first_moment"] = beta1 * optimizer["first_moment"] + (1.0 - beta1) * gradient
        optimizer["second_moment"] = (
            beta2 * optimizer["second_moment"] + (1.0 - beta2) * gradient * gradient
        )
        bias_correction1 = max(1.0 - beta1**step, 1e-12)
        bias_correction2 = max(1.0 - beta2**step, 1e-12)
        m_hat = optimizer["first_moment"] / bias_correction1
        v_hat = optimizer["second_moment"] / bias_correction2
        params -= learning_rate * m_hat / (v_hat.sqrt() + epsilon)

    def adam_state(self, rows: int, cols: int) -> JsonDict:
        return {
            "first_moment": self.tensor_zeros((rows, cols)),
            "second_moment": self.tensor_zeros((rows, cols)),
        }

    def state_to_json(self, trainer_state: JsonDict) -> JsonDict:
        result: JsonDict = {
            "update_mode": trainer_state["update_mode"],
            "full_weights": None
            if trainer_state["full_weights"] is None
            else trainer_state["full_weights"].tolist(),
            "adapter": None,
            "optimizer": {
                "step": int(trainer_state["optimizer"]["step"]),
                "full_weight": self.adam_state_to_json(
                    trainer_state["optimizer"]["full_weight"]
                ),
                "adapter_left": self.adam_state_to_json(
                    trainer_state["optimizer"]["adapter_left"]
                ),
                "adapter_right": self.adam_state_to_json(
                    trainer_state["optimizer"]["adapter_right"]
                ),
            },
        }
        if trainer_state["adapter"] is not None:
            result["adapter"] = {
                "rank": int(trainer_state["adapter"]["rank"]),
                "alpha": float(trainer_state["adapter"]["alpha"]),
                "left": trainer_state["adapter"]["left"].tolist(),
                "right": trainer_state["adapter"]["right"].tolist(),
            }
        return result

    def adam_state_to_json(self, state: JsonDict | None) -> JsonDict | None:
        if state is None:
            return None
        return {
            "first_moment": state["first_moment"].tolist(),
            "second_moment": state["second_moment"].tolist(),
        }

    def tensorize_state(self, payload: JsonDict) -> JsonDict:
        adapter = payload.get("adapter")
        return {
            "update_mode": payload["update_mode"],
            "full_weights": None
            if payload.get("full_weights") is None
            else self.tensor(payload["full_weights"]),
            "adapter": None
            if adapter is None
            else {
                "rank": int(adapter["rank"]),
                "alpha": float(adapter["alpha"]),
                "left": self.tensor(adapter["left"]),
                "right": self.tensor(adapter["right"]),
            },
            "optimizer": {
                "step": int(payload["optimizer"]["step"]),
                "full_weight": self.tensor_adam_state(payload["optimizer"]["full_weight"]),
                "adapter_left": self.tensor_adam_state(payload["optimizer"]["adapter_left"]),
                "adapter_right": self.tensor_adam_state(payload["optimizer"]["adapter_right"]),
            },
        }

    def tensor_adam_state(self, state: JsonDict | None) -> JsonDict | None:
        if state is None:
            return None
        return {
            "first_moment": self.tensor(state["first_moment"]),
            "second_moment": self.tensor(state["second_moment"]),
        }

    def tensor(self, value: Any) -> Any:
        return tensor(value)

    def tensor_zeros(self, shape: tuple[int, int]) -> Any:
        return zeros(shape)
