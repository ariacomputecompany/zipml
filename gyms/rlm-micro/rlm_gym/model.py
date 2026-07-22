from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Tokenizer:
    vocab: list[str]
    token_to_id: dict[str, int]
    pad_id: int
    bos_id: int
    eos_id: int
    unk_id: int

    @classmethod
    def from_texts(cls, texts: list[str]) -> "Tokenizer":
        specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
        words: set[str] = set()
        for text in texts:
            words.update(text.split())
        vocab = specials + sorted(token for token in words if token not in specials)
        token_to_id = {token: index for index, token in enumerate(vocab)}
        return cls(
            vocab=vocab,
            token_to_id=token_to_id,
            pad_id=token_to_id["<pad>"],
            bos_id=token_to_id["<bos>"],
            eos_id=token_to_id["<eos>"],
            unk_id=token_to_id["<unk>"],
        )

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.token_to_id.get(token, self.unk_id) for token in text.split()]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        tokens: list[str] = []
        for token_id in ids:
            if token_id in {self.pad_id, self.bos_id, self.eos_id}:
                continue
            if 0 <= token_id < len(self.vocab):
                tokens.append(self.vocab[token_id])
            else:
                tokens.append("<unk>")
        return " ".join(tokens)

    def to_json(self) -> dict[str, Any]:
        return {
            "vocab": self.vocab,
            "pad_token_id": self.pad_id,
            "bos_token_id": self.bos_id,
            "eos_token_id": self.eos_id,
            "unk_token_id": self.unk_id,
        }


class TinyDecoderPolicy:
    def __init__(
        self,
        torch: Any,
        *,
        vocab_size: int,
        hidden_size: int = 160,
        layers: int = 3,
        heads: int = 4,
        max_length: int = 192,
    ) -> None:
        self.torch = torch
        nn = torch.nn
        self.max_length = max_length
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.position = nn.Embedding(max_length, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=heads,
            dim_feedforward=hidden_size * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def parameters(self) -> Any:
        for module in (self.embed, self.position, self.blocks, self.norm, self.head):
            yield from module.parameters()

    def to(self, device: Any) -> "TinyDecoderPolicy":
        for module in (self.embed, self.position, self.blocks, self.norm, self.head):
            module.to(device)
        return self

    def train(self) -> None:
        for module in (self.embed, self.position, self.blocks, self.norm, self.head):
            module.train()

    def eval(self) -> None:
        for module in (self.embed, self.position, self.blocks, self.norm, self.head):
            module.eval()

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for prefix, module in [
            ("embed", self.embed),
            ("position", self.position),
            ("blocks", self.blocks),
            ("norm", self.norm),
            ("head", self.head),
        ]:
            for name, tensor in module.state_dict().items():
                state[f"{prefix}.{name}"] = tensor.detach().cpu()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for prefix, module in [
            ("embed", self.embed),
            ("position", self.position),
            ("blocks", self.blocks),
            ("norm", self.norm),
            ("head", self.head),
        ]:
            module_state = {
                name.removeprefix(f"{prefix}."): tensor
                for name, tensor in state.items()
                if name.startswith(f"{prefix}.")
            }
            module.load_state_dict(module_state)

    def forward(self, input_ids: Any) -> Any:
        torch = self.torch
        batch, seq = input_ids.shape
        if seq > self.max_length:
            raise ValueError(f"sequence length {seq} exceeds max_length {self.max_length}")
        positions = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(batch, seq)
        hidden = self.embed(input_ids) + self.position(positions)
        mask = torch.triu(
            torch.full((seq, seq), float("-inf"), device=input_ids.device),
            diagonal=1,
        )
        hidden = self.blocks(hidden, mask=mask)
        return self.head(self.norm(hidden))

    def parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))


def choose_device(torch: Any, requested: str) -> Any:
    if requested == "cpu":
        return torch.device("cpu")
    if requested in {"auto", "cuda", "gpu"} and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda":
        raise RuntimeError("requested cuda device but torch.cuda.is_available() is false")
    return torch.device("cpu")


def batchify(
    torch: Any,
    tokenizer: Tokenizer,
    samples: list[tuple[str, str]],
    *,
    max_length: int,
    device: Any,
) -> tuple[Any, Any, Any]:
    sequences: list[list[int]] = []
    labels: list[list[int]] = []
    masks: list[list[bool]] = []
    for prompt, response in samples:
        prompt_ids = tokenizer.encode(prompt, add_bos=True)
        response_ids = tokenizer.encode(response, add_eos=True)
        sequence = (prompt_ids + response_ids)[:max_length]
        label = sequence[1:] + [tokenizer.pad_id]
        mask = [False] * max(0, len(prompt_ids) - 1)
        mask.extend([True] * max(0, len(sequence) - len(mask)))
        mask = mask[: len(sequence)]
        sequences.append(sequence)
        labels.append(label)
        masks.append(mask)
    width = max(len(sequence) for sequence in sequences)
    padded = [sequence + [tokenizer.pad_id] * (width - len(sequence)) for sequence in sequences]
    padded_labels = [label + [tokenizer.pad_id] * (width - len(label)) for label in labels]
    padded_masks = [mask + [False] * (width - len(mask)) for mask in masks]
    return (
        torch.tensor(padded, dtype=torch.long, device=device),
        torch.tensor(padded_labels, dtype=torch.long, device=device),
        torch.tensor(padded_masks, dtype=torch.bool, device=device),
    )


def loss_for_batch(torch: Any, model: TinyDecoderPolicy, batch: tuple[Any, Any, Any]) -> Any:
    input_ids, labels, mask = batch
    logits = model.forward(input_ids)
    if not bool(mask.any()):
        return logits.sum() * 0.0
    selected_logits = logits[mask]
    selected_labels = labels[mask]
    return torch.nn.functional.cross_entropy(selected_logits, selected_labels)


def perplexity(loss: float) -> float:
    if loss > 20:
        return float("inf")
    return float(math.exp(loss))
