from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from torch_worker.worker import TrainerWorkerRuntime, WorkerPaths  # noqa: E402


VOCAB = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "rust",
    "borrow",
    "fix",
    "use",
    "ownership",
    "clone",
    "lifetime",
    "zig",
    "leak",
    "defer",
    "free",
    "arena",
    "c",
    "bounds",
    "check",
    "length",
    "before",
    "copy",
    "cuda",
    "coalesce",
    "shared",
    "memory",
    "occupancy",
    "rocm",
    "hip",
    "wavefront",
    "align",
    "vectorize",
    "fzy",
    "pipeline",
    "stage",
    "type",
    "verify",
    "emit",
    "rlm",
    "tool",
    "bash",
    "scratchpad",
    "inspect",
    "compile",
    "bug",
    "race",
    "mutex",
    "lock",
    "atomic",
    "refactor",
    "module",
    "trait",
    "interface",
    "narrow",
    "system",
    "observability",
    "trace",
    "metric",
    "agent",
    "context",
    "persist",
    "recall",
    "gpu",
    "kernel",
    "tile",
    "cache",
    "latency",
    "batch",
    "checkpoint",
    "export",
    "safe",
    "answer",
]

TRAIN_SAMPLES = [
    {"prompt": "rust borrow fix", "response": "use ownership clone"},
    {"prompt": "rust lifetime bug", "response": "use ownership lifetime"},
    {"prompt": "zig leak fix", "response": "use defer free"},
    {"prompt": "zig arena leak", "response": "use arena defer"},
    {"prompt": "c bounds bug", "response": "check length before copy"},
    {"prompt": "c copy safe", "response": "check bounds before copy"},
    {"prompt": "cuda occupancy fix", "response": "use shared memory tile"},
    {"prompt": "cuda memory latency", "response": "coalesce memory before batch"},
    {"prompt": "rocm hip optimize", "response": "align wavefront vectorize"},
    {"prompt": "rocm kernel latency", "response": "align memory wavefront"},
    {"prompt": "fzy pipeline bug", "response": "type verify emit"},
    {"prompt": "fzy stage compile", "response": "verify type before emit"},
    {"prompt": "rlm tool fail", "response": "inspect bash scratchpad"},
    {"prompt": "rlm bash compile", "response": "inspect compile trace"},
    {"prompt": "bug race fix", "response": "use mutex lock"},
    {"prompt": "bug atomic race", "response": "use atomic lock"},
    {"prompt": "refactor module bloat", "response": "narrow trait interface"},
    {"prompt": "agent context memory", "response": "persist recall context"},
]

EVAL_SAMPLES = [
    {"prompt": "rust borrow bug", "response": "use ownership clone"},
    {"prompt": "zig leak safe", "response": "use defer free"},
    {"prompt": "c bounds copy", "response": "check length before copy"},
    {"prompt": "cuda kernel latency", "response": "use shared memory tile"},
    {"prompt": "rocm memory optimize", "response": "align wavefront vectorize"},
    {"prompt": "fzy pipeline compile", "response": "type verify emit"},
    {"prompt": "rlm tool compile", "response": "inspect bash scratchpad"},
    {"prompt": "refactor interface bloat", "response": "narrow trait interface"},
]


def main() -> int:
    parser = argparse.ArgumentParser(description="ZipML RLM-style SFT gym benchmark")
    parser.add_argument("--work-dir", type=Path, default=Path("gyms/rlm_sft/run"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--micro-batch-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.10)
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(work_dir / "train.jsonl", TRAIN_SAMPLES)
    write_jsonl(work_dir / "eval.jsonl", EVAL_SAMPLES)
    assets = write_decoder_assets(work_dir / "assets")

    runtime = make_runtime(work_dir)
    timings: dict[str, Any] = {"micro_batches_ms": [], "optimizer_steps_ms": []}
    started_at = time.perf_counter()
    session_id = start_session(runtime, assets, work_dir, args.learning_rate, timings)
    loaded = runtime.sft.loaded_decoder_sessions[session_id]
    baseline = evaluate(runtime, loaded, EVAL_SAMPLES)

    optimizer_step = 0
    for epoch in range(args.epochs):
        for start in range(0, len(TRAIN_SAMPLES), args.micro_batch_size):
            optimizer_step += 1
            batch_size = min(args.micro_batch_size, len(TRAIN_SAMPLES) - start)
            request = {
                "request_id": f"run-{epoch}-{start}",
                "session_id": session_id,
                "method": "run_micro_batch",
                "payload": {
                    "trainer_kind": "sft",
                    "slice": {
                        "window_id": f"epoch-{epoch}",
                        "dataset_shard_id": "rlm-gym-train",
                        "storage_uri": str(work_dir / "train.jsonl"),
                        "start_sample": start,
                        "sample_count": batch_size,
                        "micro_batch_index": start // args.micro_batch_size,
                        "gradient_accumulation_step": 1,
                        "optimizer_step": optimizer_step,
                    },
                },
            }
            timed_request(runtime, request, timings["micro_batches_ms"])
            finish = {
                "request_id": f"finish-{epoch}-{start}",
                "session_id": session_id,
                "method": "finish_optimizer_step",
                "payload": {
                    "trainer_kind": "sft",
                    "window_id": f"epoch-{epoch}",
                    "optimizer_step": optimizer_step,
                },
            }
            timed_request(runtime, finish, timings["optimizer_steps_ms"])

    trained = evaluate(runtime, loaded, EVAL_SAMPLES)
    checkpoint_result = write_checkpoint(runtime, session_id, timings)
    export_result = publish_export(runtime, session_id, timings)
    total_ms = elapsed_ms(started_at)
    result = {
        "schema": "zipml.rlm_sft_bench.v1",
        "epochs": args.epochs,
        "micro_batch_size": args.micro_batch_size,
        "optimizer_steps": optimizer_step,
        "train_samples": len(TRAIN_SAMPLES),
        "eval_samples": len(EVAL_SAMPLES),
        "learning_rate": args.learning_rate,
        "baseline": baseline,
        "trained": trained,
        "delta": {
            "eval_loss_decrease_pct": percent_decrease(
                baseline["mean_loss"], trained["mean_loss"]
            ),
            "exact_match_increase_pct": percent_increase(
                baseline["exact_match_rate"], trained["exact_match_rate"]
            ),
            "token_accuracy_increase_pct": percent_increase(
                baseline["token_accuracy"], trained["token_accuracy"]
            ),
        },
        "timings_ms": {
            "total": total_ms,
            "start_session": timings["start_session_ms"],
            "mean_micro_batch": mean(timings["micro_batches_ms"]),
            "p95_micro_batch": percentile(timings["micro_batches_ms"], 0.95),
            "mean_optimizer_step": mean(timings["optimizer_steps_ms"]),
            "p95_optimizer_step": percentile(timings["optimizer_steps_ms"], 0.95),
            "checkpoint": timings["checkpoint_ms"],
            "export": timings["export_ms"],
        },
        "artifacts": {
            "checkpoint_path": checkpoint_result["checkpoint_path"],
            "export_dir": str(work_dir / "artifacts" / "exports" / export_result["artifact_id"]),
        },
    }
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / "latest.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.format == "json":
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(render_summary(result))
    return 0


def make_runtime(work_dir: Path) -> TrainerWorkerRuntime:
    paths = WorkerPaths(
        home=work_dir / "worker-home",
        control_dir=work_dir / "control",
        requests_dir=work_dir / "requests",
        responses_dir=work_dir / "responses",
        heartbeat_path=work_dir / "control" / "heartbeat.json",
        health_path=work_dir / "control" / "health.json",
        metrics_path=work_dir / "control" / "metrics.json",
        terminal_state_path=work_dir / "control" / "terminal-state.json",
        checkpoints_dir=work_dir / "control" / "checkpoints",
    )
    paths.ensure()
    return TrainerWorkerRuntime(
        worker_id="rlm-sft-gym",
        runtime_family="sft",
        protocol="zipml_trainer_worker_v1",
        runtime_generation="rlm-sft-gym-v1",
        worker_version="0.1.0",
        paths=paths,
    )


def start_session(
    runtime: TrainerWorkerRuntime,
    assets: dict[str, Any],
    work_dir: Path,
    learning_rate: float,
    timings: dict[str, Any],
) -> str:
    request = {
        "request_id": "start-session",
        "method": "start_session",
        "payload": {
            "trainer_kind": "sft",
            "request": {
                "identity": {
                    "job": {
                        "job_id": "rlm-sft-gym",
                        "model_version_id": "model-v1",
                        "adapter_version_id": "adapter-v1",
                    },
                    "update_mode": "adapter",
                }
            },
            "assets": assets,
            "config": {
                "learning_rate": learning_rate,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                "warmup_steps": 1,
                "precision": "float32",
                "artifact_root": str(work_dir / "artifacts"),
            },
        },
    }
    response = timed_request(runtime, request, None)
    timings["start_session_ms"] = response["elapsed_ms"]
    return str(response["session_id"])


def timed_request(
    runtime: TrainerWorkerRuntime,
    request: dict[str, Any],
    bucket: list[float] | None,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    response = runtime.handle_request(request)
    elapsed = elapsed_ms(started_at)
    if not response["success"]:
        raise RuntimeError(json.dumps(response, indent=2, sort_keys=True))
    if bucket is not None:
        bucket.append(elapsed)
    payload = dict(response.get("payload") or {})
    payload["elapsed_ms"] = elapsed
    return payload


def evaluate(runtime: TrainerWorkerRuntime, loaded: Any, samples: list[dict[str, str]]) -> dict[str, Any]:
    torch = loaded.model.torch
    model = runtime.sft._materialize_decoder_model(loaded)
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    exact_matches = 0
    generations: list[dict[str, Any]] = []
    with torch.no_grad():
        for sample in samples:
            packed = runtime.sft._prepare_decoder_sample(loaded, sample)
            input_ids = [int(value) for value in packed["input_token_ids"]]
            labels = [int(value) for value in packed["label_token_ids"]]
            response_mask = [bool(value) for value in packed["response_mask"]]
            hidden = model.hidden_states(input_ids, loaded.device)
            logits = hidden.matmul(model.lm_head_weight.transpose(0, 1))
            if model.lm_head_bias is not None:
                logits = logits + model.lm_head_bias
            target_indices = [index for index, include in enumerate(response_mask) if include]
            predictions = logits.argmax(dim=-1).detach().cpu().tolist()
            sample_correct = 0
            for index in target_indices:
                loss = torch.nn.functional.cross_entropy(
                    logits[index].unsqueeze(0),
                    torch.tensor([labels[index]], dtype=torch.long, device=loaded.device),
                    reduction="sum",
                )
                total_loss += float(loss.detach().cpu().item())
                total_tokens += 1
                if int(predictions[index]) == labels[index]:
                    correct_tokens += 1
                    sample_correct += 1
            generated = generate_response(model, loaded, sample["prompt"])
            expected_tokens = sample["response"].split()
            exact = generated == expected_tokens
            exact_matches += 1 if exact else 0
            generations.append(
                {
                    "prompt": sample["prompt"],
                    "expected": sample["response"],
                    "generated": " ".join(generated),
                    "target_token_accuracy": sample_correct / max(len(target_indices), 1),
                    "exact": exact,
                }
            )
    mean_loss = total_loss / max(total_tokens, 1)
    return {
        "mean_loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20.0)),
        "token_accuracy": correct_tokens / max(total_tokens, 1),
        "exact_match_rate": exact_matches / max(len(samples), 1),
        "generations": generations,
    }


def generate_response(model: Any, loaded: Any, prompt: str) -> list[str]:
    token_to_id = loaded.token_to_id
    id_to_token = {index: token for token, index in token_to_id.items()}
    token_ids = [int(loaded.tokenizer["bos_token_id"])]
    token_ids.extend(token_to_id.get(token, int(loaded.tokenizer["unk_token_id"])) for token in prompt.split())
    generated: list[str] = []
    cache = None
    for _ in range(6):
        logits, cache = model.next_logits_with_cache(token_ids, loaded.device, cache)
        next_id = int(logits.argmax().detach().cpu().item())
        if next_id == int(loaded.tokenizer["eos_token_id"]):
            break
        generated.append(id_to_token.get(next_id, "<unk>"))
        token_ids.append(next_id)
    return generated


def write_checkpoint(runtime: TrainerWorkerRuntime, session_id: str, timings: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "request_id": "checkpoint-final",
        "session_id": session_id,
        "method": "write_checkpoint",
        "payload": {
            "trainer_kind": "sft",
            "checkpoint": {
                "record": {"checkpoint_id": "ckpt-final"},
                "publication": {"publication_id": "pub-final"},
                "artifact_manifest": {"manifest_id": "manifest-final"},
                "tier_locations": [],
                "transfer_session": {"transfer_session_id": "xfer-final"},
                "retention_policy": {"policy_id": "policy-final"},
                "artifact_lineage": {"lineage_id": "lineage-final"},
                "optimizer_state_shards": [],
                "resume_cursor": {"positions": []},
            },
        },
    }
    result = timed_request(runtime, payload, None)
    timings["checkpoint_ms"] = result["elapsed_ms"]
    return result


def publish_export(runtime: TrainerWorkerRuntime, session_id: str, timings: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "request_id": "export-final",
        "session_id": session_id,
        "method": "publish_export",
        "payload": {
            "trainer_kind": "sft",
            "export": {
                "publication_id": "publication-final",
                "artifact_id": "adapter-export-final",
                "artifact_kind": "adapter",
                "model_version_id": "model-v1",
                "adapter_version_id": "adapter-v1",
                "checkpoint_id": "ckpt-final",
                "publication_assets": {"asset_kind": "lora_adapter_state_dict"},
            },
        },
    }
    result = timed_request(runtime, payload, None)
    timings["export_ms"] = result["elapsed_ms"]
    return result


def write_decoder_assets(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    policy_path = root / "policy-model.json"
    tokenizer = {
        "vocab": VOCAB,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3,
    }
    config = {
        "model_family": "decoder_only_transformer_v1",
        "vocab_size": len(VOCAB),
        "hidden_size": 72,
        "intermediate_size": 144,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "max_sequence_length": 64,
        "layer_norm_epsilon": 1e-5,
        "scoring_pooling": "last_token",
        "revision_identity": "rlm-sft-gym-base-v1",
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    state = initial_state(
        vocab_size=len(VOCAB),
        hidden_size=config["hidden_size"],
        max_sequence_length=config["max_sequence_length"],
        intermediate_size=config["intermediate_size"],
    )
    policy_path.write_text(
        json.dumps({"state": state}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "tokenizer": tokenizer,
        "model_config": {
            "path": str(config_path),
            "revision_identity": "rlm-sft-gym-base-v1",
            "tokenizer_revision": "rlm-sft-gym-tokenizer-v1",
        },
        "policy_model": {
            "path": str(policy_path),
            "revision_identity": "rlm-sft-gym-base-v1",
            "model_version_id": "model-v1",
        },
        "adapter": {
            "adapter_version_id": "adapter-v1",
            "adapter_kind": "lora",
            "rank": 8,
            "alpha": 16.0,
            "target_modules": ["lm_head"],
            "seed": 1337,
        },
    }


def initial_state(
    *,
    vocab_size: int,
    hidden_size: int,
    max_sequence_length: int,
    intermediate_size: int,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "model.embed_tokens.weight": identity_rect(vocab_size, hidden_size),
        "model.embed_positions.weight": zeros(max_sequence_length, hidden_size),
        "model.norm.weight": vector(hidden_size, 1.0),
        "lm_head.weight": identity_rect(vocab_size, hidden_size),
        "lm_head.bias": vector(vocab_size, 0.0),
    }
    prefix = "model.layers.0"
    state[f"{prefix}.input_layernorm.weight"] = vector(hidden_size, 1.0)
    state[f"{prefix}.self_attn.q_proj.weight"] = zeros(hidden_size, hidden_size)
    state[f"{prefix}.self_attn.k_proj.weight"] = zeros(hidden_size, hidden_size)
    state[f"{prefix}.self_attn.v_proj.weight"] = zeros(hidden_size, hidden_size)
    state[f"{prefix}.self_attn.o_proj.weight"] = zeros(hidden_size, hidden_size)
    state[f"{prefix}.post_attention_layernorm.weight"] = vector(hidden_size, 1.0)
    state[f"{prefix}.mlp.gate_proj.weight"] = zeros(intermediate_size, hidden_size)
    state[f"{prefix}.mlp.up_proj.weight"] = zeros(intermediate_size, hidden_size)
    state[f"{prefix}.mlp.down_proj.weight"] = zeros(hidden_size, intermediate_size)
    return state


def vector(width: int, value: float) -> list[float]:
    return [value for _ in range(width)]


def zeros(rows: int, columns: int) -> list[list[float]]:
    return [[0.0 for _ in range(columns)] for _ in range(rows)]


def identity_rect(rows: int, columns: int) -> list[list[float]]:
    return [[1.0 if row == column else 0.0 for column in range(columns)] for row in range(rows)]


def write_jsonl(path: Path, samples: list[dict[str, str]]) -> None:
    path.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n" for sample in samples),
        encoding="utf-8",
    )


def mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1)
    return ordered[index]


def percent_decrease(before: float, after: float) -> float:
    if before == 0:
        return 0.0
    return ((before - after) / before) * 100.0


def percent_increase(before: float, after: float) -> float:
    if before == 0:
        return 100.0 if after > 0 else 0.0
    return ((after - before) / before) * 100.0


def elapsed_ms(started_at: float) -> float:
    return (time.perf_counter() - started_at) * 1000.0


def render_summary(result: dict[str, Any]) -> str:
    delta = result["delta"]
    timings = result["timings_ms"]
    return "\n".join(
        [
            "ZipML RLM SFT gym",
            f"  optimizer_steps: {result['optimizer_steps']}",
            f"  eval_loss: {result['baseline']['mean_loss']:.4f} -> {result['trained']['mean_loss']:.4f}",
            f"  eval_loss_decrease_pct: {delta['eval_loss_decrease_pct']:.2f}",
            f"  token_accuracy: {result['baseline']['token_accuracy']:.3f} -> {result['trained']['token_accuracy']:.3f}",
            f"  exact_match: {result['baseline']['exact_match_rate']:.3f} -> {result['trained']['exact_match_rate']:.3f}",
            f"  total_ms: {timings['total']:.2f}",
            f"  mean_micro_batch_ms: {timings['mean_micro_batch']:.2f}",
            f"  mean_optimizer_step_ms: {timings['mean_optimizer_step']:.2f}",
            f"  checkpoint_ms: {timings['checkpoint']:.2f}",
            f"  export_ms: {timings['export']:.2f}",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
