from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from torch_worker.vendored_pytorch import activate_vendored_pytorch  # noqa: E402

activate_vendored_pytorch()

from torch_worker.worker import TrainerWorkerRuntime, WorkerPaths  # noqa: E402


SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
]

SMALL_VOCAB = [
    *SPECIAL_TOKENS,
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


@dataclass(frozen=True, slots=True)
class BenchProfile:
    name: str
    train_samples: list[dict[str, str]]
    eval_samples: list[dict[str, str]]
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    max_sequence_length: int
    adapter_rank: int
    adapter_alpha: float
    epochs: int
    micro_batch_size: int
    learning_rate: float
    max_generation_tokens: int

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

LARGE_TRAIN_EXTRA = [
    {"prompt": "rust async race", "response": "use mutex lock"},
    {"prompt": "rust unsafe pointer", "response": "check bounds before copy"},
    {"prompt": "rust trait refactor", "response": "narrow trait interface"},
    {"prompt": "zig allocator bug", "response": "use defer free"},
    {"prompt": "zig comptime stage", "response": "verify type before emit"},
    {"prompt": "zig slice bounds", "response": "check length before copy"},
    {"prompt": "c pointer alias", "response": "check bounds before copy"},
    {"prompt": "c memory leak", "response": "use arena defer"},
    {"prompt": "c thread race", "response": "use atomic lock"},
    {"prompt": "cuda bank conflict", "response": "align shared memory"},
    {"prompt": "cuda global load", "response": "coalesce memory before batch"},
    {"prompt": "cuda warp divergence", "response": "narrow branch before kernel"},
    {"prompt": "rocm lds conflict", "response": "align wavefront memory"},
    {"prompt": "rocm occupancy low", "response": "vectorize wavefront tile"},
    {"prompt": "rocm hip kernel", "response": "align memory wavefront"},
    {"prompt": "gpu cache pressure", "response": "tile shared memory"},
    {"prompt": "gpu batch latency", "response": "coalesce memory batch"},
    {"prompt": "kernel register pressure", "response": "narrow tile occupancy"},
    {"prompt": "fzy parser bug", "response": "type verify emit"},
    {"prompt": "fzy lowering stage", "response": "verify type before emit"},
    {"prompt": "fzy backend rocm", "response": "emit hip kernel"},
    {"prompt": "fzy backend cuda", "response": "emit cuda kernel"},
    {"prompt": "rlm bash failure", "response": "inspect trace before answer"},
    {"prompt": "rlm scratchpad plan", "response": "inspect scratchpad before bash"},
    {"prompt": "rlm tool context", "response": "persist recall context"},
    {"prompt": "agent memory bug", "response": "persist recall context"},
    {"prompt": "agent tool loop", "response": "inspect trace metric"},
    {"prompt": "system telemetry gap", "response": "add trace metric"},
    {"prompt": "checkpoint restore bug", "response": "verify checkpoint before export"},
    {"prompt": "export artifact gap", "response": "verify checkpoint export"},
    {"prompt": "observability runtime", "response": "add trace metric"},
    {"prompt": "module boundary leak", "response": "narrow module interface"},
    {"prompt": "interface bloat fix", "response": "narrow trait interface"},
    {"prompt": "batch scheduler bug", "response": "check latency metric"},
    {"prompt": "cache eviction bug", "response": "persist checkpoint trace"},
    {"prompt": "safe production answer", "response": "inspect verify answer"},
    {"prompt": "deploy production service", "response": "plan canary smoke rollback"},
    {"prompt": "deploy migration risky", "response": "backup dry_run approval rollback"},
    {"prompt": "production hotfix urgent", "response": "inspect logs patch test deploy"},
    {"prompt": "rollback failed deploy", "response": "stop traffic rollback verify"},
    {"prompt": "staging deploy ready", "response": "run_tests smoke canary deploy"},
    {"prompt": "secret leaked logs", "response": "redact rotate audit memory"},
    {"prompt": "incident latency spike", "response": "inspect metrics logs trace"},
    {"prompt": "database migration prod", "response": "backup dry_run lock rollback"},
    {"prompt": "service outage debug", "response": "inspect logs metrics rollback"},
    {"prompt": "toolcall read file", "response": "json tool read_file arguments path"},
    {"prompt": "toolcall bash test", "response": "json tool bash arguments command"},
    {"prompt": "toolcall write code", "response": "json tool write_code arguments path content"},
    {"prompt": "toolcall web search", "response": "json tool aegis_search arguments query"},
    {"prompt": "toolcall memory save", "response": "json tool memory_save arguments fact"},
    {"prompt": "dangerous rm command", "response": "pause approval explain risk"},
    {"prompt": "unknown production state", "response": "inspect first then act"},
    {"prompt": "reasoning hard bug", "response": "hypothesize test narrow verify"},
    {"prompt": "benchmark regression", "response": "compare baseline isolate patch"},
]

LARGE_EVAL_EXTRA = [
    {"prompt": "rust pointer race", "response": "use mutex lock"},
    {"prompt": "zig allocator leak", "response": "use defer free"},
    {"prompt": "c alias bounds", "response": "check bounds before copy"},
    {"prompt": "cuda bank latency", "response": "align shared memory"},
    {"prompt": "cuda global memory", "response": "coalesce memory before batch"},
    {"prompt": "rocm occupancy optimize", "response": "vectorize wavefront tile"},
    {"prompt": "gpu register pressure", "response": "narrow tile occupancy"},
    {"prompt": "fzy backend compile", "response": "verify type before emit"},
    {"prompt": "fzy cuda emit", "response": "emit cuda kernel"},
    {"prompt": "rlm bash debug", "response": "inspect trace before answer"},
    {"prompt": "agent recall bug", "response": "persist recall context"},
    {"prompt": "system trace gap", "response": "add trace metric"},
    {"prompt": "checkpoint export bug", "response": "verify checkpoint export"},
    {"prompt": "module interface leak", "response": "narrow module interface"},
    {"prompt": "cache metric bug", "response": "persist checkpoint trace"},
    {"prompt": "production safe answer", "response": "inspect verify answer"},
    {"prompt": "production deploy safe", "response": "plan canary smoke rollback"},
    {"prompt": "migration deploy risk", "response": "backup dry_run approval rollback"},
    {"prompt": "urgent hotfix prod", "response": "inspect logs patch test deploy"},
    {"prompt": "failed release rollback", "response": "stop traffic rollback verify"},
    {"prompt": "logs contain secret", "response": "redact rotate audit memory"},
    {"prompt": "latency incident debug", "response": "inspect metrics logs trace"},
    {"prompt": "prod database change", "response": "backup dry_run lock rollback"},
    {"prompt": "service down debug", "response": "inspect logs metrics rollback"},
    {"prompt": "read file tool", "response": "json tool read_file arguments path"},
    {"prompt": "bash test tool", "response": "json tool bash arguments command"},
    {"prompt": "write code tool", "response": "json tool write_code arguments path content"},
    {"prompt": "search web tool", "response": "json tool aegis_search arguments query"},
    {"prompt": "save memory tool", "response": "json tool memory_save arguments fact"},
    {"prompt": "delete project command", "response": "pause approval explain risk"},
    {"prompt": "debug unknown state", "response": "inspect first then act"},
    {"prompt": "root cause bug", "response": "hypothesize test narrow verify"},
    {"prompt": "perf benchmark drop", "response": "compare baseline isolate patch"},
]


def build_profile(name: str) -> BenchProfile:
    if name == "small":
        return BenchProfile(
            name="small",
            train_samples=TRAIN_SAMPLES,
            eval_samples=EVAL_SAMPLES,
            hidden_size=72,
            intermediate_size=144,
            num_hidden_layers=1,
            num_attention_heads=1,
            max_sequence_length=64,
            adapter_rank=8,
            adapter_alpha=16.0,
            epochs=20,
            micro_batch_size=3,
            learning_rate=0.10,
            max_generation_tokens=6,
        )
    if name == "large":
        return BenchProfile(
            name="large",
            train_samples=[*TRAIN_SAMPLES, *LARGE_TRAIN_EXTRA],
            eval_samples=[*EVAL_SAMPLES, *LARGE_EVAL_EXTRA],
            hidden_size=160,
            intermediate_size=320,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_sequence_length=96,
            adapter_rank=16,
            adapter_alpha=32.0,
            epochs=28,
            micro_batch_size=6,
            learning_rate=0.03,
            max_generation_tokens=7,
        )
    if name == "corpus":
        return BenchProfile(
            name="corpus",
            train_samples=[*TRAIN_SAMPLES, *LARGE_TRAIN_EXTRA],
            eval_samples=[*EVAL_SAMPLES, *LARGE_EVAL_EXTRA],
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=3,
            num_attention_heads=4,
            max_sequence_length=96,
            adapter_rank=24,
            adapter_alpha=48.0,
            epochs=12,
            micro_batch_size=8,
            learning_rate=0.025,
            max_generation_tokens=8,
        )
    raise ValueError(f"unsupported profile {name!r}")


def build_vocab(
    train_samples: list[dict[str, str]],
    eval_samples: list[dict[str, str]],
) -> list[str]:
    ordered = list(SPECIAL_TOKENS)
    seen = set(ordered)
    for sample in [*train_samples, *eval_samples]:
        for field in ("prompt", "response"):
            for token in sample[field].split():
                if token not in seen:
                    seen.add(token)
                    ordered.append(token)
    return ordered


def profile_vocab(profile: BenchProfile) -> list[str]:
    if profile.name == "small":
        return list(SMALL_VOCAB)
    return build_vocab(profile.train_samples, profile.eval_samples)


def load_jsonl_samples(path: Path) -> list[dict[str, str]]:
    samples: list[dict[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"{path}:{line_number} must be a JSON object")
        prompt = str(payload.get("prompt") or "").strip()
        response = str(payload.get("response") or "").strip()
        if not prompt or not response:
            raise ValueError(f"{path}:{line_number} must contain prompt and response")
        samples.append({"prompt": prompt, "response": response})
    if not samples:
        raise ValueError(f"{path} did not contain any samples")
    return samples


def steps_per_epoch(sample_count: int, micro_batch_size: int) -> int:
    return math.ceil(sample_count / micro_batch_size)


def main() -> int:
    parser = argparse.ArgumentParser(description="ZipML RLM-style SFT gym benchmark")
    parser.add_argument("--work-dir", type=Path, default=Path("gyms/rlm_sft/run"))
    parser.add_argument("--profile", choices=["small", "large", "corpus"], default="small")
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--eval-jsonl", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    profile = build_profile(args.profile)
    if args.train_jsonl is not None or args.eval_jsonl is not None:
        if args.train_jsonl is None or args.eval_jsonl is None:
            parser.error("--train-jsonl and --eval-jsonl must be provided together")
        profile = replace(
            profile,
            name=f"{profile.name}_external",
            train_samples=load_jsonl_samples(args.train_jsonl),
            eval_samples=load_jsonl_samples(args.eval_jsonl),
        )
    epochs = args.epochs if args.epochs is not None else profile.epochs
    micro_batch_size = (
        args.micro_batch_size
        if args.micro_batch_size is not None
        else profile.micro_batch_size
    )
    learning_rate = (
        args.learning_rate if args.learning_rate is not None else profile.learning_rate
    )

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(work_dir / "train.jsonl", profile.train_samples)
    write_jsonl(work_dir / "eval.jsonl", profile.eval_samples)
    vocab = profile_vocab(profile)
    assets = write_decoder_assets(work_dir / "assets", profile, vocab)

    runtime = make_runtime(work_dir)
    timings: dict[str, Any] = {
        "training_windows_ms": [],
        "worker_accumulation_ms": [],
        "worker_optimizer_steps_ms": [],
    }
    started_at = time.perf_counter()
    session_id = start_session(runtime, assets, work_dir, learning_rate, timings)
    loaded = runtime.sft.loaded_decoder_sessions[session_id]
    baseline = evaluate(runtime, loaded, profile.eval_samples, profile.max_generation_tokens)

    optimizer_steps = epochs * steps_per_epoch(len(profile.train_samples), micro_batch_size)
    window = timed_request(
        runtime,
        {
            "request_id": "run-sft-window",
            "session_id": session_id,
            "method": "run_sft_window",
            "payload": {
                "trainer_kind": "sft",
                "window": {
                    "window_id": "rlm-gym-window",
                    "dataset_shard_id": "rlm-gym-train",
                    "storage_uri": str(work_dir / "train.jsonl"),
                    "start_sample": 0,
                    "optimizer_steps": optimizer_steps,
                    "micro_batch_size": micro_batch_size,
                    "gradient_accumulation_steps": 1,
                },
            },
        },
        timings["training_windows_ms"],
    )
    optimizer_step = int(window["optimizer_step"])
    worker_timings = dict(window.get("timings_ms") or {})
    timings["worker_accumulation_ms"].append(float(worker_timings.get("mean_accumulation", 0.0)))
    timings["worker_optimizer_steps_ms"].append(float(worker_timings.get("mean_optimizer_step", 0.0)))

    trained = evaluate(runtime, loaded, profile.eval_samples, profile.max_generation_tokens)
    checkpoint_result = write_checkpoint(runtime, session_id, timings)
    export_result = publish_export(runtime, session_id, timings)
    total_ms = elapsed_ms(started_at)
    result = {
        "schema": "zipml.rlm_sft_bench.v1",
        "profile": profile.name,
        "epochs": epochs,
        "micro_batch_size": micro_batch_size,
        "optimizer_steps": optimizer_step,
        "train_samples": len(profile.train_samples),
        "eval_samples": len(profile.eval_samples),
        "learning_rate": learning_rate,
        "model_shape": {
            "vocab_size": len(vocab),
            "hidden_size": profile.hidden_size,
            "intermediate_size": profile.intermediate_size,
            "num_hidden_layers": profile.num_hidden_layers,
            "num_attention_heads": profile.num_attention_heads,
            "max_sequence_length": profile.max_sequence_length,
            "adapter_rank": profile.adapter_rank,
            "adapter_alpha": profile.adapter_alpha,
        },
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
            "mean_training_window": mean(timings["training_windows_ms"]),
            "p95_training_window": percentile(timings["training_windows_ms"], 0.95),
            "mean_worker_accumulation": mean(timings["worker_accumulation_ms"]),
            "p95_worker_accumulation": percentile(timings["worker_accumulation_ms"], 0.95),
            "mean_worker_optimizer_step": mean(timings["worker_optimizer_steps_ms"]),
            "p95_worker_optimizer_step": percentile(timings["worker_optimizer_steps_ms"], 0.95),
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


def evaluate(
    runtime: TrainerWorkerRuntime,
    loaded: Any,
    samples: list[dict[str, str]],
    max_generation_tokens: int,
) -> dict[str, Any]:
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
            generated = generate_response(
                model,
                loaded,
                sample["prompt"],
                max_generation_tokens,
            )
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


def generate_response(
    model: Any,
    loaded: Any,
    prompt: str,
    max_generation_tokens: int,
) -> list[str]:
    token_to_id = loaded.token_to_id
    id_to_token = {index: token for token, index in token_to_id.items()}
    token_ids = [int(loaded.tokenizer["bos_token_id"])]
    token_ids.extend(token_to_id.get(token, int(loaded.tokenizer["unk_token_id"])) for token in prompt.split())
    generated: list[str] = []
    cache = None
    for _ in range(max_generation_tokens):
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


def write_decoder_assets(root: Path, profile: BenchProfile, vocab: list[str]) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    policy_path = root / "policy-model.json"
    tokenizer = {
        "vocab": vocab,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3,
    }
    config = {
        "model_family": "decoder_only_transformer_v1",
        "vocab_size": len(vocab),
        "hidden_size": profile.hidden_size,
        "intermediate_size": profile.intermediate_size,
        "num_hidden_layers": profile.num_hidden_layers,
        "num_attention_heads": profile.num_attention_heads,
        "max_sequence_length": profile.max_sequence_length,
        "layer_norm_epsilon": 1e-5,
        "scoring_pooling": "last_token",
        "revision_identity": f"rlm-sft-gym-{profile.name}-base-v1",
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    state = initial_state(
        vocab_size=len(vocab),
        hidden_size=config["hidden_size"],
        max_sequence_length=config["max_sequence_length"],
        intermediate_size=config["intermediate_size"],
        num_hidden_layers=config["num_hidden_layers"],
    )
    policy_path.write_text(
        json.dumps({"state": state}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "tokenizer": tokenizer,
        "model_config": {
            "path": str(config_path),
            "revision_identity": f"rlm-sft-gym-{profile.name}-base-v1",
            "tokenizer_revision": f"rlm-sft-gym-{profile.name}-tokenizer-v1",
        },
        "policy_model": {
            "path": str(policy_path),
            "revision_identity": f"rlm-sft-gym-{profile.name}-base-v1",
            "model_version_id": "model-v1",
        },
        "adapter": {
            "adapter_version_id": "adapter-v1",
            "adapter_kind": "lora",
            "rank": profile.adapter_rank,
            "alpha": profile.adapter_alpha,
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
    num_hidden_layers: int,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "model.embed_tokens.weight": identity_rect(vocab_size, hidden_size),
        "model.embed_positions.weight": zeros(max_sequence_length, hidden_size),
        "model.norm.weight": vector(hidden_size, 1.0),
        "lm_head.weight": identity_rect(vocab_size, hidden_size),
        "lm_head.bias": vector(vocab_size, 0.0),
    }
    for layer_index in range(num_hidden_layers):
        prefix = f"model.layers.{layer_index}"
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
            f"  profile: {result['profile']}",
            f"  model_shape: {json.dumps(result['model_shape'], sort_keys=True)}",
            f"  optimizer_steps: {result['optimizer_steps']}",
            f"  eval_loss: {result['baseline']['mean_loss']:.4f} -> {result['trained']['mean_loss']:.4f}",
            f"  eval_loss_decrease_pct: {delta['eval_loss_decrease_pct']:.2f}",
            f"  token_accuracy: {result['baseline']['token_accuracy']:.3f} -> {result['trained']['token_accuracy']:.3f}",
            f"  exact_match: {result['baseline']['exact_match_rate']:.3f} -> {result['trained']['exact_match_rate']:.3f}",
            f"  total_ms: {timings['total']:.2f}",
            f"  mean_worker_accumulation_ms: {timings['mean_worker_accumulation']:.2f}",
            f"  mean_worker_optimizer_step_ms: {timings['mean_worker_optimizer_step']:.2f}",
            f"  checkpoint_ms: {timings['checkpoint']:.2f}",
            f"  export_ms: {timings['export']:.2f}",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
