from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SITE_PACKAGES = REPO_ROOT / ".zipml" / "pytorch-runtime" / "site-packages"
if SITE_PACKAGES.exists():
    sys.path.insert(0, str(SITE_PACKAGES))
sys.path.insert(0, str(REPO_ROOT / "python"))

from torch_worker.common import require_torch  # noqa: E402
from torch_worker.worker import TrainerWorkerRuntime, WorkerPaths  # noqa: E402


DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Real HF causal-LM RL benchmark")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-0.5B")
    parser.add_argument("--revision")
    parser.add_argument("--work-dir", type=Path, default=Path("gyms/rlm_rl/run-hf"))
    parser.add_argument("--model-cache-dir", type=Path, default=Path("gyms/rlm_sft/hf-cache"))
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--initial-adapter-state-path", type=Path)
    parser.add_argument("--max-train-samples", type=int, default=8)
    parser.add_argument("--max-eval-samples", type=int, default=12)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--choices-per-prompt", type=int, default=3)
    parser.add_argument("--checkpoint-every-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--logprob-batch-size", type=int)
    parser.add_argument("--max-sequence-length", type=int, default=384)
    parser.add_argument("--precision", default="float32", choices=["float32", "bf16", "fp16"])
    parser.add_argument("--device-kind", choices=["auto", "cpu", "gpu", "cuda", "rocm"], default="auto")
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--adapter-alpha", type=float, default=16.0)
    parser.add_argument("--target-module", action="append")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    started_at = time.perf_counter()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "progress.jsonl"
    append_progress(
        progress_path,
        {"event": "start", "elapsed_ms": elapsed_ms(started_at), "model_id": args.model_id},
    )
    model_path, download_ms = resolve_model_snapshot(
        args.model_id,
        revision=args.revision,
        cache_dir=args.model_cache_dir.resolve(),
        local_files_only=args.local_files_only,
    )
    append_progress(
        progress_path,
        {
            "event": "model_resolved",
            "elapsed_ms": elapsed_ms(started_at),
            "download_ms": download_ms,
            "model_path": str(model_path),
        },
    )
    train_samples = load_samples(args.train_jsonl, args.max_train_samples)
    eval_samples = load_samples(args.eval_jsonl, args.max_eval_samples)
    runtime = make_runtime(work_dir)
    timings: dict[str, Any] = {
        "run_updates_ms": [],
        "checkpoints_ms": [],
        "publish_policy_ms": [],
    }
    append_progress(
        progress_path,
        {"event": "start_session_begin", "elapsed_ms": elapsed_ms(started_at)},
    )
    session_id = start_session(
        runtime,
        model_path=model_path,
        model_id=args.model_id,
        revision=args.revision,
        target_modules=args.target_module or DEFAULT_TARGET_MODULES,
        max_sequence_length=args.max_sequence_length,
        precision=args.precision,
        device_kind=None if args.device_kind == "auto" else args.device_kind,
        learning_rate=args.learning_rate,
        kl_coef=args.kl_coef,
        logprob_batch_size=args.logprob_batch_size,
        adapter_rank=args.adapter_rank,
        adapter_alpha=args.adapter_alpha,
        trust_remote_code=args.trust_remote_code,
        initial_adapter_state_path=args.initial_adapter_state_path,
        timings=timings,
        work_dir=work_dir,
    )
    append_progress(
        progress_path,
        {
            "event": "start_session_complete",
            "elapsed_ms": elapsed_ms(started_at),
            "start_session_ms": timings["start_session_ms"],
        },
    )
    train_tasks = build_tasks(train_samples, args.choices_per_prompt)
    eval_tasks = build_tasks(eval_samples, args.choices_per_prompt)
    write_jsonl(work_dir / "train_tasks.jsonl", train_tasks)
    write_jsonl(work_dir / "eval_tasks.jsonl", eval_tasks)
    append_progress(
        progress_path,
        {
            "event": "tasks_built",
            "elapsed_ms": elapsed_ms(started_at),
            "train_tasks": len(train_tasks),
            "eval_tasks": len(eval_tasks),
        },
    )
    baseline = evaluate(runtime, session_id, eval_tasks)
    progress: list[dict[str, Any]] = [
        {
            "event": "baseline",
            "optimizer_step": 0,
            "elapsed_ms": elapsed_ms(started_at),
            "metrics": summarize_eval(baseline),
        }
    ]
    last_checkpoint: dict[str, Any] | None = None
    for update_index in range(1, args.updates + 1):
        replays = build_replays(runtime, session_id, train_tasks, update_index)
        update = run_update(runtime, session_id, update_index, replays, timings)
        if update_index % max(args.checkpoint_every_steps, 1) == 0:
            evaluation = evaluate(runtime, session_id, eval_tasks)
            progress.append(
                {
                    "event": "eval",
                    "optimizer_step": int(update["committed_step"]),
                    "elapsed_ms": elapsed_ms(started_at),
                    "metrics": summarize_eval(evaluation),
                }
            )
            last_checkpoint = write_checkpoint(
                runtime,
                session_id,
                checkpoint_id=f"hf-rl-ckpt-step-{int(update['committed_step']):06d}",
                backend_state_reference=str(update["backend_state_reference"]),
                timings=timings,
            )
    trained = evaluate(runtime, session_id, eval_tasks)
    publication = publish_policy(runtime, session_id, args.updates, timings)
    result = {
        "schema": "zipml.rlm_hf_rl_bench.v1",
        "model_id": args.model_id,
        "model_path": str(model_path),
        "revision": args.revision,
        "updates": args.updates,
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "choices_per_prompt": args.choices_per_prompt,
        "learning_rate": args.learning_rate,
        "kl_coef": args.kl_coef,
        "precision": args.precision,
        "initial_adapter_state_path": (
            None if args.initial_adapter_state_path is None else str(args.initial_adapter_state_path)
        ),
        "download_ms": download_ms,
        "baseline": baseline,
        "trained": trained,
        "delta": {
            "preference_accuracy_increase_pct": percent_increase(
                baseline["preference_accuracy"], trained["preference_accuracy"]
            ),
            "mean_margin_increase": trained["mean_margin"] - baseline["mean_margin"],
            "target_logprob_increase": (
                trained["target_logprob_mean"] - baseline["target_logprob_mean"]
            ),
        },
        "progress": progress,
        "timings_ms": {
            "total": elapsed_ms(started_at),
            "start_session": timings["start_session_ms"],
            "mean_run_update": mean(timings["run_updates_ms"]),
            "p95_run_update": percentile(timings["run_updates_ms"], 0.95),
            "mean_checkpoint": mean(timings["checkpoints_ms"]),
            "publish_policy": mean(timings["publish_policy_ms"]),
        },
        "artifacts": {
            "latest_checkpoint_path": (
                None if last_checkpoint is None else last_checkpoint["checkpoint_path"]
            ),
            "publication_id": publication["publication_id"],
        },
    }
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "latest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for row in progress:
        append_progress(progress_path, row)
    if args.format == "json":
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(render_summary(result))
    return 0


def resolve_model_snapshot(
    model_id: str,
    *,
    revision: str | None,
    cache_dir: Path,
    local_files_only: bool,
) -> tuple[Path, float]:
    started_at = time.perf_counter()
    if Path(model_id).exists():
        return Path(model_id).resolve(), elapsed_ms(started_at)
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        cache_dir=str(cache_dir),
        local_files_only=local_files_only,
        token=token,
        max_workers=1,
    )
    return Path(path), elapsed_ms(started_at)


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
        worker_id="rlm-hf-rl-gym",
        runtime_family="rl",
        protocol="zipml_trainer_worker_v1",
        runtime_generation="rlm-hf-rl-gym-v1",
        worker_version="0.1.0",
        paths=paths,
    )


def start_session(
    runtime: TrainerWorkerRuntime,
    *,
    model_path: Path,
    model_id: str,
    revision: str | None,
    target_modules: list[str],
    max_sequence_length: int,
    precision: str,
    device_kind: str | None,
    learning_rate: float,
    kl_coef: float,
    logprob_batch_size: int | None,
    adapter_rank: int,
    adapter_alpha: float,
    trust_remote_code: bool,
    initial_adapter_state_path: Path | None,
    timings: dict[str, Any],
    work_dir: Path,
) -> str:
    config: dict[str, Any] = {
        "algorithm": "grpo",
        "precision": precision,
        "learning_rate_micros": int(learning_rate * 1_000_000),
        "clip_range_micros": 200_000,
        "value_loss_coef_micros": 0,
        "kl_coef_micros": int(kl_coef * 1_000_000),
        "entropy_coef_micros": 0,
        "max_grad_norm_micros": 1_000_000,
        "minibatch_target_samples": 4,
        "gradient_accumulation_steps": 1,
        "reward_normalization_epsilon_micros": 1_000,
        "off_policy_clip_micros": 250_000,
        "initial_loss_scale": 1.0,
        "reference_model_mode": "replay_logprob",
        "artifact_root": str(work_dir / "artifacts"),
    }
    if device_kind is not None:
        config["device_kind"] = device_kind
    if initial_adapter_state_path is not None:
        config["initial_adapter_state_path"] = str(initial_adapter_state_path.resolve())
    if logprob_batch_size is not None:
        if logprob_batch_size <= 0:
            raise ValueError("--logprob-batch-size must be positive")
        config["logprob_batch_size"] = logprob_batch_size
    response = timed_request(
        runtime,
        {
            "request_id": "hf-rl-start-session",
            "method": "start_session",
            "payload": {
                "trainer_kind": "rl",
                "request": {
                    "identity": {
                        "job": {
                            "job_id": "rlm-hf-rl-gym",
                            "model_version_id": "hf-model-v1",
                            "reference_model_version_id": "hf-reference-v1",
                            "adapter_version_id": "hf-adapter-v1",
                            "reward_model_version_id": "rlm-verifier-reward-v1",
                            "verifier_model_version_id": "rlm-json-tool-verifier-v1",
                        },
                        "assignment": {"device_id": "local"},
                    }
                },
                "assets": {
                    "hf_model": {
                        "model_family": "hf_causal_lm",
                        "model_version_id": "hf-model-v1",
                        "pretrained_model_name_or_path": str(model_path),
                        "source_model_id": model_id,
                        "revision": revision,
                        "tokenizer_revision": revision,
                        "parameter_count": 1,
                        "max_sequence_length": max_sequence_length,
                        "local_files_only": True,
                        "trust_remote_code": trust_remote_code,
                    },
                    "adapter": {
                        "adapter_version_id": "hf-adapter-v1",
                        "adapter_kind": "lora",
                        "rank": adapter_rank,
                        "alpha": adapter_alpha,
                        "target_modules": target_modules,
                    },
                },
                "config": config,
            },
        },
        None,
    )
    timings["start_session_ms"] = response["elapsed_ms"]
    return str(response["session_id"])


def load_samples(path: Path, limit: int) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        prompt = str(payload.get("prompt") or "").strip()
        response = str(payload.get("response") or "").strip()
        if not prompt or not response:
            raise ValueError(f"{path}:{line_number} must contain prompt and response")
        output.append({"prompt": prompt, "response": response})
        if len(output) >= limit:
            break
    if not output:
        raise ValueError(f"{path} did not contain usable samples")
    return output


def build_tasks(
    samples: list[dict[str, str]],
    choices_per_prompt: int,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    responses = [sample["response"] for sample in samples]
    for index, sample in enumerate(samples):
        choices = [sample["response"]]
        for offset in range(1, len(responses) + 1):
            if len(choices) >= choices_per_prompt:
                break
            candidate = responses[(index + offset) % len(responses)]
            if candidate not in choices:
                choices.append(candidate)
        while len(choices) < choices_per_prompt:
            fallback = deterministic_distractor(sample["response"], len(choices))
            if fallback not in choices:
                choices.append(fallback)
            else:
                choices.append(f"{fallback} distractor_{len(choices)}")
        tasks.append(
            {
                "prompt_id": f"task-{index:05d}",
                "prompt": sample["prompt"],
                "target": sample["response"],
                "choices": choices,
            }
        )
    if not tasks:
        raise ValueError("no HF RL tasks fit max_sequence_length")
    return tasks


def deterministic_distractor(target: str, index: int) -> str:
    tokens = target.split()
    if len(tokens) > 1:
        return " ".join(reversed(tokens))
    if tokens:
        return f"{tokens[0]} invalid_{index}"
    return f"invalid_response_{index}"


def build_replays(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    tasks: list[dict[str, Any]],
    update_index: int,
) -> list[dict[str, Any]]:
    loaded = runtime.rl.loaded_hf_sessions[session_id]
    replays: list[dict[str, Any]] = []
    for task in tasks:
        samples: list[dict[str, Any]] = []
        old_policy_logprobs = response_logprobs(
            runtime,
            loaded,
            [(task["prompt"], completion) for completion in task["choices"]],
        )
        for choice_index, completion in enumerate(task["choices"]):
            reward = 1.0 if completion == task["target"] else -1.0
            old_policy_logprob = old_policy_logprobs[choice_index]
            samples.append(
                {
                    "prompt_id": f"{task['prompt_id']}:{choice_index}",
                    "prompt_text": task["prompt"],
                    "completion_text": completion,
                    "policy_logprob_micros": float_to_micros(old_policy_logprob),
                    "reference_logprob_micros": float_to_micros(old_policy_logprob),
                    "final_reward_micros": float_to_micros(reward),
                    "verifier_verdict": "pass" if reward > 0 else "reject",
                    "output_token_count": len(completion.split()),
                }
            )
        replays.append(
            {
                "replay_trace_id": f"hf-rl-{update_index:05d}-{task['prompt_id']}",
                "rollout_samples": samples,
            }
        )
    return replays


def run_update(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    update_index: int,
    replays: list[dict[str, Any]],
    timings: dict[str, Any],
) -> dict[str, Any]:
    return timed_request(
        runtime,
        {
            "request_id": f"hf-rl-update-{update_index:05d}",
            "session_id": session_id,
            "method": "run_rl_update",
            "payload": {
                "trainer_kind": "rl",
                "request": {
                    "update_id": f"hf-rl-update-{update_index:05d}",
                    "target_policy_sequence": update_index,
                    "admitted_replays": replays,
                },
            },
        },
        timings["run_updates_ms"],
    )


def write_checkpoint(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    *,
    checkpoint_id: str,
    backend_state_reference: str,
    timings: dict[str, Any],
) -> dict[str, Any]:
    return timed_request(
        runtime,
        {
            "request_id": f"hf-rl-checkpoint-{checkpoint_id}",
            "session_id": session_id,
            "method": "write_checkpoint",
            "payload": {
                "trainer_kind": "rl",
                "checkpoint": {
                    "backend_state_reference": backend_state_reference,
                    "record": {
                        "checkpoint_id": checkpoint_id,
                        "checkpoint_kind": "hf_rl_lora_policy",
                    },
                },
            },
        },
        timings["checkpoints_ms"],
    )


def publish_policy(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    policy_sequence: int,
    timings: dict[str, Any],
) -> dict[str, Any]:
    return timed_request(
        runtime,
        {
            "request_id": "hf-rl-publish-policy",
            "session_id": session_id,
            "method": "publish_policy",
            "payload": {
                "trainer_kind": "rl",
                "publication": {
                    "publication_id": f"hf-rl-policy-{policy_sequence:06d}",
                    "policy": {"sequence": policy_sequence},
                    "published_for": "rlm_hf_rl_gym",
                },
            },
        },
        timings["publish_policy_ms"],
    )


def evaluate(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    loaded = runtime.rl.loaded_hf_sessions[session_id]
    rows: list[dict[str, Any]] = []
    wins = 0
    margins: list[float] = []
    target_logprobs: list[float] = []
    best_bad_logprobs: list[float] = []
    for task in tasks:
        logprobs = response_logprobs(
            runtime,
            loaded,
            [(task["prompt"], completion) for completion in task["choices"]],
        )
        scored = [
            {
                "completion": completion,
                "logprob": logprobs[index],
                "is_target": completion == task["target"],
            }
            for index, completion in enumerate(task["choices"])
        ]
        target = next(row for row in scored if row["is_target"])
        non_targets = [row for row in scored if not row["is_target"]]
        best_bad = max(non_targets, key=lambda row: row["logprob"])
        selected = max(scored, key=lambda row: row["logprob"])
        target_preferred = bool(selected["is_target"])
        wins += 1 if target_preferred else 0
        margin = float(target["logprob"]) - float(best_bad["logprob"])
        margins.append(margin)
        target_logprobs.append(float(target["logprob"]))
        best_bad_logprobs.append(float(best_bad["logprob"]))
        rows.append(
            {
                "prompt_id": task["prompt_id"],
                "prompt": task["prompt"],
                "target": task["target"],
                "selected": selected["completion"],
                "target_logprob": target["logprob"],
                "best_bad_completion": best_bad["completion"],
                "best_bad_logprob": best_bad["logprob"],
                "margin": margin,
                "target_preferred": target_preferred,
            }
        )
    return {
        "preference_accuracy": wins / max(len(tasks), 1),
        "mean_margin": mean(margins),
        "target_logprob_mean": mean(target_logprobs),
        "best_bad_logprob_mean": mean(best_bad_logprobs),
        "tasks": rows,
    }


def response_logprob(
    runtime: TrainerWorkerRuntime,
    loaded: Any,
    prompt: str,
    completion: str,
    *,
    model: str = "policy",
) -> float:
    return response_logprobs(runtime, loaded, [(prompt, completion)], model=model)[0]


def response_logprobs(
    runtime: TrainerWorkerRuntime,
    loaded: Any,
    pairs: list[tuple[str, str]],
    *,
    model: str = "policy",
) -> list[float]:
    selected_model = loaded.policy_model if model == "policy" else loaded.reference_model
    if selected_model is None:
        raise ValueError(f"HF RL bench model {model!r} is not loaded")
    with require_torch().no_grad():
        values = runtime.rl._hf_response_logprobs(loaded, selected_model, pairs)
    return [float(value.detach().cpu().item()) for value in values]


def summarize_eval(evaluation: dict[str, Any]) -> dict[str, float]:
    return {
        "preference_accuracy": float(evaluation["preference_accuracy"]),
        "mean_margin": float(evaluation["mean_margin"]),
        "target_logprob_mean": float(evaluation["target_logprob_mean"]),
        "best_bad_logprob_mean": float(evaluation["best_bad_logprob_mean"]),
    }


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def append_progress(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def float_to_micros(value: float) -> int:
    return int(round(value * 1_000_000.0))


def mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1)
    return ordered[index]


def percent_increase(before: float, after: float) -> float:
    if before == 0:
        return 100.0 if after > 0 else 0.0
    return ((after - before) / abs(before)) * 100.0


def elapsed_ms(started_at: float) -> float:
    return (time.perf_counter() - started_at) * 1000.0


def render_summary(result: dict[str, Any]) -> str:
    delta = result["delta"]
    timings = result["timings_ms"]
    return "\n".join(
        [
            "ZipML HF RLM RL benchmark",
            f"model: {result['model_id']}",
            f"updates: {result['updates']}",
            f"tasks train/eval: {result['train_tasks']} / {result['eval_tasks']}",
            f"preference accuracy: {result['baseline']['preference_accuracy']:.2%} -> {result['trained']['preference_accuracy']:.2%}",
            f"mean margin: {result['baseline']['mean_margin']:.4f} -> {result['trained']['mean_margin']:.4f}",
            f"mean margin increased by: {delta['mean_margin_increase']:.4f}",
            f"target logprob increased by: {delta['target_logprob_increase']:.4f}",
            f"wall clock: {timings['total']:.2f} ms",
            f"run_update mean/p95: {timings['mean_run_update']:.2f} / {timings['p95_run_update']:.2f} ms",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
