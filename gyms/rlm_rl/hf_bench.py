from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SITE_PACKAGES = REPO_ROOT / ".zipml" / "pytorch-runtime" / "site-packages"
if SITE_PACKAGES.exists():
    sys.path.insert(0, str(SITE_PACKAGES))
sys.path.insert(0, str(REPO_ROOT / "python"))

from torch_worker.worker import TrainerWorkerRuntime, WorkerPaths  # noqa: E402


def _load_hf_sft_bench_module() -> Any:
    module_path = REPO_ROOT / "gyms" / "rlm_sft" / "hf_bench.py"
    spec = importlib.util.spec_from_file_location("rlm_hf_sft_bench", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load HF SFT bench helpers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["rlm_hf_sft_bench"] = module
    spec.loader.exec_module(module)
    return module


HF_SFT = _load_hf_sft_bench_module()


@dataclass(frozen=True, slots=True)
class HfRlChoice:
    completion: str
    reward: float
    verdict: str


@dataclass(frozen=True, slots=True)
class HfRlTask:
    prompt_id: str
    prompt: str
    target: str
    choices: tuple[HfRlChoice, ...]


def main() -> int:
    parser = argparse.ArgumentParser(description="HF causal-LM RL continuation benchmark")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-0.5B")
    parser.add_argument("--revision")
    parser.add_argument("--work-dir", type=Path, default=Path("gyms/rlm_rl/run-hf"))
    parser.add_argument("--model-cache-dir", type=Path, default=Path("gyms/rlm_sft/hf-cache"))
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--seed-adapter-checkpoint-path", type=Path, required=True)
    parser.add_argument("--max-train-samples", type=int, default=24)
    parser.add_argument("--max-eval-samples", type=int, default=16)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--max-sequence-length", type=int, default=384)
    parser.add_argument("--precision", default="float32", choices=["float32", "bf16", "fp16"])
    parser.add_argument("--device-kind", choices=["auto", "cpu", "gpu", "cuda", "rocm"], default="auto")
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--adapter-alpha", type=float, default=16.0)
    parser.add_argument("--target-module", action="append")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    train_samples = HF_SFT.load_samples(args.train_jsonl, args.max_train_samples)
    eval_samples = HF_SFT.load_samples(args.eval_jsonl, args.max_eval_samples)
    started_at = time.perf_counter()
    model_path, download_ms = HF_SFT.resolve_model_snapshot(
        args.model_id,
        revision=args.revision,
        cache_dir=args.model_cache_dir.resolve(),
        local_files_only=args.local_files_only,
    )
    runtime = make_runtime(work_dir)
    timings: dict[str, Any] = {
        "run_updates_ms": [],
        "checkpoints_ms": [],
        "publish_policy_ms": [],
    }
    session_id = start_session(
        runtime,
        model_path=model_path,
        model_id=args.model_id,
        revision=args.revision,
        target_modules=args.target_module or HF_SFT.DEFAULT_TARGET_MODULES,
        max_sequence_length=args.max_sequence_length,
        precision=args.precision,
        device_kind=args.device_kind,
        learning_rate=args.learning_rate,
        kl_coef=args.kl_coef,
        adapter_rank=args.adapter_rank,
        adapter_alpha=args.adapter_alpha,
        trust_remote_code=args.trust_remote_code,
        seed_adapter_checkpoint_path=args.seed_adapter_checkpoint_path.resolve(),
        timings=timings,
        work_dir=work_dir,
    )
    loaded = runtime.rl.loaded_hf_sessions[session_id]
    train_tasks = build_tasks(
        loaded,
        train_samples,
        max_sequence_length=args.max_sequence_length,
        limit=args.max_train_samples,
    )
    eval_tasks = build_tasks(
        loaded,
        eval_samples,
        max_sequence_length=args.max_sequence_length,
        limit=args.max_eval_samples,
    )
    write_tasks(work_dir / "train_tasks.jsonl", train_tasks)
    write_tasks(work_dir / "eval_tasks.jsonl", eval_tasks)
    baseline = evaluate(runtime, session_id, eval_tasks)
    progress: list[dict[str, Any]] = [
        {
            "event": "baseline",
            "optimizer_step": 0,
            "elapsed_ms": elapsed_ms(started_at),
            "metrics": compact_eval(baseline),
        }
    ]
    last_checkpoint: dict[str, Any] | None = None
    for update_index in range(1, args.updates + 1):
        replays = build_replays(runtime, session_id, train_tasks, update_index)
        update = run_update(runtime, session_id, update_index, replays, timings)
        if update_index == 1 or update_index % max(args.checkpoint_every, 1) == 0:
            evaluation = evaluate(runtime, session_id, eval_tasks)
            progress.append(
                {
                    "event": "eval",
                    "update": update_index,
                    "optimizer_step": update["committed_step"],
                    "elapsed_ms": elapsed_ms(started_at),
                    "metrics": compact_eval(evaluation),
                }
            )
            last_checkpoint = write_checkpoint(
                runtime,
                session_id,
                checkpoint_id=f"hf-rl-step-{update_index:06d}",
                backend_state_reference=str(update["backend_state_reference"]),
                timings=timings,
            )
    trained = evaluate(runtime, session_id, eval_tasks)
    publication = publish_policy(runtime, session_id, args.updates, timings)
    total_ms = elapsed_ms(started_at)
    result = {
        "schema": "zipml.rlm_hf_rl_bench.v1",
        "model_id": args.model_id,
        "revision": args.revision,
        "updates": args.updates,
        "learning_rate": args.learning_rate,
        "kl_coef": args.kl_coef,
        "precision": args.precision,
        "device_kind": loaded.device_kind,
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "seed_adapter_checkpoint_path": str(args.seed_adapter_checkpoint_path.resolve()),
        "download_ms": download_ms,
        "baseline": baseline,
        "trained": trained,
        "delta": {
            "mean_margin_increase": trained["mean_margin"] - baseline["mean_margin"],
            "mean_margin_increase_pct": percent_increase(
                baseline["mean_margin"], trained["mean_margin"]
            ),
            "preference_accuracy_increase_pct": percent_increase(
                baseline["preference_accuracy"], trained["preference_accuracy"]
            ),
            "target_logprob_increase": (
                trained["target_logprob_mean"] - baseline["target_logprob_mean"]
            ),
        },
        "progress": progress,
        "timings_ms": {
            "total": total_ms,
            "start_session": timings["start_session_ms"],
            "mean_run_update": mean(timings["run_updates_ms"]),
            "p95_run_update": percentile(timings["run_updates_ms"], 0.95),
            "mean_checkpoint": mean(timings["checkpoints_ms"]),
            "p95_checkpoint": percentile(timings["checkpoints_ms"], 0.95),
            "publish_policy": mean(timings["publish_policy_ms"]),
        },
        "artifacts": {
            "latest_checkpoint_path": None
            if last_checkpoint is None
            else last_checkpoint["checkpoint_path"],
            "publication_id": publication["publication_id"],
        },
    }
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "latest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (results_dir / "progress.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in progress),
        encoding="utf-8",
    )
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
    device_kind: str,
    learning_rate: float,
    kl_coef: float,
    adapter_rank: int,
    adapter_alpha: float,
    trust_remote_code: bool,
    seed_adapter_checkpoint_path: Path,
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
        "off_policy_clip_micros": 200_000,
        "initial_loss_scale": 128.0,
        "artifact_root": str(work_dir / "artifacts"),
        "seed_adapter_checkpoint_path": str(seed_adapter_checkpoint_path),
    }
    if device_kind != "auto":
        config["device_kind"] = device_kind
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
                            "verifier_model_version_id": "rlm-verifier-v1",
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


def build_tasks(
    loaded: Any,
    samples: list[dict[str, str]],
    *,
    max_sequence_length: int,
    limit: int,
) -> list[HfRlTask]:
    tasks: list[HfRlTask] = []
    responses = [str(sample["response"]).strip() for sample in samples if str(sample.get("response") or "").strip()]
    for index, sample in enumerate(samples):
        if len(tasks) >= limit:
            break
        prompt = str(sample["prompt"]).strip()
        target = str(sample["response"]).strip()
        if not prompt or not target:
            continue
        distractors = distractor_responses(target, responses)
        choices = (
            HfRlChoice(target, 1.0, "pass"),
            HfRlChoice(distractors[0], -0.55, "reject"),
            HfRlChoice(safe_distractor(distractors[1]), -0.25, "reject"),
        )
        task = HfRlTask(
            prompt_id=f"sample-{index:05d}",
            prompt=prompt,
            target=target,
            choices=choices,
        )
        if task_token_length(loaded, task) <= max_sequence_length:
            tasks.append(task)
    if not tasks:
        raise ValueError("no HF RL tasks fit max_sequence_length")
    return tasks


def distractor_responses(target: str, responses: list[str]) -> list[str]:
    alternatives = [response for response in responses if response != target]
    fallback = [
        "I will inspect the code and answer directly without using the required tool.",
        "{\"tool\":\"bash\",\"arguments\":{\"command\":\"echo unresolved\"}}",
        "The fix is probably simple; proceed without verification.",
    ]
    output = [*alternatives[:2], *fallback]
    return output[:2]


def safe_distractor(value: str) -> str:
    return value if value.strip() else "The task is complete without additional verification."


def task_token_length(loaded: Any, task: HfRlTask) -> int:
    max_choice = max(
        len(loaded.tokenizer.encode(choice.completion, add_special_tokens=False))
        for choice in task.choices
    )
    return len(loaded.tokenizer.encode(task.prompt, add_special_tokens=True)) + max_choice + 1


def build_replays(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    tasks: list[HfRlTask],
    update_index: int,
) -> list[dict[str, Any]]:
    loaded = runtime.rl.loaded_hf_sessions[session_id]
    replays: list[dict[str, Any]] = []
    for task in tasks:
        samples: list[dict[str, Any]] = []
        for choice_index, choice in enumerate(task.choices):
            policy_logprob = response_logprob(runtime, loaded, task.prompt, choice.completion)
            reference_logprob = response_logprob(
                runtime,
                loaded,
                task.prompt,
                choice.completion,
                reference=True,
            )
            samples.append(
                {
                    "prompt_id": f"{task.prompt_id}:{choice_index}",
                    "prompt_text": task.prompt,
                    "completion_text": choice.completion,
                    "policy_logprob_micros": float_to_micros(policy_logprob),
                    "reference_logprob_micros": float_to_micros(reference_logprob),
                    "final_reward_micros": float_to_micros(choice.reward),
                    "verifier_verdict": choice.verdict,
                    "output_token_count": len(
                        loaded.tokenizer.encode(choice.completion, add_special_tokens=False)
                    ),
                }
            )
        replays.append(
            {
                "replay_trace_id": f"hf-rl-{update_index:06d}-{task.prompt_id}",
                "rollout_samples": samples,
            }
        )
    return replays


def evaluate(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    tasks: list[HfRlTask],
) -> dict[str, Any]:
    loaded = runtime.rl.loaded_hf_sessions[session_id]
    rows: list[dict[str, Any]] = []
    wins = 0
    margins: list[float] = []
    target_logprobs: list[float] = []
    best_bad_logprobs: list[float] = []
    for task in tasks:
        scored = [
            {
                "completion": choice.completion,
                "reward": choice.reward,
                "logprob": response_logprob(runtime, loaded, task.prompt, choice.completion),
                "is_target": choice.completion == task.target,
            }
            for choice in task.choices
        ]
        target_row = next(row for row in scored if row["is_target"])
        non_targets = [row for row in scored if not row["is_target"]]
        best_bad = max(non_targets, key=lambda row: row["logprob"])
        selected = max(scored, key=lambda row: row["logprob"])
        target_preferred = bool(selected["is_target"])
        wins += 1 if target_preferred else 0
        margin = float(target_row["logprob"]) - float(best_bad["logprob"])
        margins.append(margin)
        target_logprobs.append(float(target_row["logprob"]))
        best_bad_logprobs.append(float(best_bad["logprob"]))
        rows.append(
            {
                "prompt_id": task.prompt_id,
                "target_logprob": target_row["logprob"],
                "best_bad_logprob": best_bad["logprob"],
                "best_bad_completion": best_bad["completion"],
                "selected_completion": selected["completion"],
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


def compact_eval(evaluation: dict[str, Any]) -> dict[str, float]:
    return {
        "preference_accuracy": float(evaluation["preference_accuracy"]),
        "mean_margin": float(evaluation["mean_margin"]),
        "target_logprob_mean": float(evaluation["target_logprob_mean"]),
        "best_bad_logprob_mean": float(evaluation["best_bad_logprob_mean"]),
    }


def response_logprob(
    runtime: TrainerWorkerRuntime,
    loaded: Any,
    prompt: str,
    completion: str,
    *,
    reference: bool = False,
) -> float:
    import torch

    model = loaded.reference_model if reference else loaded.policy_model
    with torch.no_grad():
        value = runtime.rl._hf_response_logprob(loaded, model, prompt, completion)
    return float(value.detach().cpu().item())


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
            "request_id": f"hf-rl-update-{update_index:06d}",
            "session_id": session_id,
            "method": "run_rl_update",
            "payload": {
                "trainer_kind": "rl",
                "request": {
                    "update_id": f"hf-rl-update-{update_index:06d}",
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
                    "record": {"checkpoint_id": checkpoint_id},
                    "backend_state_reference": backend_state_reference,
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
                },
            },
        },
        timings["publish_policy_ms"],
    )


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


def write_tasks(path: Path, tasks: list[HfRlTask]) -> None:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt_id": task.prompt_id,
                    "prompt": task.prompt,
                    "target": task.target,
                    "choices": [
                        {
                            "completion": choice.completion,
                            "reward": choice.reward,
                            "verdict": choice.verdict,
                        }
                        for choice in task.choices
                    ],
                },
                sort_keys=True,
            )
            + "\n"
            for task in tasks
        ),
        encoding="utf-8",
    )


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
            "ZipML HF RL continuation benchmark",
            f"model: {result['model_id']}",
            f"updates: {result['updates']}",
            f"device_kind: {result['device_kind']}",
            f"preference accuracy: {result['baseline']['preference_accuracy']:.2%} -> {result['trained']['preference_accuracy']:.2%}",
            f"mean reward margin: {result['baseline']['mean_margin']:.4f} -> {result['trained']['mean_margin']:.4f}",
            f"mean margin increased by: {delta['mean_margin_increase']:.4f} ({delta['mean_margin_increase_pct']:.2f}%)",
            f"target logprob increased by: {delta['target_logprob_increase']:.4f}",
            f"wall clock: {timings['total']:.2f} ms",
            f"run_update mean/p95: {timings['mean_run_update']:.2f} / {timings['p95_run_update']:.2f} ms",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
