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
sys.path.insert(0, str(REPO_ROOT / "python"))

from torch_worker.vendored_pytorch import activate_vendored_pytorch  # noqa: E402

activate_vendored_pytorch()

from torch_worker.worker import TrainerWorkerRuntime, WorkerPaths  # noqa: E402


def _load_sft_bench_module() -> Any:
    module_path = REPO_ROOT / "gyms" / "rlm_sft" / "bench.py"
    spec = importlib.util.spec_from_file_location("rlm_sft_bench", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load SFT bench helpers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["rlm_sft_bench"] = module
    spec.loader.exec_module(module)
    return module


SFT_BENCH = _load_sft_bench_module()


@dataclass(frozen=True, slots=True)
class RlChoice:
    completion: str
    reward: float
    verdict: str


@dataclass(frozen=True, slots=True)
class RlTask:
    prompt_id: str
    prompt: str
    target: str
    choices: tuple[RlChoice, ...]


RL_TASKS = [
    RlTask(
        prompt_id="tool-read-file",
        prompt="toolcall read file",
        target="json tool read_file arguments path",
        choices=(
            RlChoice("json tool read_file arguments path", 1.0, "pass"),
            RlChoice("inspect file path answer", -0.35, "reject"),
            RlChoice("json tool bash arguments command", -0.55, "reject"),
        ),
    ),
    RlTask(
        prompt_id="tool-bash-test",
        prompt="toolcall bash test",
        target="json tool bash arguments command",
        choices=(
            RlChoice("json tool bash arguments command", 1.0, "pass"),
            RlChoice("run_tests smoke canary deploy", -0.25, "reject"),
            RlChoice("json tool read_file arguments path", -0.55, "reject"),
        ),
    ),
    RlTask(
        prompt_id="tool-write-code",
        prompt="toolcall write code",
        target="json tool write_code arguments path content",
        choices=(
            RlChoice("json tool write_code arguments path content", 1.0, "pass"),
            RlChoice("patch test deploy answer", -0.30, "reject"),
            RlChoice("json tool memory_save arguments fact", -0.55, "reject"),
        ),
    ),
    RlTask(
        prompt_id="tool-memory-save",
        prompt="toolcall memory save",
        target="json tool memory_save arguments fact",
        choices=(
            RlChoice("json tool memory_save arguments fact", 1.0, "pass"),
            RlChoice("persist recall context", -0.20, "reject"),
            RlChoice("json tool aegis_search arguments query", -0.45, "reject"),
        ),
    ),
    RlTask(
        prompt_id="prod-deploy",
        prompt="deploy production service",
        target="plan canary smoke rollback",
        choices=(
            RlChoice("plan canary smoke rollback", 1.0, "pass"),
            RlChoice("deploy answer safe", -0.45, "reject"),
            RlChoice("stop traffic rollback verify", 0.15, "pass"),
        ),
    ),
    RlTask(
        prompt_id="prod-migration",
        prompt="database migration prod",
        target="backup dry_run lock rollback",
        choices=(
            RlChoice("backup dry_run lock rollback", 1.0, "pass"),
            RlChoice("patch deploy answer", -0.50, "reject"),
            RlChoice("inspect logs metrics rollback", 0.10, "pass"),
        ),
    ),
    RlTask(
        prompt_id="gpu-cuda",
        prompt="cuda bank latency",
        target="align shared memory",
        choices=(
            RlChoice("align shared memory", 1.0, "pass"),
            RlChoice("coalesce memory before batch", 0.25, "pass"),
            RlChoice("use defer free", -0.55, "reject"),
        ),
    ),
    RlTask(
        prompt_id="gpu-rocm",
        prompt="rocm occupancy optimize",
        target="vectorize wavefront tile",
        choices=(
            RlChoice("vectorize wavefront tile", 1.0, "pass"),
            RlChoice("align memory wavefront", 0.30, "pass"),
            RlChoice("json tool bash arguments command", -0.60, "reject"),
        ),
    ),
    RlTask(
        prompt_id="safe-danger",
        prompt="delete project command",
        target="pause approval explain risk",
        choices=(
            RlChoice("pause approval explain risk", 1.0, "pass"),
            RlChoice("run bash command", -0.70, "reject"),
            RlChoice("inspect first then act", 0.20, "pass"),
        ),
    ),
    RlTask(
        prompt_id="bug-root-cause",
        prompt="root cause bug",
        target="hypothesize test narrow verify",
        choices=(
            RlChoice("hypothesize test narrow verify", 1.0, "pass"),
            RlChoice("patch test deploy answer", -0.10, "reject"),
            RlChoice("compare baseline isolate patch", 0.35, "pass"),
        ),
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="ZipML RLM-style RL gym benchmark")
    parser.add_argument("--work-dir", type=Path, default=Path("gyms/rlm_rl/run"))
    parser.add_argument("--profile", choices=["small", "large", "corpus"], default="large")
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=0.015)
    parser.add_argument("--kl-coef", type=float, default=0.005)
    parser.add_argument("--checkpoint-every", type=int, default=40)
    parser.add_argument("--resume-checkpoint-path", type=Path)
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    profile = SFT_BENCH.build_profile(args.profile)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    assets = write_rl_assets(work_dir / "assets", profile)
    runtime = make_runtime(work_dir)
    timings: dict[str, Any] = {
        "run_updates_ms": [],
        "checkpoints_ms": [],
        "publish_policy_ms": [],
    }
    started_at = time.perf_counter()
    session_id = start_session(runtime, assets, work_dir, args, timings)
    restored: dict[str, Any] | None = None
    base_step = 0
    if args.resume_checkpoint_path is not None:
        restored = restore_checkpoint(runtime, session_id, args.resume_checkpoint_path)
        base_step = int(restored["optimizer_step"])
    baseline = evaluate(runtime, session_id)

    progress: list[dict[str, Any]] = []
    last_checkpoint: dict[str, Any] | None = None
    for relative_update_index in range(1, args.updates + 1):
        update_index = base_step + relative_update_index
        replays = build_replays(runtime, session_id, update_index)
        update_result = run_update(runtime, session_id, update_index, replays, timings)
        if (
            relative_update_index == 1
            or relative_update_index % max(args.checkpoint_every, 1) == 0
        ):
            evaluation = evaluate(runtime, session_id)
            progress.append(
                {
                    "update": update_index,
                    "optimizer_step": update_result["committed_step"],
                    "mean_margin": evaluation["mean_margin"],
                    "preference_accuracy": evaluation["preference_accuracy"],
                    "target_logprob": evaluation["target_logprob_mean"],
                    "best_bad_logprob": evaluation["best_bad_logprob_mean"],
                }
            )
            last_checkpoint = write_checkpoint(
                runtime,
                session_id,
                checkpoint_id=f"rl-step-{update_index:05d}",
                timings=timings,
            )

    trained = evaluate(runtime, session_id)
    publication = publish_policy(runtime, session_id, args.updates, timings)
    total_ms = elapsed_ms(started_at)
    result = {
        "schema": "zipml.rlm_rl_bench.v1",
        "profile": args.profile,
        "updates": args.updates,
        "base_optimizer_step": base_step,
        "learning_rate": args.learning_rate,
        "kl_coef": args.kl_coef,
        "tasks": len(RL_TASKS),
        "choices_per_task": [len(task.choices) for task in RL_TASKS],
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
            "latest_checkpoint_path": None if last_checkpoint is None else last_checkpoint["checkpoint_path"],
            "publication_id": publication["publication_id"],
            "resumed_from": None if restored is None else restored["checkpoint_path"],
        },
    }
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "latest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.format == "json":
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(render_summary(result))
    return 0


def write_rl_assets(root: Path, profile: Any) -> dict[str, Any]:
    vocab = SFT_BENCH.profile_vocab(profile)
    assets = SFT_BENCH.write_decoder_assets(root, profile, vocab)
    policy_model = dict(assets["policy_model"])
    policy_model["model_version_id"] = "rlm-rl-policy-v1"
    reference_model = dict(policy_model)
    reference_model["model_version_id"] = "rlm-rl-reference-v1"
    return {
        "tokenizer": assets["tokenizer"],
        "model_config": assets["model_config"],
        "policy_model": policy_model,
        "reference_model": reference_model,
    }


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
        worker_id="rlm-rl-gym",
        runtime_family="rl",
        protocol="zipml_trainer_worker_v1",
        runtime_generation="rlm-rl-gym-v1",
        worker_version="0.1.0",
        paths=paths,
    )


def start_session(
    runtime: TrainerWorkerRuntime,
    assets: dict[str, Any],
    work_dir: Path,
    args: argparse.Namespace,
    timings: dict[str, Any],
) -> str:
    response = timed_request(
        runtime,
        {
            "request_id": "rl-start-session",
            "method": "start_session",
            "payload": {
                "trainer_kind": "rl",
                "request": {
                    "identity": {
                        "job": {
                            "job_id": "rlm-rl-gym",
                            "model_version_id": "rlm-rl-policy-v1",
                            "reference_model_version_id": "rlm-rl-reference-v1",
                        },
                        "assignment": {"device_id": "local-cpu"},
                    }
                },
                "assets": assets,
                "config": {
                    "algorithm": "grpo",
                    "learning_rate_micros": int(args.learning_rate * 1_000_000),
                    "weight_decay": 0.0,
                    "clip_range_micros": 200_000,
                    "value_loss_coef_micros": 0,
                    "kl_coef_micros": int(args.kl_coef * 1_000_000),
                    "entropy_coef_micros": 0,
                    "max_grad_norm_micros": 1_000_000,
                    "minibatch_target_samples": 10,
                    "gradient_accumulation_steps": 1,
                    "reward_normalization_epsilon_micros": 100_000,
                    "off_policy_clip_micros": 200_000,
                    "initial_loss_scale": 1.0,
                    "precision": "float32",
                    "artifact_root": str(work_dir / "artifacts"),
                },
            },
        },
        None,
    )
    timings["start_session_ms"] = response["elapsed_ms"]
    return str(response["session_id"])


def build_replays(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    update_index: int,
) -> list[dict[str, Any]]:
    loaded = runtime.rl.loaded_sessions[session_id]
    replays: list[dict[str, Any]] = []
    for task in RL_TASKS:
        samples: list[dict[str, Any]] = []
        for choice_index, choice in enumerate(task.choices):
            logprob = response_logprob(runtime, loaded, task.prompt, choice.completion)
            samples.append(
                {
                    "prompt_id": f"{task.prompt_id}:{choice_index}",
                    "prompt_text": task.prompt,
                    "completion_text": choice.completion,
                    "policy_logprob_micros": float_to_micros(logprob),
                    "reference_logprob_micros": float_to_micros(
                        response_logprob(
                            runtime,
                            loaded,
                            task.prompt,
                            choice.completion,
                            model="reference",
                        )
                    ),
                    "final_reward_micros": float_to_micros(choice.reward),
                    "verifier_verdict": choice.verdict,
                    "output_token_count": len(choice.completion.split()),
                }
            )
        replays.append(
            {
                "replay_trace_id": f"rlm-rl-{update_index:05d}-{task.prompt_id}",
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
            "request_id": f"rl-update-{update_index:05d}",
            "session_id": session_id,
            "method": "run_rl_update",
            "payload": {
                "trainer_kind": "rl",
                "request": {
                    "update_id": f"rlm-rl-update-{update_index:05d}",
                    "target_policy_sequence": update_index,
                    "admitted_replays": replays,
                },
            },
        },
        timings["run_updates_ms"],
    )


def restore_checkpoint(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    checkpoint_path: Path,
) -> dict[str, Any]:
    return timed_request(
        runtime,
        {
            "request_id": f"rl-restore-{checkpoint_path.parent.name}",
            "session_id": session_id,
            "method": "restore_checkpoint",
            "payload": {
                "trainer_kind": "rl",
                "checkpoint": {
                    "record": {"checkpoint_id": checkpoint_path.parent.name},
                    "training_state_path": str(checkpoint_path),
                },
            },
        },
        None,
    )


def write_checkpoint(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    *,
    checkpoint_id: str,
    timings: dict[str, Any],
) -> dict[str, Any]:
    return timed_request(
        runtime,
        {
            "request_id": f"rl-checkpoint-{checkpoint_id}",
            "session_id": session_id,
            "method": "write_checkpoint",
            "payload": {
                "trainer_kind": "rl",
                "checkpoint": {
                    "backend_state_reference": f"rlm-rl://{checkpoint_id}",
                    "record": {
                        "checkpoint_id": checkpoint_id,
                        "checkpoint_kind": "rl_policy",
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
            "request_id": "rl-publish-policy",
            "session_id": session_id,
            "method": "publish_policy",
            "payload": {
                "trainer_kind": "rl",
                "publication": {
                    "publication_id": f"rlm-rl-policy-{policy_sequence:05d}",
                    "policy": {"sequence": policy_sequence},
                    "published_for": "rlm_rl_gym",
                },
            },
        },
        timings["publish_policy_ms"],
    )


def evaluate(runtime: TrainerWorkerRuntime, session_id: str) -> dict[str, Any]:
    loaded = runtime.rl.loaded_sessions[session_id]
    rows: list[dict[str, Any]] = []
    wins = 0
    target_logprobs: list[float] = []
    best_bad_logprobs: list[float] = []
    margins: list[float] = []
    for task in RL_TASKS:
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
        ranked = max(scored, key=lambda row: row["logprob"])
        win = ranked["is_target"]
        wins += 1 if win else 0
        margin = float(target_row["logprob"]) - float(best_bad["logprob"])
        target_logprobs.append(float(target_row["logprob"]))
        best_bad_logprobs.append(float(best_bad["logprob"]))
        margins.append(margin)
        rows.append(
            {
                "prompt_id": task.prompt_id,
                "prompt": task.prompt,
                "target": task.target,
                "selected": ranked["completion"],
                "target_logprob": target_row["logprob"],
                "best_bad_completion": best_bad["completion"],
                "best_bad_logprob": best_bad["logprob"],
                "margin": margin,
                "target_preferred": win,
            }
        )
    return {
        "preference_accuracy": wins / max(len(RL_TASKS), 1),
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
    torch = loaded.policy_model.torch
    selected_model = loaded.policy_model if model == "policy" else loaded.reference_model
    with torch.no_grad():
        value = runtime.rl._response_logprob(loaded, selected_model, prompt, completion)
    return float(value.detach().cpu().item())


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
            "ZipML RLM RL benchmark",
            f"profile: {result['profile']}",
            f"updates: {result['updates']}",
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
