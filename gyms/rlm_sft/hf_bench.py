from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from torch_worker.training_plan import (  # noqa: E402
    next_training_window_steps,
    should_snapshot,
    target_steps,
)
from torch_worker.vendored_pytorch import activate_vendored_pytorch  # noqa: E402

activate_vendored_pytorch()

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
    parser = argparse.ArgumentParser(description="Real HF causal-LM SFT benchmark")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-0.5B")
    parser.add_argument("--revision")
    parser.add_argument("--work-dir", type=Path, default=Path("gyms/rlm_sft/run-hf"))
    parser.add_argument("--model-cache-dir", type=Path, default=Path("gyms/rlm_sft/hf-cache"))
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--max-train-samples", type=int, default=32)
    parser.add_argument("--max-eval-samples", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--additional-optimizer-steps", type=int)
    parser.add_argument("--resume-checkpoint-path", type=Path)
    parser.add_argument("--initial-adapter-state-path", type=Path)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--progress-every-steps", type=int, default=0)
    parser.add_argument("--checkpoint-every-steps", type=int, default=0)
    parser.add_argument("--export-every-steps", type=int, default=0)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-sequence-length", type=int, default=384)
    parser.add_argument("--max-generation-tokens", type=int, default=96)
    parser.add_argument("--generation-prompt-tokens", type=int, default=384)
    parser.add_argument("--eval-scoring-batch-size", type=int, default=8)
    parser.add_argument("--eval-generation-batch-size", type=int, default=4)
    parser.add_argument("--precision", default="float32", choices=["float32", "bf16", "fp16"])
    parser.add_argument("--execution-target", default="auto", choices=["auto", "cpu", "cuda", "rocm"])
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--adapter-alpha", type=float, default=16.0)
    parser.add_argument("--target-module", action="append")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    progress_path = work_dir / "results" / "progress.jsonl"
    eval_diagnostics_dir = work_dir / "results" / "eval_diagnostics"
    started_at = time.perf_counter()
    append_progress(
        progress_path,
        {
            "event": "start",
            "elapsed_ms": elapsed_ms(started_at),
            "model_id": args.model_id,
            "train_jsonl": str(args.train_jsonl),
            "eval_jsonl": str(args.eval_jsonl),
        },
    )
    train_samples = load_samples(args.train_jsonl, args.max_train_samples, seed=args.seed)
    eval_samples = load_samples(args.eval_jsonl, args.max_eval_samples, seed=args.seed + 1)
    append_progress(
        progress_path,
        {
            "event": "samples_loaded",
            "elapsed_ms": elapsed_ms(started_at),
            "train_samples": len(train_samples),
            "eval_samples": len(eval_samples),
        },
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
    runtime = make_runtime(work_dir)
    timings: dict[str, Any] = {
        "training_windows_ms": [],
        "worker_accumulation_ms": [],
        "worker_optimizer_steps_ms": [],
        "checkpoints_ms": [],
        "exports_ms": [],
    }
    append_progress(progress_path, {"event": "start_session_begin", "elapsed_ms": elapsed_ms(started_at)})
    session_id = start_session(
        runtime,
        model_path=model_path,
        model_id=args.model_id,
        revision=args.revision,
        target_modules=args.target_module or DEFAULT_TARGET_MODULES,
        max_sequence_length=args.max_sequence_length,
        precision=args.precision,
        execution_target=args.execution_target,
        learning_rate=args.learning_rate,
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
    loaded = runtime.sft.loaded_hf_sessions[session_id]
    dataset_report = filter_to_sequence_budget(
        loaded,
        train_samples=train_samples,
        eval_samples=eval_samples,
        max_sequence_length=args.max_sequence_length,
    )
    train_samples = dataset_report["train_samples"]
    eval_samples = dataset_report["eval_samples"]
    append_progress(
        progress_path,
        {
            "event": "dataset_filtered",
            "elapsed_ms": elapsed_ms(started_at),
            "report": dataset_report["report"],
        },
    )
    write_jsonl(work_dir / "train.jsonl", train_samples)
    write_jsonl(work_dir / "eval.jsonl", eval_samples)
    resume = None
    if args.resume_checkpoint_path is not None:
        append_progress(
            progress_path,
            {
                "event": "restore_checkpoint_begin",
                "elapsed_ms": elapsed_ms(started_at),
                "checkpoint_path": str(args.resume_checkpoint_path.resolve()),
            },
        )
        resume = restore_checkpoint(
            runtime,
            session_id,
            checkpoint_path=args.resume_checkpoint_path.resolve(),
        )
        append_progress(
            progress_path,
            {
                "event": "restore_checkpoint_complete",
                "elapsed_ms": elapsed_ms(started_at),
                "checkpoint_path": str(args.resume_checkpoint_path.resolve()),
                "optimizer_step": int(resume["optimizer_step"]),
            },
        )
    append_progress(progress_path, {"event": "baseline_eval_begin", "elapsed_ms": elapsed_ms(started_at)})
    baseline = evaluate(
        runtime,
        session_id,
        storage_uri=work_dir / "eval.jsonl",
        max_sequence_length=args.max_sequence_length,
        max_generation_tokens=args.max_generation_tokens,
        generation_prompt_tokens=args.generation_prompt_tokens,
        scoring_batch_size=args.eval_scoring_batch_size,
        generation_batch_size=args.eval_generation_batch_size,
    )
    baseline_diagnostics_path = write_eval_diagnostics(
        eval_diagnostics_dir / "baseline.jsonl",
        baseline,
    )
    append_progress(
        progress_path,
        {
            "event": "baseline",
            "optimizer_step": int(resume["optimizer_step"]) if resume is not None else 0,
            "elapsed_ms": elapsed_ms(started_at),
            "metrics": summarize_eval(baseline),
            "diagnostics_path": str(baseline_diagnostics_path),
            "resume": resume,
        },
    )

    optimizer_step = int(resume["optimizer_step"]) if resume is not None else 0
    target_optimizer_steps = target_steps(
        sample_count=len(train_samples),
        micro_batch_size=args.micro_batch_size,
        epochs=args.epochs,
        max_optimizer_steps=args.max_optimizer_steps,
        additional_optimizer_steps=args.additional_optimizer_steps,
        start_optimizer_step=optimizer_step,
    )
    snapshots: list[dict[str, Any]] = []
    next_start_sample = 0
    while optimizer_step < target_optimizer_steps:
        window_steps = next_training_window_steps(
            optimizer_step,
            target_optimizer_steps,
            intervals=[
                args.progress_every_steps,
                args.eval_every_steps,
                args.checkpoint_every_steps,
                args.export_every_steps,
            ],
        )
        append_progress(
            progress_path,
            {
                "event": "train_window_begin",
                "optimizer_step": optimizer_step,
                "target_optimizer_step": optimizer_step + window_steps,
                "elapsed_ms": elapsed_ms(started_at),
                "window_steps": window_steps,
                "start_sample": next_start_sample,
            },
        )
        window = timed_request(
            runtime,
            {
                "request_id": f"hf-window-{optimizer_step + 1}-{optimizer_step + window_steps}",
                "session_id": session_id,
                "method": "run_sft_window",
                "payload": {
                    "trainer_kind": "sft",
                    "window": {
                        "window_id": f"hf-window-{optimizer_step + 1}-{optimizer_step + window_steps}",
                        "dataset_shard_id": "rlm-hf-train",
                        "storage_uri": str(work_dir / "train.jsonl"),
                        "start_sample": next_start_sample,
                        "optimizer_steps": window_steps,
                        "micro_batch_size": args.micro_batch_size,
                        "gradient_accumulation_steps": 1,
                    },
                },
            },
            timings["training_windows_ms"],
        )
        optimizer_step = int(window["optimizer_step"])
        next_start_sample = int(window["next_start_sample"])
        worker_timings = dict(window.get("timings_ms") or {})
        timings["worker_accumulation_ms"].append(float(worker_timings.get("mean_accumulation", 0.0)))
        timings["worker_optimizer_steps_ms"].append(float(worker_timings.get("mean_optimizer_step", 0.0)))
        if should_snapshot(optimizer_step, args.progress_every_steps, target_optimizer_steps):
            append_progress(
                progress_path,
                {
                    "event": "train_progress",
                    "optimizer_step": optimizer_step,
                    "elapsed_ms": elapsed_ms(started_at),
                    "mean_training_window_ms": mean_tail(timings["training_windows_ms"], 20),
                    "mean_worker_accumulation_ms": mean_tail(timings["worker_accumulation_ms"], 20),
                    "mean_worker_optimizer_step_ms": mean_tail(timings["worker_optimizer_steps_ms"], 20),
                    "last_window": {
                        "optimizer_steps_completed": window["optimizer_steps_completed"],
                        "samples_processed": window["samples_processed"],
                        "tokens_processed": window["tokens_processed"],
                        "next_start_sample": next_start_sample,
                    },
                },
            )
        if should_snapshot(optimizer_step, args.eval_every_steps, target_optimizer_steps):
            append_progress(
                progress_path,
                {
                    "event": "eval_begin",
                    "optimizer_step": optimizer_step,
                    "elapsed_ms": elapsed_ms(started_at),
                },
            )
            snapshot = evaluate(
                runtime,
                session_id,
                storage_uri=work_dir / "eval.jsonl",
                max_sequence_length=args.max_sequence_length,
                max_generation_tokens=args.max_generation_tokens,
                generation_prompt_tokens=args.generation_prompt_tokens,
                scoring_batch_size=args.eval_scoring_batch_size,
                generation_batch_size=args.eval_generation_batch_size,
            )
            diagnostics_path = write_eval_diagnostics(
                eval_diagnostics_dir / f"step-{optimizer_step:06d}.jsonl",
                snapshot,
            )
            snapshot_record = {
                "event": "eval",
                "optimizer_step": optimizer_step,
                "elapsed_ms": elapsed_ms(started_at),
                "metrics": summarize_eval(snapshot),
                "diagnostics_path": str(diagnostics_path),
            }
            snapshots.append({**snapshot_record, "evaluation": snapshot})
            append_progress(progress_path, snapshot_record)
        if should_snapshot(optimizer_step, args.checkpoint_every_steps, target_optimizer_steps):
            checkpoint = write_checkpoint(
                runtime,
                session_id,
                timings,
                checkpoint_id=f"hf-ckpt-step-{optimizer_step:06d}",
            )
            append_progress(
                progress_path,
                {
                    "event": "checkpoint",
                    "optimizer_step": optimizer_step,
                    "elapsed_ms": elapsed_ms(started_at),
                    "checkpoint_path": checkpoint["checkpoint_path"],
                },
            )
        if should_snapshot(optimizer_step, args.export_every_steps, target_optimizer_steps):
            export = publish_export(
                runtime,
                session_id,
                timings,
                checkpoint_id=f"hf-ckpt-step-{optimizer_step:06d}",
                artifact_id=f"hf-adapter-export-step-{optimizer_step:06d}",
            )
            append_progress(
                progress_path,
                {
                    "event": "export",
                    "optimizer_step": optimizer_step,
                    "elapsed_ms": elapsed_ms(started_at),
                    "artifact_id": export["artifact_id"],
                },
            )

    append_progress(
        progress_path,
        {
            "event": "final_eval_begin",
            "optimizer_step": optimizer_step,
            "elapsed_ms": elapsed_ms(started_at),
        },
    )
    trained = evaluate(
        runtime,
        session_id,
        storage_uri=work_dir / "eval.jsonl",
        max_sequence_length=args.max_sequence_length,
        max_generation_tokens=args.max_generation_tokens,
        generation_prompt_tokens=args.generation_prompt_tokens,
        scoring_batch_size=args.eval_scoring_batch_size,
        generation_batch_size=args.eval_generation_batch_size,
    )
    final_diagnostics_path = write_eval_diagnostics(
        eval_diagnostics_dir / "final.jsonl",
        trained,
    )
    checkpoint = write_checkpoint(
        runtime,
        session_id,
        timings,
        checkpoint_id=f"hf-ckpt-step-{optimizer_step:06d}",
    )
    export = publish_export(
        runtime,
        session_id,
        timings,
        checkpoint_id=f"hf-ckpt-step-{optimizer_step:06d}",
        artifact_id=f"hf-adapter-export-step-{optimizer_step:06d}",
    )
    total_ms = elapsed_ms(started_at)
    append_progress(
        progress_path,
        {
            "event": "final",
            "optimizer_step": optimizer_step,
            "elapsed_ms": total_ms,
            "metrics": summarize_eval(trained),
            "diagnostics_path": str(final_diagnostics_path),
            "checkpoint_path": checkpoint["checkpoint_path"],
            "artifact_id": export["artifact_id"],
        },
    )
    checkpoint_selection = select_checkpoints(
        [
            {
                "event": "baseline",
                "optimizer_step": (
                    int(resume["optimizer_step"]) if resume is not None else 0
                ),
                "elapsed_ms": 0.0,
                "metrics": summarize_eval(baseline),
                "evaluation": baseline,
            },
            *snapshots,
            {
                "event": "final",
                "optimizer_step": optimizer_step,
                "elapsed_ms": total_ms,
                "metrics": summarize_eval(trained),
                "evaluation": trained,
            },
        ]
    )
    recommended_artifacts = selected_artifact_refs(
        checkpoint_selection.get("best_tool_safe"),
        work_dir=work_dir,
        final_optimizer_step=optimizer_step,
        final_checkpoint_path=checkpoint["checkpoint_path"],
        final_export_dir=str(work_dir / "artifacts" / "exports" / export["artifact_id"]),
        resume_checkpoint_path=args.resume_checkpoint_path,
    )
    result = {
        "schema": "zipml.rlm_hf_sft_bench.v1",
        "model_id": args.model_id,
        "model_path": str(model_path),
        "revision": args.revision,
        "train_samples": len(train_samples),
        "eval_samples": len(eval_samples),
        "dataset_filter": dataset_report["report"],
        "epochs": args.epochs,
        "max_optimizer_steps": args.max_optimizer_steps,
        "additional_optimizer_steps": args.additional_optimizer_steps,
        "resume": resume,
        "initial_adapter_state_path": (
            None
            if args.initial_adapter_state_path is None
            else str(args.initial_adapter_state_path.resolve())
        ),
        "eval_every_steps": args.eval_every_steps,
        "progress_every_steps": args.progress_every_steps,
        "checkpoint_every_steps": args.checkpoint_every_steps,
        "export_every_steps": args.export_every_steps,
        "micro_batch_size": args.micro_batch_size,
        "max_generation_tokens": args.max_generation_tokens,
        "generation_prompt_tokens": args.generation_prompt_tokens,
        "eval_scoring_batch_size": args.eval_scoring_batch_size,
        "eval_generation_batch_size": args.eval_generation_batch_size,
        "tool_json_prefix_generation": True,
        "optimizer_steps": optimizer_step,
        "learning_rate": args.learning_rate,
        "precision": args.precision,
        "adapter": {
            "rank": args.adapter_rank,
            "alpha": args.adapter_alpha,
            "target_modules": args.target_module or DEFAULT_TARGET_MODULES,
        },
        "baseline": baseline,
        "trained": trained,
        "snapshots": snapshots,
        "checkpoint_selection": checkpoint_selection,
        "delta": {
            "eval_loss_decrease_pct": percent_decrease(
                baseline["mean_loss"], trained["mean_loss"]
            ),
            "token_accuracy_increase_pct": percent_increase(
                baseline["token_accuracy"], trained["token_accuracy"]
            ),
            "exact_generation_match_increase_pct": percent_increase(
                baseline["generation_metrics"]["exact_match_rate"],
                trained["generation_metrics"]["exact_match_rate"],
            ),
            "mean_generation_token_f1_increase_pct": percent_increase(
                baseline["generation_metrics"]["mean_token_f1"],
                trained["generation_metrics"]["mean_token_f1"],
            ),
            "strict_json_boundary_increase_pct": percent_increase(
                baseline["generation_metrics"]["strict_json_boundary_rate"],
                trained["generation_metrics"]["strict_json_boundary_rate"],
            ),
            "json_validity_increase_pct": percent_increase(
                baseline["generation_metrics"]["json_valid_rate"],
                trained["generation_metrics"]["json_valid_rate"],
            ),
            "tool_schema_validity_increase_pct": percent_increase(
                baseline["generation_metrics"]["tool_schema_valid_rate"],
                trained["generation_metrics"]["tool_schema_valid_rate"],
            ),
            "tool_name_match_increase_pct": percent_increase(
                baseline["generation_metrics"]["tool_name_match_rate"],
                trained["generation_metrics"]["tool_name_match_rate"],
            ),
            "argument_match_increase_pct": percent_increase(
                baseline["generation_metrics"]["argument_match_rate"],
                trained["generation_metrics"]["argument_match_rate"],
            ),
            "prompt_echo_drift_decrease_pct": percent_decrease(
                baseline["generation_metrics"]["mean_prompt_echo_overlap"],
                trained["generation_metrics"]["mean_prompt_echo_overlap"],
            ),
        },
        "timings_ms": {
            "download": download_ms,
            "start_session": timings["start_session_ms"],
            "mean_training_window": mean(timings["training_windows_ms"]),
            "p95_training_window": percentile(timings["training_windows_ms"], 0.95),
            "mean_worker_accumulation": mean(timings["worker_accumulation_ms"]),
            "p95_worker_accumulation": percentile(timings["worker_accumulation_ms"], 0.95),
            "mean_worker_optimizer_step": mean(timings["worker_optimizer_steps_ms"]),
            "p95_worker_optimizer_step": percentile(timings["worker_optimizer_steps_ms"], 0.95),
            "mean_checkpoint": mean(timings["checkpoints_ms"]),
            "p95_checkpoint": percentile(timings["checkpoints_ms"], 0.95),
            "final_checkpoint": timings["checkpoints_ms"][-1] if timings["checkpoints_ms"] else 0.0,
            "mean_export": mean(timings["exports_ms"]),
            "p95_export": percentile(timings["exports_ms"], 0.95),
            "final_export": timings["exports_ms"][-1] if timings["exports_ms"] else 0.0,
            "total": total_ms,
        },
        "artifacts": {
            "checkpoint_path": checkpoint["checkpoint_path"],
            "export_dir": str(work_dir / "artifacts" / "exports" / export["artifact_id"]),
            "recommended": recommended_artifacts,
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


def summarize_eval(evaluation: dict[str, Any]) -> dict[str, float]:
    metrics = {
        "mean_loss": float(evaluation["mean_loss"]),
        "perplexity": float(evaluation["perplexity"]),
        "token_accuracy": float(evaluation["token_accuracy"]),
    }
    generation_metrics = evaluation.get("generation_metrics")
    generated_text_metrics = (
        generation_text_diagnostics(evaluation["generations"])
        if isinstance(evaluation.get("generations"), list)
        else {}
    )
    if isinstance(generation_metrics, dict):
        for key in (
            "exact_match_rate",
            "mean_token_f1",
            "strict_json_boundary_rate",
            "json_valid_rate",
            "tool_schema_valid_rate",
            "raw_tool_name_match_rate",
            "tool_name_match_rate",
            "argument_match_rate",
            "mean_prompt_echo_overlap",
            "mean_generated_word_count",
            "max_generated_word_count",
            "answer_overrun_rate",
            "repeat_collapse_rate",
        ):
            metrics[key] = float(generation_metrics.get(key, generated_text_metrics.get(key, 0.0)))
    else:
        metrics.update(generated_text_metrics)
    return metrics


def write_eval_diagnostics(
    path: Path,
    evaluation: dict[str, Any],
    *,
    max_records: int = 64,
) -> Path:
    """Persist bounded generation diagnostics for strict eval debugging."""
    records: list[dict[str, Any]] = []
    generations = evaluation.get("generations")
    if not isinstance(generations, list):
        generations = []
    for index, generation in enumerate(generations):
        if not isinstance(generation, dict):
            continue
        score = dict(generation.get("score") or {})
        keep = (
            bool(score.get("json_expected"))
            or bool(score.get("tool_schema_expected"))
            or not bool(score.get("exact_match"))
        )
        if not keep:
            continue
        records.append(
            {
                "index": index,
                "prompt": generation.get("prompt"),
                "expected": generation.get("expected"),
                "generated": generation.get("generated"),
                "forced_prefix": generation.get("forced_prefix"),
                "text_diagnostics": generation_text_diagnostics([generation]),
                "score": score,
            }
        )
        if len(records) >= max_records:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def generation_text_diagnostics(generations: list[dict[str, Any]]) -> dict[str, float]:
    word_counts: list[float] = []
    answer_overruns = 0
    repeat_collapses = 0
    for generation in generations:
        generated = normalize_text(str(generation.get("generated") or ""))
        expected = normalize_text(str(generation.get("expected") or ""))
        words = generated.split()
        word_counts.append(float(len(words)))
        if expected and generated.startswith(expected) and generated != expected:
            answer_overruns += 1
        if has_repeat_collapse(generated):
            repeat_collapses += 1
    return {
        "mean_generated_word_count": mean(word_counts),
        "max_generated_word_count": max(word_counts) if word_counts else 0.0,
        "answer_overrun_rate": answer_overruns / len(generations) if generations else 0.0,
        "repeat_collapse_rate": repeat_collapses / len(generations) if generations else 0.0,
    }


def has_repeat_collapse(text: str) -> bool:
    compact = "".join(text.split())
    if len(compact) >= 24 and len(set(compact)) <= 2:
        return True
    words = text.split()
    if any(len(word) >= 24 and len(set(word)) <= 2 for word in words):
        return True
    stems: list[str] = []
    for word in words:
        stem = word.strip(".,;:()[]{}\"")
        if ":" in stem:
            stem = stem.rsplit(":", 1)[-1]
        while stem and (stem[0].isdigit() or stem[0] in ":.-"):
            stem = stem[1:]
        stem = stem.strip(".,;:()[]{}\"")
        if stem:
            stems.append(stem)
    if len(stems) >= 8:
        counts: dict[str, int] = {}
        for stem in stems:
            counts[stem] = counts.get(stem, 0) + 1
        top_count = max(counts.values(), default=0)
        if top_count >= 4 and top_count / len(stems) >= 0.50:
            return True
    if len(words) < 12:
        return False
    for width in (2, 3, 4, 5, 6):
        chunks = [tuple(words[index : index + width]) for index in range(0, min(len(words), width * 6), width)]
        if len(chunks) >= 4 and len(set(chunks[:4])) == 1:
            return True
    return False


def select_checkpoints(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [snapshot for snapshot in snapshots if isinstance(snapshot.get("metrics"), dict)]
    if not scored:
        return {}
    baseline = scored[0]

    def metric(snapshot: dict[str, Any], key: str) -> float:
        return float(dict(snapshot["metrics"]).get(key, 0.0))

    def compact(snapshot: dict[str, Any]) -> dict[str, Any]:
        metrics = dict(snapshot["metrics"])
        return {
            "optimizer_step": int(snapshot["optimizer_step"]),
            "mean_loss": float(metrics.get("mean_loss", 0.0)),
            "perplexity": float(metrics.get("perplexity", 0.0)),
            "token_accuracy": float(metrics.get("token_accuracy", 0.0)),
            "exact_match_rate": float(metrics.get("exact_match_rate", 0.0)),
            "mean_token_f1": float(metrics.get("mean_token_f1", 0.0)),
            "json_valid_rate": float(metrics.get("json_valid_rate", 0.0)),
            "tool_schema_valid_rate": float(metrics.get("tool_schema_valid_rate", 0.0)),
            "raw_tool_name_match_rate": float(metrics.get("raw_tool_name_match_rate", 0.0)),
            "tool_name_match_rate": float(metrics.get("tool_name_match_rate", 0.0)),
            "argument_match_rate": float(metrics.get("argument_match_rate", 0.0)),
            "mean_prompt_echo_overlap": float(metrics.get("mean_prompt_echo_overlap", 0.0)),
        }

    def non_regressing(snapshot: dict[str, Any]) -> bool:
        tolerance = 1e-9
        return (
            metric(snapshot, "strict_json_boundary_rate") + tolerance
            >= metric(baseline, "strict_json_boundary_rate")
            and metric(snapshot, "json_valid_rate") + tolerance
            >= metric(baseline, "json_valid_rate")
            and metric(snapshot, "tool_schema_valid_rate") + tolerance
            >= metric(baseline, "tool_schema_valid_rate")
            and metric(snapshot, "tool_name_match_rate") + tolerance
            >= metric(baseline, "tool_name_match_rate")
            and metric(snapshot, "argument_match_rate") + tolerance
            >= metric(baseline, "argument_match_rate")
            and metric(snapshot, "mean_prompt_echo_overlap")
            <= metric(baseline, "mean_prompt_echo_overlap") + tolerance
        )

    promotable = [snapshot for snapshot in scored if non_regressing(snapshot)]

    def best_tool_safe(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return compact(
            max(
                candidates,
                key=lambda item: (
                    metric(item, "tool_schema_valid_rate"),
                    metric(item, "tool_name_match_rate"),
                    metric(item, "argument_match_rate"),
                    metric(item, "json_valid_rate"),
                    metric(item, "mean_token_f1"),
                    metric(item, "exact_match_rate"),
                    -metric(item, "mean_prompt_echo_overlap"),
                ),
            )
        )

    return {
        "baseline": compact(baseline),
        "monotonic_policy": {
            "reference": "baseline",
            "requires_non_regression": [
                "strict_json_boundary_rate",
                "json_valid_rate",
                "tool_schema_valid_rate",
                "tool_name_match_rate",
                "argument_match_rate",
                "mean_prompt_echo_overlap",
            ],
            "promotable_snapshots": len(promotable),
        },
        "best_broad_behavior": compact(
            max(
                scored,
                key=lambda item: (
                    metric(item, "mean_token_f1"),
                    metric(item, "exact_match_rate"),
                    metric(item, "token_accuracy"),
                    -metric(item, "mean_prompt_echo_overlap"),
                ),
            )
        ),
        "best_tool_safe": best_tool_safe(promotable),
        "best_tool_safe_unconstrained": best_tool_safe(scored),
        "best_token_accuracy": compact(
            max(
                scored,
                key=lambda item: (
                    metric(item, "token_accuracy"),
                    metric(item, "mean_token_f1"),
                    metric(item, "exact_match_rate"),
                ),
            )
        ),
        "lowest_prompt_echo": compact(
            min(
                scored,
                key=lambda item: (
                    metric(item, "mean_prompt_echo_overlap"),
                    -metric(item, "mean_token_f1"),
                    -metric(item, "exact_match_rate"),
                ),
            )
        ),
    }


def selected_artifact_refs(
    selection: dict[str, Any] | None,
    *,
    work_dir: Path,
    final_optimizer_step: int,
    final_checkpoint_path: str,
    final_export_dir: str,
    resume_checkpoint_path: Path | None,
) -> dict[str, Any]:
    if not selection:
        return {
            "optimizer_step": final_optimizer_step,
            "checkpoint_path": final_checkpoint_path,
            "export_dir": final_export_dir,
            "source": "final",
        }
    selected_step = int(selection["optimizer_step"])
    if selected_step == final_optimizer_step:
        return {
            "optimizer_step": selected_step,
            "checkpoint_path": final_checkpoint_path,
            "export_dir": final_export_dir,
            "source": "final",
        }
    if resume_checkpoint_path is not None:
        resume_step = optimizer_step_from_checkpoint_path(resume_checkpoint_path)
        if resume_step == selected_step:
            return {
                "optimizer_step": selected_step,
                "checkpoint_path": str(resume_checkpoint_path.resolve()),
                "export_dir": None,
                "source": "resume",
            }
    checkpoint_path = (
        work_dir
        / "artifacts"
        / "checkpoints"
        / f"hf-ckpt-step-{selected_step:06d}"
        / "training_state.pt"
    )
    return {
        "optimizer_step": selected_step,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path.exists() else None,
        "export_dir": None,
        "source": "intermediate" if checkpoint_path.exists() else "metrics_only",
    }


def optimizer_step_from_checkpoint_path(path: Path) -> int | None:
    stem = path.parent.name
    prefix = "hf-ckpt-step-"
    if not stem.startswith(prefix):
        return None
    try:
        return int(stem.removeprefix(prefix))
    except ValueError:
        return None


def append_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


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
        worker_id="rlm-hf-sft-gym",
        runtime_family="sft",
        protocol="zipml_trainer_worker_v1",
        runtime_generation="rlm-hf-sft-gym-v1",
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
    execution_target: str,
    learning_rate: float,
    adapter_rank: int,
    adapter_alpha: float,
    trust_remote_code: bool,
    initial_adapter_state_path: Path | None,
    timings: dict[str, Any],
    work_dir: Path,
) -> str:
    config = {
        "learning_rate": learning_rate,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "warmup_steps": 1,
        "precision": precision,
        "execution_target": execution_target,
        "artifact_root": str(work_dir / "artifacts"),
    }
    if initial_adapter_state_path is not None:
        config["initial_adapter_state_path"] = str(initial_adapter_state_path.resolve())

    response = timed_request(
        runtime,
        {
            "request_id": "hf-start-session",
            "method": "start_session",
            "payload": {
                "trainer_kind": "sft",
                "request": {
                    "identity": {
                        "job": {
                            "job_id": "rlm-hf-sft-gym",
                            "model_version_id": "hf-model-v1",
                            "adapter_version_id": "hf-adapter-v1",
                        },
                        "update_mode": "adapter",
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


def evaluate(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    *,
    storage_uri: Path,
    max_sequence_length: int,
    max_generation_tokens: int,
    generation_prompt_tokens: int,
    scoring_batch_size: int,
    generation_batch_size: int,
) -> dict[str, Any]:
    return timed_request(
        runtime,
        {
            "request_id": f"hf-eval-{storage_uri.stem}-{int(time.time() * 1000)}",
            "session_id": session_id,
            "method": "evaluate_sft_window",
            "payload": {
                "trainer_kind": "sft",
                "evaluation": {
                    "dataset_shard_id": "rlm-hf-eval",
                    "storage_uri": str(storage_uri),
                    "max_sequence_length": max_sequence_length,
                    "max_generation_tokens": max_generation_tokens,
                    "generation_prompt_tokens": generation_prompt_tokens,
                    "scoring_batch_size": scoring_batch_size,
                    "generation_batch_size": generation_batch_size,
                },
            },
        },
        None,
    )


def filter_to_sequence_budget(
    loaded: Any,
    *,
    train_samples: list[dict[str, str]],
    eval_samples: list[dict[str, str]],
    max_sequence_length: int,
) -> dict[str, Any]:
    filtered_train, dropped_train = filter_samples(loaded, train_samples, max_sequence_length)
    filtered_eval, dropped_eval = filter_samples(loaded, eval_samples, max_sequence_length)
    if not filtered_train:
        raise ValueError("all train samples exceed max_sequence_length")
    if not filtered_eval:
        raise ValueError("all eval samples exceed max_sequence_length")
    return {
        "train_samples": filtered_train,
        "eval_samples": filtered_eval,
        "report": {
            "max_sequence_length": max_sequence_length,
            "input_train_samples": len(train_samples),
            "kept_train_samples": len(filtered_train),
            "dropped_train_samples": dropped_train,
            "input_eval_samples": len(eval_samples),
            "kept_eval_samples": len(filtered_eval),
            "dropped_eval_samples": dropped_eval,
        },
    }


def filter_samples(
    loaded: Any,
    samples: list[dict[str, str]],
    max_sequence_length: int,
) -> tuple[list[dict[str, str]], int]:
    kept: list[dict[str, str]] = []
    dropped = 0
    for sample in samples:
        if sample_token_length(loaded, sample) <= max_sequence_length:
            kept.append(sample)
        else:
            dropped += 1
    return kept, dropped


def sample_token_length(loaded: Any, sample: dict[str, str]) -> int:
    prompt_ids = loaded.tokenizer.encode(str(sample["prompt"]), add_special_tokens=True)
    response_ids = loaded.tokenizer.encode(str(sample["response"]), add_special_tokens=False)
    eos_token_id = loaded.tokenizer.eos_token_id
    if eos_token_id is not None:
        response_ids = [*response_ids, int(eos_token_id)]
    return len(prompt_ids) + len(response_ids)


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


def restore_checkpoint(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    *,
    checkpoint_path: Path,
) -> dict[str, Any]:
    return timed_request(
        runtime,
        {
            "request_id": f"hf-restore-{checkpoint_path.parent.name}",
            "session_id": session_id,
            "method": "restore_checkpoint",
            "payload": {
                "trainer_kind": "sft",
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
    timings: dict[str, Any],
    *,
    checkpoint_id: str,
) -> dict[str, Any]:
    result = timed_request(
        runtime,
        {
            "request_id": f"hf-checkpoint-{checkpoint_id}",
            "session_id": session_id,
            "method": "write_checkpoint",
            "payload": {
                "trainer_kind": "sft",
                "checkpoint": {
                    "record": {"checkpoint_id": checkpoint_id},
                    "publication": {"publication_id": f"{checkpoint_id}-publication"},
                    "artifact_manifest": {"manifest_id": f"{checkpoint_id}-manifest"},
                    "tier_locations": [],
                    "transfer_session": {"transfer_session_id": f"{checkpoint_id}-transfer"},
                    "retention_policy": {"policy_id": f"{checkpoint_id}-retention"},
                    "artifact_lineage": {"lineage_id": f"{checkpoint_id}-lineage"},
                    "optimizer_state_shards": [],
                    "resume_cursor": {"positions": []},
                },
            },
        },
        None,
    )
    timings["checkpoints_ms"].append(result["elapsed_ms"])
    return result


def publish_export(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    timings: dict[str, Any],
    *,
    checkpoint_id: str,
    artifact_id: str,
) -> dict[str, Any]:
    result = timed_request(
        runtime,
        {
            "request_id": f"hf-export-{artifact_id}",
            "session_id": session_id,
            "method": "publish_export",
            "payload": {
                "trainer_kind": "sft",
                "export": {
                    "publication_id": f"{artifact_id}-publication",
                    "artifact_id": artifact_id,
                    "artifact_kind": "adapter",
                    "model_version_id": "hf-model-v1",
                    "adapter_version_id": "hf-adapter-v1",
                    "checkpoint_id": checkpoint_id,
                    "publication_assets": {"asset_kind": "hf_lora_adapter_state_dict"},
                },
            },
        },
        None,
    )
    timings["exports_ms"].append(result["elapsed_ms"])
    return result


def load_samples(path: Path, limit: int, *, seed: int) -> list[dict[str, str]]:
    if limit <= 0:
        raise ValueError("sample limits must be positive")
    samples: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        prompt = str(payload.get("prompt") or "").strip()
        response = str(payload.get("response") or "").strip()
        if not prompt or not response:
            raise ValueError(f"{path}:{line_number} must contain prompt and response")
        key = (prompt, response)
        if key in seen:
            continue
        seen.add(key)
        samples.append({"prompt": prompt, "response": response})
    if not samples:
        raise ValueError(f"{path} contained no samples")
    random.Random(seed).shuffle(samples)
    return samples[:limit]


def write_jsonl(path: Path, samples: list[dict[str, str]]) -> None:
    path.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n" for sample in samples),
        encoding="utf-8",
    )


def mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def mean_tail(values: list[float], count: int) -> float:
    return mean(values[-count:])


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


def normalize_text(value: str) -> str:
    return " ".join(value.strip().split())


def render_summary(result: dict[str, Any]) -> str:
    baseline_generation = result["baseline"]["generation_metrics"]
    trained_generation = result["trained"]["generation_metrics"]
    return "\n".join(
        [
            "ZipML RLM HF SFT gym",
            f"  model_id: {result['model_id']}",
            f"  train/eval: {result['train_samples']}/{result['eval_samples']}",
            f"  optimizer_steps: {result['optimizer_steps']}",
            f"  eval_loss: {result['baseline']['mean_loss']:.4f} -> {result['trained']['mean_loss']:.4f}",
            f"  eval_loss_decrease_pct: {result['delta']['eval_loss_decrease_pct']:.2f}",
            f"  token_accuracy: {result['baseline']['token_accuracy']:.3f} -> {result['trained']['token_accuracy']:.3f}",
            f"  exact_generation_match: {baseline_generation['exact_match_rate']:.3f} -> {trained_generation['exact_match_rate']:.3f}",
            f"  generation_token_f1: {baseline_generation['mean_token_f1']:.3f} -> {trained_generation['mean_token_f1']:.3f}",
            f"  strict_json_boundary: {baseline_generation['strict_json_boundary_rate']:.3f} -> {trained_generation['strict_json_boundary_rate']:.3f}",
            f"  json_validity: {baseline_generation['json_valid_rate']:.3f} -> {trained_generation['json_valid_rate']:.3f}",
            f"  tool_name_match: {baseline_generation['tool_name_match_rate']:.3f} -> {trained_generation['tool_name_match_rate']:.3f}",
            f"  argument_match: {baseline_generation['argument_match_rate']:.3f} -> {trained_generation['argument_match_rate']:.3f}",
            f"  prompt_echo_overlap: {baseline_generation['mean_prompt_echo_overlap']:.3f} -> {trained_generation['mean_prompt_echo_overlap']:.3f}",
            f"  total_ms: {result['timings_ms']['total']:.2f}",
            f"  mean_worker_accumulation_ms: {result['timings_ms']['mean_worker_accumulation']:.2f}",
            f"  final_checkpoint_ms: {result['timings_ms']['final_checkpoint']:.2f}",
            f"  final_export_ms: {result['timings_ms']['final_export']:.2f}",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
