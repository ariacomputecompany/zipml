from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .common import required_env
from .models import JsonDict, WorkerPaths
from .runtime import TrainerWorkerRuntime
from .vendored_pytorch import activate_vendored_pytorch


DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_runtime() -> TrainerWorkerRuntime:
    paths = WorkerPaths.from_env()
    return TrainerWorkerRuntime(
        worker_id=required_env("ZIPML_WORKER_ID"),
        runtime_family=required_env("ZIPML_RUNTIME_FAMILY"),
        protocol=required_env("ZIPML_TRAINER_PROTOCOL"),
        runtime_generation=required_env("ZIPML_RUNTIME_GENERATION"),
        worker_version=required_env("ZIPML_RUNTIME_VERSION"),
        paths=paths,
    )


def make_local_runtime(work_dir: Path, *, trainer_kind: str) -> TrainerWorkerRuntime:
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
        worker_id=f"zipml-{trainer_kind}-export",
        runtime_family=trainer_kind,
        protocol="zipml_trainer_worker_v1",
        runtime_generation="zipml-export-v1",
        worker_version="0.1.0",
        paths=paths,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="torch_worker")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run the trainer worker poll loop")
    run_parser.add_argument("--poll-interval-ms", type=int, default=100)

    export_parser = subparsers.add_parser(
        "export",
        help="Export a trainer checkpoint as a production artifact",
    )
    add_export_args(export_parser)

    parser.add_argument("--poll-interval-ms", type=int, default=100, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = run_export(args)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        runtime = build_runtime()
        poll_interval_ms = getattr(args, "poll_interval_ms", 100)
        return runtime.run(poll_interval_ms)
    except Exception as exc:
        print(f"torch_worker failed: {exc}", file=sys.stderr)
        return 1


def add_export_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trainer-kind", choices=["sft", "rl"], required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model-cache-dir", type=Path, default=Path("gyms/rlm_sft/hf-cache"))
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--artifact-id", required=True)
    parser.add_argument("--artifact-kind")
    parser.add_argument("--publication-id")
    parser.add_argument("--model-version-id", default="hf-model-v1")
    parser.add_argument("--adapter-version-id", default="hf-adapter-v1")
    parser.add_argument("--max-sequence-length", type=int, default=384)
    parser.add_argument("--precision", default="bf16", choices=["float32", "bf16", "fp16"])
    parser.add_argument("--device-kind", choices=["auto", "cpu", "gpu", "cuda", "rocm"], default="auto")
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--adapter-alpha", type=float, default=16.0)
    parser.add_argument("--target-module", action="append")
    parser.add_argument("--reference-model-mode", choices=["replay_logprob", "sft_adapter"], default="replay_logprob")
    parser.add_argument("--initial-adapter-state-path", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")


def run_export(args: argparse.Namespace) -> JsonDict:
    vendored = activate_vendored_pytorch()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    model_path, model_resolve_ms = resolve_model_snapshot(
        str(args.model_id),
        revision=args.revision,
        cache_dir=args.model_cache_dir.resolve(),
        local_files_only=bool(args.local_files_only),
    )
    runtime = make_local_runtime(work_dir, trainer_kind=str(args.trainer_kind))
    timings: dict[str, Any] = {}
    session_id = start_hf_session(runtime, args, model_path, timings)
    checkpoint_id = str(args.checkpoint_id or args.checkpoint_path.parent.name)
    restored = restore_checkpoint(runtime, session_id, args, checkpoint_id)
    export = publish_export(runtime, session_id, args, checkpoint_id)
    return {
        "ok": True,
        "trainer_kind": args.trainer_kind,
        "session_id": session_id,
        "model_id": args.model_id,
        "model_path": str(model_path),
        "checkpoint_path": str(args.checkpoint_path.resolve()),
        "checkpoint_id": checkpoint_id,
        "artifact_id": args.artifact_id,
        "artifact_path": export.get("export_path"),
        "export": export,
        "restore": restored,
        "timings_ms": {**timings, "model_resolve_ms": model_resolve_ms},
        "vendored_pytorch": vendored.to_json(),
    }


def resolve_model_snapshot(
    model_id: str,
    *,
    revision: str | None,
    cache_dir: Path,
    local_files_only: bool,
) -> tuple[Path, float]:
    started_at = time.perf_counter()
    model_path = Path(model_id)
    if model_path.exists():
        return model_path.resolve(), elapsed_ms(started_at)
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        cache_dir=str(cache_dir),
        local_files_only=local_files_only,
        max_workers=1,
    )
    return Path(path), elapsed_ms(started_at)


def start_hf_session(
    runtime: TrainerWorkerRuntime,
    args: argparse.Namespace,
    model_path: Path,
    timings: dict[str, Any],
) -> str:
    trainer_kind = str(args.trainer_kind)
    started_at = time.perf_counter()
    config = hf_config(args)
    response = runtime.handle_request(
        {
            "request_id": f"zipml-export-start-{trainer_kind}",
            "method": "start_session",
            "payload": {
                "trainer_kind": trainer_kind,
                "request": {
                    "identity": {
                        "job": {
                            "job_id": f"zipml-{trainer_kind}-export",
                            "model_version_id": args.model_version_id,
                            "reference_model_version_id": f"{args.model_version_id}-reference",
                            "adapter_version_id": args.adapter_version_id,
                            "reward_model_version_id": "rlm-verifier-reward-v1",
                            "verifier_model_version_id": "rlm-json-tool-verifier-v1",
                        },
                        "assignment": {"device_id": "local"},
                    }
                },
                "assets": {
                    "hf_model": {
                        "model_family": "hf_causal_lm",
                        "model_version_id": args.model_version_id,
                        "pretrained_model_name_or_path": str(model_path),
                        "source_model_id": args.model_id,
                        "revision": args.revision,
                        "tokenizer_revision": args.revision,
                        "parameter_count": 1,
                        "max_sequence_length": args.max_sequence_length,
                        "local_files_only": True,
                        "trust_remote_code": bool(args.trust_remote_code),
                    },
                    "adapter": {
                        "adapter_version_id": args.adapter_version_id,
                        "adapter_kind": "lora",
                        "rank": args.adapter_rank,
                        "alpha": args.adapter_alpha,
                        "target_modules": args.target_module or DEFAULT_TARGET_MODULES,
                    },
                },
                "config": config,
            },
        }
    )
    if not response.get("success"):
        raise RuntimeError(f"start_session failed: {response}")
    payload = response_payload(response)
    timings["start_session_ms"] = elapsed_ms(started_at)
    return str(payload["session_id"])


def hf_config(args: argparse.Namespace) -> JsonDict:
    config: JsonDict = {
        "precision": args.precision,
        "artifact_root": str(args.work_dir.resolve() / "artifacts"),
    }
    device_kind = None if args.device_kind == "auto" else args.device_kind
    if device_kind is not None:
        config["device_kind"] = device_kind
    if args.initial_adapter_state_path is not None:
        config["initial_adapter_state_path"] = str(args.initial_adapter_state_path.resolve())
    if args.trainer_kind == "sft":
        config.update(
            {
                "learning_rate": 1e-6,
                "weight_decay": 0.0,
                "warmup_steps": 0,
                "max_grad_norm": 1.0,
                "micro_batch_size": 1,
            }
        )
        return config
    config.update(
        {
            "algorithm": "grpo",
            "learning_rate_micros": 1,
            "clip_range_micros": 200_000,
            "value_loss_coef_micros": 0,
            "kl_coef_micros": 0,
            "sft_anchor_coef_micros": 0,
            "negative_sample_weight_micros": 0,
            "entropy_coef_micros": 0,
            "max_grad_norm_micros": 1_000_000,
            "minibatch_target_samples": 4,
            "gradient_accumulation_steps": 1,
            "reward_normalization_epsilon_micros": 1_000,
            "off_policy_clip_micros": 250_000,
            "initial_loss_scale": 1.0,
            "reference_model_mode": args.reference_model_mode,
        }
    )
    return config


def restore_checkpoint(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    args: argparse.Namespace,
    checkpoint_id: str,
) -> JsonDict:
    payload: JsonDict = {
        "trainer_kind": args.trainer_kind,
        "checkpoint": {
            "record": {"checkpoint_id": checkpoint_id},
            "training_state_path": str(args.checkpoint_path.resolve()),
        },
    }
    response = runtime.handle_request(
        {
            "request_id": f"zipml-export-restore-{checkpoint_id}",
            "session_id": session_id,
            "method": "restore_checkpoint",
            "payload": payload,
        }
    )
    if not response.get("success"):
        raise RuntimeError(f"restore_checkpoint failed: {response}")
    return response_payload(response)


def publish_export(
    runtime: TrainerWorkerRuntime,
    session_id: str,
    args: argparse.Namespace,
    checkpoint_id: str,
) -> JsonDict:
    artifact_kind = args.artifact_kind or (
        "adapter_checkpoint" if args.trainer_kind == "rl" else "adapter"
    )
    export_payload: JsonDict = {
        "publication_id": args.publication_id or f"{args.artifact_id}-publication",
        "artifact_id": args.artifact_id,
        "artifact_kind": artifact_kind,
        "model_version_id": args.model_version_id,
        "adapter_version_id": args.adapter_version_id,
        "checkpoint_id": checkpoint_id,
        "training_state_path": str(args.checkpoint_path.resolve()),
        "publication_assets": [],
    }
    response = runtime.handle_request(
        {
            "request_id": f"zipml-export-publish-{args.artifact_id}",
            "session_id": session_id,
            "method": "publish_export",
            "payload": {"trainer_kind": args.trainer_kind, "export": export_payload},
        }
    )
    if not response.get("success"):
        raise RuntimeError(f"publish_export failed: {response}")
    return response_payload(response)


def response_payload(response: JsonDict) -> JsonDict:
    payload = response.get("payload")
    if not isinstance(payload, dict):
        raise RuntimeError(f"worker response did not include an object payload: {response}")
    return dict(payload)


def elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000.0, 4)


if __name__ == "__main__":
    raise SystemExit(main())
