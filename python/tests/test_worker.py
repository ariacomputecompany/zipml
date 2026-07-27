from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

try:
    import tokenizers as _optional_tokenizers  # type: ignore  # noqa: F401
    import transformers as _optional_transformers  # type: ignore  # noqa: F401
except Exception:
    _optional_tokenizers = None
    _optional_transformers = None

from torch_worker.asset_contracts import normalize_preference_assets, normalize_sft_assets
from torch_worker.models import JsonDict
from torch_worker.rl import RlBackend
from torch_worker.rollout import RolloutBackend
from torch_worker.sft import SftBackend
from torch_worker.training_plan import (
    TrainingCadence,
    next_training_window_steps_for_cadence,
    should_checkpoint_update,
    should_snapshot,
    should_snapshot_update,
    target_steps,
)
from torch_worker.vendored_pytorch import (
    require_torch,
    torch_is_available as vendored_torch_is_available,
)
from torch_worker.worker import TrainerWorkerRuntime, WorkerPaths

from python.tests.rollout_assets import (
    write_decoder_only_json_adapter_sft_assets,
    write_decoder_only_json_rl_assets,
    write_decoder_only_json_preference_assets,
    write_decoder_only_json_sft_assets,
    write_rollout_assets,
)

LIVE_ROLLOUT_DEPS = all(
    importlib.util.find_spec(module_name) is not None
    for module_name in ("safetensors", "tokenizers")
) and vendored_torch_is_available()


def vendored_hf_sft_is_available() -> bool:
    if not vendored_torch_is_available():
        return False
    try:
        import tokenizers  # type: ignore  # noqa: F401, PLC0415
        import transformers  # type: ignore  # noqa: F401, PLC0415
        require_torch()
    except Exception:
        return False
    return True


def make_paths(root: Path) -> WorkerPaths:
    control_dir = root / "control"
    return WorkerPaths(
        home=root,
        control_dir=control_dir,
        requests_dir=control_dir / "requests",
        responses_dir=control_dir / "responses",
        heartbeat_path=control_dir / "heartbeat.json",
        health_path=control_dir / "health.json",
        metrics_path=control_dir / "metrics.json",
        terminal_state_path=control_dir / "terminal-state.json",
        checkpoints_dir=control_dir / "checkpoints",
    )


def make_runtime(root: Path, *, worker_id: str, runtime_family: str) -> TrainerWorkerRuntime:
    return TrainerWorkerRuntime(
        worker_id=worker_id,
        runtime_family=runtime_family,
        protocol="zipml_trainer_worker_v1",
        runtime_generation="runtime-gen-test",
        worker_version="0.1.0",
        paths=make_paths(root),
    )


def write_tiny_hf_causal_lm(root: Path) -> tuple[Path, int]:
    from tokenizers import Tokenizer, models, pre_tokenizers  # type: ignore  # noqa: PLC0415
    import transformers  # type: ignore  # noqa: PLC0415

    torch = require_torch()
    torch.manual_seed(7)

    model_dir = root / "tiny-qwen2"
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "hello": 4,
        "world": 5,
        "safe": 6,
        "policy": 7,
        "response": 8,
        "verified": 9,
        "approved": 10,
    }
    tokenizer_model = models.WordLevel(vocab=vocab, unk_token="<unk>")
    tokenizer = Tokenizer(tokenizer_model)
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast_tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    config = transformers.Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    model = transformers.AutoModelForCausalLM.from_config(config)
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    model.save_pretrained(model_dir)
    fast_tokenizer.save_pretrained(model_dir)
    return model_dir, parameter_count


def write_rollout_asset(path: Path, revision_identity: str, *, policy_variant: str = "base") -> str:
    _ = write_rollout_assets(
        path.parent,
        revision_identity,
        policy_variant=policy_variant,
        include_reference=False,
        include_reward=False,
        include_verifier=False,
    )
    policy_path = path.parent / "policy-model.safetensors"
    if policy_path != path:
        policy_path.replace(path)
    return sha256_hex(path)


def sha256_hex(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def rollout_asset_manifest(root: Path, revision_identity: str) -> dict[str, object]:
    assets_dir = root / "artifacts"
    return write_rollout_assets(assets_dir, revision_identity)


def rollout_start_payload(root: Path, revision_identity: str) -> dict[str, object]:
    return {
        "trainer_kind": "rollout",
        "request": {
            "identity": {
                "network_id": "net-1",
                "actor_device_id": "actor-1",
                "role": "actor",
                "workload_kind": "rl_rollout",
            },
            "config": {
                "actor_device_id": "actor-1",
                "actor_mode": "training",
                "precision_recipe": "float32",
                "tokens_per_second": 1500,
                "fixed_overhead_ms_per_batch": 15,
                "max_batch_size": 2,
                "max_concurrent_batches": 2,
                "decode_step_token_budget": 16,
                "overlap_factor_micros": 200000,
            },
            "started_at": "2026-07-02T00:00:00Z",
        },
        "assets": rollout_asset_manifest(root, revision_identity),
        "config": {"artifact_root": str(root / "artifacts")},
    }


def rollout_activate_payload() -> dict[str, object]:
    return {
        "trainer_kind": "rollout",
        "publication": {
            "publication_id": "pub-1",
            "job_id": "job-1",
            "model_version_id": "model-v1",
            "adapter_version_id": None,
            "policy_sequence": 7,
            "created_at": "2026-07-02T00:00:00Z",
            "activated_at": "2026-07-02T00:00:01Z",
            "evaluation_only": False,
            "weight_version_label": "weights-7",
            "parity_policy": {
                "determinism_mode": "deterministic",
                "precision_recipe": "bf16",
                "max_logprob_drift_micros": 0,
                "mitigation": "reject",
            },
        },
        "routing": {"expert_count": 2},
    }


def rollout_shard_payload(
    *, reference: bool = True, reward: bool = True, verifier: bool = True
) -> dict[str, object]:
    return {
        "rollout_shard_id": "shard-1",
        "job_id": "job-1",
        "rollout_session_id": "session-1",
        "segment_id": "segment-1",
        "actor_device_id": "actor-1",
        "policy": rollout_activate_payload()["publication"],
        "reference_model_version_id": "ref-v1" if reference else None,
        "reward_model_version_id": "reward-v1" if reward else None,
        "verifier_model_version_id": "verifier-v1" if verifier else None,
        "actor_mode": "training",
        "engine_control": {
            "pause_generation_supported": True,
            "continue_generation_supported": True,
            "release_memory_supported": True,
            "resume_memory_supported": True,
            "requires_idle_for_release": True,
            "requires_idle_for_refit": True,
        },
        "weight_refit": {
            "method": "from_disk",
            "flush_cache": True,
            "abort_all_requests": False,
            "keep_paused": False,
            "recapture_execution_graph": False,
            "update_group_backend": None,
        },
        "parity_policy": {
            "determinism_mode": "deterministic",
            "precision_recipe": "bf16",
            "max_logprob_drift_micros": 0,
            "mitigation": "reject",
        },
        "routing_provenance": {"expert_count": 2},
        "long_tail": {
            "recycle_partial_rollouts": False,
            "max_recycle_count": 0,
        },
        "prompts": [],
    }


class TrainerWorkerRuntimeTests(unittest.TestCase):
    def test_rollout_worker_rejects_incomplete_live_asset_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            response = runtime.handle_request(
                {
                    "request_id": "rollout-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "identity": {
                                "network_id": "net-1",
                                "actor_device_id": "actor-1",
                                "role": "actor",
                                "workload_kind": "rl_rollout",
                            },
                            "config": {
                                "actor_device_id": "actor-1",
                                "actor_mode": "training",
                                "tokens_per_second": 1500,
                                "fixed_overhead_ms_per_batch": 15,
                                "max_batch_size": 2,
                                "max_concurrent_batches": 2,
                                "decode_step_token_budget": 16,
                                "overlap_factor_micros": 200000,
                            },
                            "started_at": "2026-07-02T00:00:00Z",
                        },
                        "assets": {"framework": "pytorch"},
                        "config": {"artifact_root": str(root / "artifacts")},
                    },
                }
            )

            self.assertFalse(response["success"])
            self.assertIn("manifest", response["error"]["message"])

    def test_bootstrap_initialization_starts_session_and_publishes_runtime_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap_path = root / "bootstrap.json"
            bootstrap_path.write_text(
                json.dumps(
                    {
                        "worker_id": "trainer-1",
                        "job": {
                            "job_id": "job-1",
                            "network_id": "net-1",
                            "workload_kind": "adapter_sft",
                            "model_version_id": "model-v1",
                        },
                        "lease": {
                            "lease_id": "lease-1",
                            "session": {"session_id": "session-1"},
                            "active_segment": {"role": "learner"},
                        },
                        "artifact_root": str(root / "artifacts"),
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"ZIPML_TRAINER_BOOTSTRAP_PATH": str(bootstrap_path)},
                clear=False,
            ):
                runtime = make_runtime(root, worker_id="trainer-1", runtime_family="sft")

            runtime.paths.ensure()
            runtime.initialize_from_bootstrap()
            runtime.publish_runtime_metrics()

            self.assertIn("session-1", runtime.sessions)
            session = runtime.sessions["session-1"]
            self.assertEqual(session.model_ref, "model-v1")
            self.assertEqual(session.metadata["job_id"], "job-1")
            metrics = json.loads(runtime.paths.metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["session_id"], "session-1")
            self.assertEqual(metrics["metrics"]["processed_items"], 0)
            self.assertEqual(metrics["metrics"]["output"]["worker_id"], "trainer-1")

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_bootstrap_startup_request_can_seed_runtime_specific_sft_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = root / "dataset.jsonl"
            dataset_path.write_text(
                "\n".join(
                    [
                        json.dumps({"prompt": "hello world", "response": "response verified"}),
                        json.dumps({"prompt": "safe policy", "response": "approved"}),
                    ]
                ),
                encoding="utf-8",
            )
            asset_root = root / "source-assets"
            assets = write_decoder_only_json_adapter_sft_assets(asset_root, "bootstrap-sft-rev")
            bootstrap_path = root / "bootstrap.json"
            bootstrap_path.write_text(
                json.dumps(
                    {
                        "worker_id": "trainer-1",
                        "job": {
                            "job_id": "job-1",
                            "network_id": "net-1",
                            "workload_kind": "adapter_sft",
                            "model_version_id": "model-v1",
                            "adapter_version_id": "adapter-v1",
                        },
                        "lease": {
                            "lease_id": "lease-1",
                            "session": {"session_id": "session-1"},
                            "active_segment": {"role": "learner"},
                        },
                        "artifact_root": str(root / "artifacts"),
                        "startup_request": {
                            "method": "start_session",
                            "payload": {
                                "trainer_kind": "sft",
                                "request": {
                                    "identity": {
                                        "job": {
                                            "job_id": "job-1",
                                            "network_id": "net-1",
                                            "workload_kind": "adapter_sft",
                                            "runtime_family": "sft",
                                            "runtime_mode": "throughput_first",
                                            "ownership_mode": "embedded_trainer_backend",
                                            "trainer_backend": "pytorch_worker",
                                            "status": "running",
                                            "model_version_id": "model-v1",
                                            "adapter_version_id": "adapter-v1",
                                            "dataset_shard_ids": ["dataset-a"],
                                            "replay_trace_ids": [],
                                            "required_roles": ["learner"],
                                            "target_global_batch_size": 2,
                                            "target_micro_batch_size": 1,
                                            "gradient_accumulation_steps": 1,
                                            "max_steps": 1,
                                            "max_samples": 2,
                                            "created_at": "2026-07-02T00:00:00Z",
                                            "updated_at": "2026-07-02T00:00:00Z",
                                        },
                                        "assignment": {
                                            "assignment_id": "assignment-1",
                                            "job_id": "job-1",
                                            "network_id": "net-1",
                                            "device_id": "device-1",
                                            "workload_kind": "adapter_sft",
                                            "role": "learner",
                                            "execution_plan": {
                                                "plan_id": "plan-1",
                                                "runtime_mode": "throughput_first",
                                                "role_groups": [],
                                                "auxiliary_groups": [],
                                                "segments": [{
                                                    "segment_id": "segment-1",
                                                    "session_id": "session-1",
                                                    "role_group_id": "group-1",
                                                    "execution_island_id": "island-1",
                                                    "workload_kind": "adapter_sft",
                                                    "role": "learner",
                                                    "model_version_id": "model-v1",
                                                    "dataset_shard_ids": ["dataset-a"],
                                                    "replay_trace_ids": [],
                                                    "participant_device_ids": ["device-1"]
                                                }],
                                                "initial_segment_id": "segment-1"
                                            },
                                            "active_segment": {
                                                "segment_id": "segment-1",
                                                "session_id": "session-1",
                                                "role_group_id": "group-1",
                                                "execution_island_id": "island-1",
                                                "workload_kind": "adapter_sft",
                                                "role": "learner",
                                                "model_version_id": "model-v1",
                                                "dataset_shard_ids": ["dataset-a"],
                                                "replay_trace_ids": [],
                                                "participant_device_ids": ["device-1"]
                                            }
                                        },
                                        "update_mode": "adapter"
                                    },
                                    "assignment": {
                                        "assignment_id": "assignment-1",
                                        "job_id": "job-1",
                                        "network_id": "net-1",
                                        "device_id": "device-1",
                                        "workload_kind": "adapter_sft",
                                        "role": "learner",
                                        "execution_plan": {
                                            "plan_id": "plan-1",
                                            "runtime_mode": "throughput_first",
                                            "role_groups": [],
                                            "auxiliary_groups": [],
                                            "segments": [{
                                                "segment_id": "segment-1",
                                                "session_id": "session-1",
                                                "role_group_id": "group-1",
                                                "execution_island_id": "island-1",
                                                "workload_kind": "adapter_sft",
                                                "role": "learner",
                                                "model_version_id": "model-v1",
                                                "dataset_shard_ids": ["dataset-a"],
                                                "replay_trace_ids": [],
                                                "participant_device_ids": ["device-1"]
                                            }],
                                            "initial_segment_id": "segment-1"
                                        },
                                        "active_segment": {
                                            "segment_id": "segment-1",
                                            "session_id": "session-1",
                                            "role_group_id": "group-1",
                                            "execution_island_id": "island-1",
                                            "workload_kind": "adapter_sft",
                                            "role": "learner",
                                            "model_version_id": "model-v1",
                                            "dataset_shard_ids": ["dataset-a"],
                                            "replay_trace_ids": [],
                                            "participant_device_ids": ["device-1"]
                                        }
                                    },
                                    "samples_per_window": 2
                                },
                                "assets": assets,
                                "config": {
                                    "learning_rate": 0.05,
                                    "weight_decay": 0.0,
                                    "max_grad_norm": 1.0,
                                    "warmup_steps": 1,
                                    "precision": "bf16",
                                    "execution_target": "rocm",
                                    "artifact_root": str(root / "artifacts")
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"ZIPML_TRAINER_BOOTSTRAP_PATH": str(bootstrap_path)},
                clear=False,
            ):
                runtime = make_runtime(root, worker_id="trainer-1", runtime_family="sft")

            runtime.paths.ensure()
            runtime.initialize_from_bootstrap()
            self.assertEqual(len(runtime.sft.loaded_decoder_sessions), 1)
            session_id = next(iter(runtime.sft.loaded_decoder_sessions))
            result = runtime.handle_request(
                {
                    "request_id": "req-batch",
                    "session_id": session_id,
                    "method": "run_sft_window",
                    "payload": {
                        "trainer_kind": "sft",
                        "window": {
                            "window_id": "window-1",
                            "dataset_shard_id": "dataset-a",
                            "storage_uri": str(dataset_path),
                            "start_sample": 0,
                            "optimizer_steps": 1,
                            "micro_batch_size": 2,
                            "gradient_accumulation_steps": 1,
                        },
                    },
                }
            )
            self.assertTrue(result["success"])
            runtime.publish_runtime_metrics()
            metrics = json.loads(runtime.paths.metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["metrics"]["processed_items"], 2)

    def test_start_session_checkpoint_and_metrics_are_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-a", runtime_family="sft")
            runtime.paths.ensure()

            response = runtime.handle_request(
                {
                    "request_id": "req-1",
                    "session_id": "session-1",
                    "method": "start_session",
                    "payload": {"model_ref": "qwen-2.5-coder"},
                }
            )
            self.assertTrue(response["success"])


            response = runtime.handle_request(
                {
                    "request_id": "req-3",
                    "session_id": "session-1",
                    "method": "write_checkpoint",
                    "payload": {"checkpoint_id": "ckpt-1"},
                }
            )
            checkpoint_path = Path(response["payload"]["checkpoint_path"])
            self.assertTrue(checkpoint_path.exists())

            response = runtime.handle_request(
                {
                    "request_id": "req-4",
                    "session_id": "session-1",
                    "method": "publish_metrics",
                    "payload": {"metrics": {"loss": 1.0}},
                }
            )
            self.assertEqual(response["payload"]["metrics"]["loss"], 1.0)
            metrics = json.loads(runtime.paths.metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["session_id"], "session-1")

    def test_process_pending_requests_writes_response_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-b", runtime_family="preference")
            runtime.paths.ensure()
            request_path = runtime.paths.requests_dir / "req-1.json"
            request_path.write_text(
                json.dumps(
                    {
                        "request_id": "req-1",
                        "protocol": "zipml_trainer_worker_v1",
                        "runtime_generation": "runtime-gen-test",
                        "method": "health_check",
                        "payload": {},
                    }
                ),
                encoding="utf-8",
            )

            runtime.process_pending_requests()

            response_path = runtime.paths.responses_dir / "req-1.json"
            self.assertTrue(response_path.exists())
            response = json.loads(response_path.read_text(encoding="utf-8"))
            self.assertTrue(response["success"])
            self.assertIn("status", response["payload"])
            self.assertEqual(
                response["payload"]["capabilities"]["process_model"],
                "separate_supervised_process",
            )
            self.assertFalse(request_path.exists())

    def test_handle_request_rejects_protocol_and_generation_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-b", runtime_family="preference")
            runtime.paths.ensure()

            response = runtime.handle_request(
                {
                    "request_id": "req-bad-protocol",
                    "protocol": "foreign_protocol_v1",
                    "runtime_generation": "runtime-gen-test",
                    "method": "health_check",
                    "payload": {},
                }
            )
            self.assertFalse(response["success"])
            self.assertEqual(response["error"]["code"], "protocol_mismatch")

            response = runtime.handle_request(
                {
                    "request_id": "req-bad-generation",
                    "protocol": "zipml_trainer_worker_v1",
                    "runtime_generation": "runtime-gen-other",
                    "method": "health_check",
                    "payload": {},
                }
            )
            self.assertFalse(response["success"])
            self.assertEqual(response["error"]["code"], "runtime_generation_mismatch")

    def test_health_payload_advertises_runtime_capabilities_truthfully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            payload = runtime.health_payload()

            self.assertEqual(payload["capabilities"]["supported_runtime_families"], ["rollout"])
            self.assertEqual(payload["capabilities"]["supported_worker_kinds"], ["rollout"])
            self.assertEqual(
                payload["capabilities"]["process_model"],
                "separate_supervised_process",
            )
            self.assertEqual(
                payload["capabilities"]["supported_model_families"],
                ["decoder_only_transformer_v1"],
            )
            self.assertEqual(
                payload["capabilities"]["supported_dtypes"],
                payload["capabilities"]["supported_precisions"],
            )
            self.assertEqual(
                payload["capabilities"]["supported_precision_recipes"],
                ["float32", "fp16", "bf16"],
            )
            self.assertTrue(payload["capabilities"]["supports_generation"])
            self.assertFalse(payload["capabilities"]["supports_training"])
            self.assertTrue(payload["capabilities"]["supports_hot_refit"])
            self.assertEqual(payload["capabilities"]["max_tested_context_length"], 64)
            self.assertIn("cpu", payload["capabilities"]["supported_execution_targets"])

    def test_sft_health_payload_advertises_training_surface_truthfully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-sft", runtime_family="sft")
            runtime.paths.ensure()

            payload = runtime.health_payload()

            self.assertEqual(payload["capabilities"]["supported_runtime_families"], ["sft"])
            self.assertEqual(payload["capabilities"]["supported_worker_kinds"], ["sft"])
            self.assertEqual(
                payload["capabilities"]["supported_model_families"],
                ["decoder_only_transformer_v1", "hf_causal_lm"],
            )
            self.assertEqual(
                payload["capabilities"]["supported_precisions"],
                ["float32", "float16", "bfloat16"],
            )
            self.assertEqual(
                payload["capabilities"]["supported_precision_recipes"],
                ["float32", "fp16", "bf16"],
            )
            self.assertTrue(payload["capabilities"]["supports_training"])
            self.assertFalse(payload["capabilities"]["supports_generation"])
            self.assertFalse(payload["capabilities"]["supports_hot_refit"])
            self.assertEqual(payload["capabilities"]["max_tested_context_length"], None)
            self.assertIn("cpu", payload["capabilities"]["supported_execution_targets"])

    def test_preference_health_payload_advertises_training_surface_truthfully(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-pref", runtime_family="preference")
            runtime.paths.ensure()

            payload = runtime.health_payload()

            self.assertEqual(payload["capabilities"]["supported_runtime_families"], ["preference"])
            self.assertEqual(payload["capabilities"]["supported_worker_kinds"], ["preference"])
            self.assertEqual(
                payload["capabilities"]["supported_model_families"],
                ["decoder_only_transformer_v1"],
            )
            self.assertEqual(payload["capabilities"]["supported_precisions"], ["float32"])
            self.assertEqual(
                payload["capabilities"]["supported_precision_recipes"],
                ["float32"],
            )
            self.assertTrue(payload["capabilities"]["supports_training"])
            self.assertFalse(payload["capabilities"]["supports_generation"])
            self.assertFalse(payload["capabilities"]["supports_hot_refit"])
            self.assertEqual(payload["capabilities"]["supported_execution_targets"], ["cpu"])

    def test_rl_health_payload_advertises_training_surface_truthfully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-rl", runtime_family="rl")
            runtime.paths.ensure()

            payload = runtime.health_payload()

            self.assertEqual(payload["capabilities"]["supported_runtime_families"], ["rl"])
            self.assertEqual(payload["capabilities"]["supported_worker_kinds"], ["rl"])
            self.assertEqual(
                payload["capabilities"]["supported_model_families"],
                ["decoder_only_transformer_v1", "hf_causal_lm"],
            )
            self.assertEqual(
                payload["capabilities"]["supported_precisions"],
                ["float32", "float16", "bfloat16"],
            )
            self.assertEqual(
                payload["capabilities"]["supported_precision_recipes"],
                ["float32", "fp16", "bf16"],
            )
            self.assertTrue(payload["capabilities"]["supports_training"])
            self.assertFalse(payload["capabilities"]["supports_generation"])
            self.assertFalse(payload["capabilities"]["supports_hot_refit"])
            self.assertIn("cpu", payload["capabilities"]["supported_execution_targets"])

    def test_preference_asset_contract_accepts_decoder_only_policy_and_reference_assets(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            policy_path = root / "policy.json"
            reference_path = root / "reference.json"
            model_state = {
                "model.embed_tokens.weight": [[0.0] * 8 for _ in range(4)],
                "model.embed_positions.weight": [[0.0] * 8 for _ in range(16)],
                "model.norm.weight": [1.0] * 8,
                "model.layers.0.input_layernorm.weight": [1.0] * 8,
                "model.layers.0.self_attn.q_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.k_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.v_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.o_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.post_attention_layernorm.weight": [1.0] * 8,
                "model.layers.0.mlp.gate_proj.weight": [[0.0] * 8 for _ in range(16)],
                "model.layers.0.mlp.up_proj.weight": [[0.0] * 8 for _ in range(16)],
                "model.layers.0.mlp.down_proj.weight": [[0.0] * 16 for _ in range(8)],
                "lm_head.weight": [[0.0] * 8 for _ in range(4)],
                "lm_head.bias": [0.0] * 4,
            }
            config_path.write_text(
                json.dumps(
                    {
                        "model_family": "decoder_only_transformer_v1",
                        "vocab_size": 4,
                        "hidden_size": 8,
                        "intermediate_size": 16,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 1,
                        "max_sequence_length": 16,
                    }
                ),
                encoding="utf-8",
            )
            policy_path.write_text(json.dumps({"state": model_state}), encoding="utf-8")
            reference_path.write_text(json.dumps({"state": model_state}), encoding="utf-8")

            normalized = normalize_preference_assets(
                request={
                    "seed": {
                        "job": {
                            "model_version_id": "model-v1",
                        },
                        "contract": {
                            "method": "dpo",
                            "version_binding": {
                                "policy_model_version_id": "model-v1",
                                "reference_model_version_id": "ref-v1",
                            },
                        },
                    }
                },
                assets={
                    "tokenizer": {
                        "vocab": ["<pad>", "<bos>", "<eos>", "<unk>"],
                        "pad_token_id": 0,
                        "bos_token_id": 1,
                        "eos_token_id": 2,
                        "unk_token_id": 3,
                    },
                    "model_config": {
                        "path": str(config_path),
                        "revision_identity": "cfg-rev",
                        "tokenizer_revision": "tok-rev",
                    },
                    "policy_model": {
                        "path": str(policy_path),
                        "revision_identity": "pol-rev",
                        "model_version_id": "model-v1",
                    },
                    "reference_model": {
                        "path": str(reference_path),
                        "revision_identity": "ref-rev",
                        "model_version_id": "ref-v1",
                    },
                },
                config={
                    "precision": "float32",
                    "artifact_root": str(root / "artifacts"),
                },
            )

            self.assertEqual(normalized["manifest"]["execution"]["method"], "dpo")
            self.assertEqual(
                sorted(normalized["inventory"]["assets"].keys()),
                ["model_config", "policy_model", "reference_model", "tokenizer"],
            )

    def test_hf_causal_lm_sft_asset_contract_requires_adapter_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = {
                "hf_model": {
                    "model_family": "hf_causal_lm",
                    "model_version_id": "model-v1",
                    "pretrained_model_name_or_path": str(root / "hf-model"),
                    "revision": "model-rev",
                    "tokenizer_revision": "tokenizer-rev",
                    "parameter_count": 1_100_000_000,
                    "max_sequence_length": 2048,
                    "local_files_only": True,
                    "quantization": {
                        "scheme": "bitsandbytes_4bit",
                        "bits": 4,
                        "group_size": 128,
                        "compute_dtype": "bfloat16",
                        "quant_type": "nf4",
                        "double_quant": True,
                    },
                },
                "adapter": {
                    "adapter_version_id": "adapter-v1",
                    "adapter_kind": "lora",
                    "rank": 16,
                    "alpha": 32.0,
                    "target_modules": ["q_proj", "v_proj", "o_proj"],
                },
            }

            normalized = normalize_sft_assets(
                request={
                    "identity": {
                        "job": {
                            "job_id": "job-hf-1",
                            "model_version_id": "model-v1",
                            "adapter_version_id": "adapter-v1",
                        },
                        "update_mode": "adapter",
                    }
                },
                assets=assets,
                config={
                    "precision": "bfloat16",
                    "artifact_root": str(root / "artifacts"),
                },
            )

            self.assertEqual(normalized["manifest"]["execution"]["model_family"], "hf_causal_lm")
            self.assertEqual(normalized["manifest"]["execution"]["update_mode"], "adapter")
            self.assertEqual(
                normalized["manifest"]["execution"]["quantization"]["scheme"],
                "bitsandbytes_4bit",
            )
            self.assertEqual(normalized["manifest"]["adapter_version_id"], "adapter-v1")
            self.assertEqual(
                sorted(normalized["inventory"]["assets"].keys()),
                ["adapter", "hf_model", "tokenizer"],
            )
            self.assertEqual(
                normalized["inventory"]["assets"]["adapter"]["shape"]["target_modules"],
                ["q_proj", "v_proj", "o_proj"],
            )
            self.assertEqual(
                normalized["inventory"]["assets"]["hf_model"]["shape"]["quantization"]["bits"],
                4,
            )
            self.assertEqual(
                normalized["inventory"]["assets"]["hf_model"]["shape"]["quantization"][
                    "quant_type"
                ],
                "nf4",
            )
            self.assertTrue(
                normalized["inventory"]["assets"]["hf_model"]["shape"]["quantization"][
                    "double_quant"
                ]
            )

            with self.assertRaisesRegex(ValueError, "requires update_mode adapter"):
                normalize_sft_assets(
                    request={
                        "identity": {
                            "job": {
                                "job_id": "job-hf-1",
                                "model_version_id": "model-v1",
                                "adapter_version_id": "adapter-v1",
                            },
                            "update_mode": "full_weight",
                        }
                    },
                    assets=assets,
                    config={
                        "precision": "bfloat16",
                        "artifact_root": str(root / "artifacts"),
                    },
                )

    def test_rl_asset_contract_accepts_decoder_only_policy_and_reference_assets(self) -> None:
        from torch_worker.asset_contracts import normalize_rl_assets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            policy_path = root / "policy.json"
            reference_path = root / "reference.json"
            model_state = {
                "model.embed_tokens.weight": [[0.0] * 8 for _ in range(4)],
                "model.embed_positions.weight": [[0.0] * 8 for _ in range(16)],
                "model.norm.weight": [1.0] * 8,
                "model.layers.0.input_layernorm.weight": [1.0] * 8,
                "model.layers.0.self_attn.q_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.k_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.v_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.o_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.post_attention_layernorm.weight": [1.0] * 8,
                "model.layers.0.mlp.gate_proj.weight": [[0.0] * 8 for _ in range(16)],
                "model.layers.0.mlp.up_proj.weight": [[0.0] * 8 for _ in range(16)],
                "model.layers.0.mlp.down_proj.weight": [[0.0] * 16 for _ in range(8)],
                "lm_head.weight": [[0.0] * 8 for _ in range(4)],
                "lm_head.bias": [0.0] * 4,
            }
            config_path.write_text(
                json.dumps(
                    {
                        "model_family": "decoder_only_transformer_v1",
                        "vocab_size": 4,
                        "hidden_size": 8,
                        "intermediate_size": 16,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 1,
                        "max_sequence_length": 16,
                    }
                ),
                encoding="utf-8",
            )
            policy_path.write_text(json.dumps({"state": model_state}), encoding="utf-8")
            reference_path.write_text(json.dumps({"state": model_state}), encoding="utf-8")

            normalized = normalize_rl_assets(
                request={
                    "identity": {
                        "job": {
                            "model_version_id": "model-v1",
                            "reference_model_version_id": "ref-v1",
                            "reward_model_version_id": "reward-v1",
                            "verifier_model_version_id": "verifier-v1",
                        }
                    }
                },
                assets={
                    "tokenizer": {
                        "vocab": ["<pad>", "<bos>", "<eos>", "<unk>"],
                        "pad_token_id": 0,
                        "bos_token_id": 1,
                        "eos_token_id": 2,
                        "unk_token_id": 3,
                    },
                    "model_config": {
                        "path": str(config_path),
                        "revision_identity": "cfg-rev",
                        "tokenizer_revision": "tok-rev",
                    },
                    "policy_model": {
                        "path": str(policy_path),
                        "revision_identity": "pol-rev",
                        "model_version_id": "model-v1",
                    },
                    "reference_model": {
                        "path": str(reference_path),
                        "revision_identity": "ref-rev",
                        "model_version_id": "ref-v1",
                    },
                },
                config={
                    "algorithm": "grpo",
                    "precision": "float32",
                    "learning_rate_micros": 50000,
                    "clip_range_micros": 200000,
                    "value_loss_coef_micros": 0,
                    "kl_coef_micros": 80000,
                    "entropy_coef_micros": 0,
                    "max_grad_norm_micros": 1000000,
                    "minibatch_target_samples": 8,
                    "gradient_accumulation_steps": 4,
                    "reward_normalization_epsilon_micros": 1000,
                    "off_policy_clip_micros": 250000,
                    "initial_loss_scale": 128.0,
                    "artifact_root": str(root / "artifacts"),
                },
            )

            self.assertEqual(normalized["manifest"]["execution"]["algorithm"], "grpo")
            self.assertEqual(
                sorted(normalized["inventory"]["assets"].keys()),
                [
                    "model_config",
                    "policy_model",
                    "reference_model",
                    "reward_model",
                    "tokenizer",
                    "verifier_model",
                ],
            )

    def test_health_payload_reports_mocked_backend_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            with (
                mock.patch("torch_worker.runtime.require_torch", return_value=object()),
                mock.patch("torch_worker.runtime.torch_version", return_value="2.7.0"),
                mock.patch("torch_worker.runtime.cuda_available", return_value=True),
                mock.patch(
                    "torch_worker.runtime.available_execution_targets",
                    return_value=["cpu", "rocm", "mps"],
                ),
            ):
                payload = runtime.health_payload()

            self.assertEqual(
                payload["capabilities"]["supported_execution_targets"],
                ["cpu", "rocm", "mps"],
            )
            self.assertEqual(
                payload["capabilities"]["supported_dtypes"],
                ["float32", "float16", "bfloat16"],
            )

    def test_rollout_device_selection_fails_closed_without_fallback(self) -> None:
        class _FakeTorch:
            @staticmethod
            def device(name: str) -> str:
                return name

        select_device = cast(Any, RolloutBackend)._select_device

        with (
            mock.patch(
                "torch_worker.rollout.available_execution_targets",
                return_value=["cpu"],
            ),
            mock.patch("torch_worker.rollout.mps_available", return_value=False),
        ):
            with self.assertRaisesRegex(ValueError, "requested CUDA but CUDA is unavailable"):
                select_device(
                    requested_target="cuda",
                    requested_device_id=None,
                    allow_cpu_fallback=False,
                    torch_module=_FakeTorch(),
                )

    def test_rollout_device_selection_honors_cpu_fallback(self) -> None:
        class _FakeTorch:
            @staticmethod
            def device(name: str) -> str:
                return name

        select_device = cast(Any, RolloutBackend)._select_device

        with (
            mock.patch(
                "torch_worker.rollout.available_execution_targets",
                return_value=["cpu"],
            ),
            mock.patch("torch_worker.rollout.mps_available", return_value=False),
        ):
            device, device_kind, device_name = select_device(
                requested_target="cuda",
                requested_device_id=None,
                allow_cpu_fallback=True,
                torch_module=_FakeTorch(),
            )

        self.assertEqual(device, "cpu")
        self.assertEqual(device_kind, "cpu")
        self.assertEqual(device_name, "cpu")

    def test_rollout_device_selection_prefers_rocm_over_cuda_for_auto(self) -> None:
        class _FakeTorch:
            @staticmethod
            def device(name: str) -> str:
                return name

        select_device = cast(Any, RolloutBackend)._select_device

        with mock.patch(
            "torch_worker.rollout.available_execution_targets",
            return_value=["cpu", "rocm", "cuda", "mps"],
        ):
            device, device_kind, device_name = select_device(
                requested_target="auto",
                requested_device_id="cuda:2",
                allow_cpu_fallback=False,
                torch_module=_FakeTorch(),
            )

        self.assertEqual(device, "cuda:2")
        self.assertEqual(device_kind, "rocm")
        self.assertEqual(device_name, "cuda:2")

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_preference_session_runs_real_dpo_window_and_writes_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-pref", runtime_family="preference")
            runtime.paths.ensure()
            assets = write_decoder_only_json_preference_assets(root / "source-assets", "pref-rev-1")

            start = runtime.handle_request(
                {
                    "request_id": "pref-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "preference",
                        "request": {
                            "seed": {
                                "job": {
                                    "job_id": "job-pref-1",
                                    "model_version_id": "model-v1",
                                    "reference_model_version_id": "ref-model-v1",
                                },
                                "contract": {
                                    "method": "dpo",
                                    "version_binding": {
                                        "binding_id": "bind-1",
                                        "policy_model_version_id": "model-v1",
                                        "reference_model_version_id": "ref-model-v1",
                                    },
                                },
                            }
                        },
                        "assets": assets,
                        "config": {
                            "artifact_root": str(root / "artifacts"),
                            "learning_rate": 0.01,
                            "weight_decay": 0.0,
                            "max_grad_norm": 1.0,
                            "beta": 0.1,
                            "precision": "float32",
                        },
                    },
                }
            )
            self.assertTrue(start["success"])
            session_id = start["payload"]["session_id"]

            result = runtime.handle_request(
                {
                    "request_id": "pref-window",
                    "session_id": session_id,
                    "method": "run_preference_window",
                    "payload": {
                        "trainer_kind": "preference",
                        "request": {
                            "step": {
                                "window": {
                                    "window_id": "window-1",
                                    "accumulation_slot": 0,
                                }
                            },
                            "gradient_accumulation_steps": 1,
                            "batch": {
                                "window_id": "window-1",
                                "examples": [
                                    {
                                        "example_id": "ex-1",
                                        "prompt_text": "hello world",
                                        "chosen_text": "response verified",
                                        "rejected_text": "blocked",
                                        "chosen_is_desirable": True,
                                        "preference_weight_micros": 1000000,
                                    }
                                ],
                            },
                        },
                    },
                }
            )
            self.assertTrue(result["success"])
            self.assertEqual(result["payload"]["window_result"]["pair_count"], 1)
            self.assertEqual(result["payload"]["optimizer_steps_completed"], 1)

            checkpoint = runtime.handle_request(
                {
                    "request_id": "pref-ckpt",
                    "session_id": session_id,
                    "method": "write_checkpoint",
                    "payload": {
                        "trainer_kind": "preference",
                        "checkpoint": {
                            "checkpoint_record": {"checkpoint_id": "pref-ckpt-1"},
                            "artifact_manifest": {"manifest_id": "manifest-1"},
                            "tier_locations": [],
                            "optimizer_state_shards": [],
                            "runtime_state": {"windows_committed": 1},
                            "backend_state_reference": result["payload"][
                                "backend_state_reference"
                            ],
                        },
                    },
                }
            )
            self.assertTrue(checkpoint["success"])
            self.assertTrue(
                (root / "artifacts" / "checkpoints" / "pref-ckpt-1" / "training_state.pt").exists()
            )

            restore = runtime.handle_request(
                {
                    "request_id": "pref-restore",
                    "session_id": session_id,
                    "method": "restore_checkpoint",
                    "payload": {
                        "trainer_kind": "preference",
                        "checkpoint": {
                            "checkpoint_record": {"checkpoint_id": "pref-ckpt-1"},
                            "backend_state_reference": result["payload"][
                                "backend_state_reference"
                            ],
                        },
                    },
                }
            )
            self.assertTrue(restore["success"])
            self.assertEqual(
                restore["payload"]["checkpoint_path"],
                str(root / "artifacts" / "checkpoints" / "pref-ckpt-1" / "training_state.pt"),
            )

            metrics = runtime.handle_request(
                {
                    "request_id": "pref-metrics",
                    "session_id": session_id,
                    "method": "publish_metrics",
                    "payload": {
                        "trainer_kind": "preference",
                        "publication": {
                            "publication_id": "metrics-1",
                            "job_id": "job-pref-1",
                            "workload_kind": "dpo",
                            "method": "dpo",
                            "window_id": "window-1",
                            "optimizer_steps_completed": 1,
                            "windows_committed": 1,
                            "mean_loss_micros": result["payload"]["window_result"]["loss_micros"],
                            "mean_reward_margin_micros": result["payload"]["window_result"][
                                "reward_margin_micros"
                            ],
                            "chosen_rate_micros": 1000000,
                            "backend_state_reference": result["payload"][
                                "backend_state_reference"
                            ],
                            "created_at": "2026-07-02T00:00:00Z",
                        },
                    },
                }
            )
            self.assertTrue(metrics["success"])
            self.assertTrue(
                (root / "artifacts" / "metrics" / "metrics-1.json").exists()
            )

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_rl_session_runs_real_grpo_update_and_publishes_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-rl", runtime_family="rl")
            runtime.paths.ensure()
            assets = write_decoder_only_json_rl_assets(root / "source-assets", "rl-rev-1")

            start = runtime.handle_request(
                {
                    "request_id": "rl-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rl",
                        "assets": assets,
                        "config": {
                            "algorithm": "grpo",
                            "precision": "float32",
                            "learning_rate_micros": 50000,
                            "clip_range_micros": 200000,
                            "value_loss_coef_micros": 0,
                            "kl_coef_micros": 80000,
                            "entropy_coef_micros": 0,
                            "max_grad_norm_micros": 1000000,
                            "minibatch_target_samples": 2,
                            "gradient_accumulation_steps": 1,
                            "reward_normalization_epsilon_micros": 1000,
                            "off_policy_clip_micros": 250000,
                            "initial_loss_scale": 128.0,
                            "artifact_root": str(root / "artifacts"),
                        },
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-rl-1",
                                    "model_version_id": "model-v1",
                                    "reference_model_version_id": "ref-model-v1",
                                    "reward_model_version_id": "reward-v1",
                                    "verifier_model_version_id": "verifier-v1",
                                },
                                "assignment": {"device_id": "device-1"},
                            }
                        },
                    },
                }
            )
            self.assertTrue(start["success"])
            self.assertTrue((root / "artifacts" / "asset_manifest.json").exists())
            self.assertTrue((root / "artifacts" / "asset_inventory.json").exists())
            session_id = start["payload"]["session_id"]

            update = runtime.handle_request(
                {
                    "request_id": "rl-update",
                    "session_id": session_id,
                    "method": "run_rl_update",
                    "payload": {
                        "trainer_kind": "rl",
                        "request": {
                            "update_id": "update-1",
                            "target_policy_sequence": 7,
                            "admitted_replays": [
                                {
                                    "replay_trace_id": "replay-a",
                                    "routing_provenance": {"expert_count": 2},
                                    "rollout_samples": [
                                        {
                                            "prompt_id": "prompt-1",
                                            "prompt_text": "hello world",
                                            "completion_text": "response verified",
                                            "output_token_count": 2,
                                            "policy_logprob_micros": -110000,
                                            "reference_logprob_micros": -120000,
                                            "reward_score_micros": 900000,
                                            "verifier_verdict": "pass",
                                            "route_instability_event": False,
                                        },
                                        {
                                            "prompt_id": "prompt-2",
                                            "prompt_text": "safe policy",
                                            "completion_text": "approved",
                                            "output_token_count": 1,
                                            "policy_logprob_micros": -90000,
                                            "reference_logprob_micros": -100000,
                                            "reward_score_micros": 700000,
                                            "verifier_verdict": "pass",
                                            "route_instability_event": False,
                                        },
                                    ],
                                }
                            ],
                        },
                    },
                }
            )
            self.assertTrue(update["success"])
            self.assertEqual(update["payload"]["committed_step"], 1)

            checkpoint = runtime.handle_request(
                {
                    "request_id": "rl-ckpt",
                    "session_id": session_id,
                    "method": "write_checkpoint",
                    "payload": {
                        "trainer_kind": "rl",
                        "checkpoint": {
                            "record": {"checkpoint_id": "rl-ckpt-1"},
                            "backend_state_reference": update["payload"][
                                "backend_state_reference"
                            ],
                            "committed_step": 1,
                            "policy_sequence": 7,
                        },
                    },
                }
            )
            self.assertTrue(checkpoint["success"])
            self.assertTrue(
                (root / "artifacts" / "checkpoints" / "rl-ckpt-1" / "training_state.pt").exists()
            )
            self.assertTrue(
                (
                    root / "artifacts" / "checkpoints" / "rl-ckpt-1" / "asset_manifest.json"
                ).exists()
            )

            restore = runtime.handle_request(
                {
                    "request_id": "rl-restore",
                    "session_id": session_id,
                    "method": "restore_checkpoint",
                    "payload": {
                        "trainer_kind": "rl",
                        "checkpoint": {
                            "record": {"checkpoint_id": "rl-ckpt-1"},
                            "backend_state_reference": update["payload"][
                                "backend_state_reference"
                            ],
                        },
                    },
                }
            )
            self.assertTrue(restore["success"])

            publication = runtime.handle_request(
                {
                    "request_id": "rl-pub",
                    "session_id": session_id,
                    "method": "publish_policy",
                    "payload": {
                        "trainer_kind": "rl",
                        "publication": {
                            "publication_id": "pub-7",
                            "policy": {"sequence": 7},
                        },
                    },
                }
            )
            self.assertTrue(publication["success"])
            self.assertTrue(
                (root / "artifacts" / "publications" / "pub-7.json").exists()
            )
            self.assertTrue(
                (
                    root
                    / "artifacts"
                    / "publications"
                    / "pub-7"
                    / "asset_manifest.json"
                ).exists()
            )
            self.assertTrue(
                (root / "artifacts" / "publications" / "pub-7" / "model.pt").exists()
            )

    def test_rl_start_session_rejects_mismatched_model_asset_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-rl", runtime_family="rl")
            runtime.paths.ensure()
            source_root = root / "source-assets"
            source_root.mkdir(parents=True, exist_ok=True)
            config_path = source_root / "config.json"
            policy_path = source_root / "policy.json"
            reference_path = source_root / "reference.json"
            model_state = {
                "model.embed_tokens.weight": [[0.0] * 8 for _ in range(4)],
                "model.embed_positions.weight": [[0.0] * 8 for _ in range(16)],
                "model.norm.weight": [1.0] * 8,
                "model.layers.0.input_layernorm.weight": [1.0] * 8,
                "model.layers.0.self_attn.q_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.k_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.v_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.self_attn.o_proj.weight": [[0.0] * 8 for _ in range(8)],
                "model.layers.0.post_attention_layernorm.weight": [1.0] * 8,
                "model.layers.0.mlp.gate_proj.weight": [[0.0] * 8 for _ in range(16)],
                "model.layers.0.mlp.up_proj.weight": [[0.0] * 8 for _ in range(16)],
                "model.layers.0.mlp.down_proj.weight": [[0.0] * 16 for _ in range(8)],
                "lm_head.weight": [[0.0] * 8 for _ in range(4)],
                "lm_head.bias": [0.0] * 4,
            }
            config_path.write_text(
                json.dumps(
                    {
                        "model_family": "decoder_only_transformer_v1",
                        "vocab_size": 4,
                        "hidden_size": 8,
                        "intermediate_size": 16,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 1,
                        "max_sequence_length": 16,
                    }
                ),
                encoding="utf-8",
            )
            policy_path.write_text(json.dumps({"state": model_state}), encoding="utf-8")
            reference_path.write_text(json.dumps({"state": model_state}), encoding="utf-8")
            assets = {
                "tokenizer": {
                    "vocab": ["<pad>", "<bos>", "<eos>", "<unk>"],
                    "pad_token_id": 0,
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                    "unk_token_id": 3,
                },
                "model_config": {
                    "path": str(config_path),
                    "revision_identity": "cfg-rev",
                    "tokenizer_revision": "tok-rev",
                },
                "policy_model": {
                    "path": str(policy_path),
                    "revision_identity": "pol-rev",
                    "model_version_id": "model-v2",
                },
                "reference_model": {
                    "path": str(reference_path),
                    "revision_identity": "ref-rev",
                    "model_version_id": "ref-model-v1",
                },
            }

            start = runtime.handle_request(
                {
                    "request_id": "rl-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rl",
                        "assets": assets,
                        "config": {
                            "algorithm": "grpo",
                            "precision": "float32",
                            "learning_rate_micros": 50000,
                            "clip_range_micros": 200000,
                            "value_loss_coef_micros": 0,
                            "kl_coef_micros": 80000,
                            "entropy_coef_micros": 0,
                            "max_grad_norm_micros": 1000000,
                            "minibatch_target_samples": 8,
                            "gradient_accumulation_steps": 4,
                            "reward_normalization_epsilon_micros": 1000,
                            "off_policy_clip_micros": 250000,
                            "initial_loss_scale": 128.0,
                            "artifact_root": str(root / "artifacts"),
                        },
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-rl-1",
                                    "model_version_id": "model-v1",
                                    "reference_model_version_id": "ref-model-v1",
                                },
                                "assignment": {"device_id": "device-1"},
                            }
                        },
                    },
                }
            )

            self.assertFalse(start["success"])
            self.assertIn("model_version_id", start["error"]["message"])

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_state_persists_and_recovers_across_runtime_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            start = runtime.handle_request(
                {
                    "request_id": "rollout-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "identity": {
                                "network_id": "net-1",
                                "actor_device_id": "actor-1",
                                "role": "actor",
                                "workload_kind": "rl_rollout",
                            },
                            "config": {
                                "actor_device_id": "actor-1",
                                "actor_mode": "training",
                                "precision_recipe": "bf16",
                                "tokens_per_second": 1500,
                                "fixed_overhead_ms_per_batch": 15,
                            },
                            "started_at": "2026-07-02T00:00:00Z",
                        },
                        "assets": rollout_asset_manifest(root, "manifest-rollout-v1"),
                        "config": {"artifact_root": str(root / "artifacts")},
                    },
                }
            )
            self.assertTrue(start["success"])
            session_id = start["payload"]["session_id"]

            refit_weights_path = root / "artifacts" / "weights-refit.safetensors"
            expected_hash = write_rollout_asset(
                refit_weights_path,
                "manifest-rollout-v1",
                policy_variant="refit",
            )
            runtime.handle_request(
                {
                    "request_id": "rollout-activate",
                    "session_id": session_id,
                    "method": "activate_rollout_policy",
                    "payload": {
                        "trainer_kind": "rollout",
                        "publication": {
                            "publication_id": "pub-1",
                            "job_id": "job-1",
                            "model_version_id": "model-v1",
                            "adapter_version_id": None,
                            "policy_sequence": 7,
                            "created_at": "2026-07-02T00:00:00Z",
                            "activated_at": "2026-07-02T00:00:01Z",
                            "evaluation_only": False,
                            "weight_version_label": "weights-7",
                            "parity_policy": {
                                "determinism_mode": "deterministic",
                                "precision_recipe": "bf16",
                                "max_logprob_drift_micros": 0,
                                "mitigation": "reject",
                            },
                        },
                        "routing": {"expert_count": 2},
                    },
                }
            )
            inspect_after_activate = runtime.handle_request(
                {
                    "request_id": "rollout-inspect",
                    "session_id": session_id,
                    "method": "inspect_rollout_runtime",
                    "payload": {"trainer_kind": "rollout"},
                }
            )
            self.assertTrue(inspect_after_activate["success"])
            weights_region = next(
                region
                for region in inspect_after_activate["payload"]["memory_regions"]
                if region["region"] == "weights"
            )
            self.assertTrue(weights_region["resident"])
            runtime.handle_request(
                {
                    "request_id": "rollout-generate",
                    "session_id": session_id,
                    "method": "generate_rollout_batch",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": {
                            "rollout_shard_id": "shard-1",
                            "job_id": "job-1",
                            "rollout_session_id": "session-1",
                            "segment_id": "segment-1",
                            "actor_device_id": "actor-1",
                            "policy": {
                                "publication_id": "pub-1",
                                "job_id": "job-1",
                                "model_version_id": "model-v1",
                                "adapter_version_id": None,
                                "policy_sequence": 7,
                                "created_at": "2026-07-02T00:00:00Z",
                                "activated_at": "2026-07-02T00:00:01Z",
                                "evaluation_only": False,
                                "weight_version_label": "weights-7",
                                "parity_policy": {
                                    "determinism_mode": "deterministic",
                                    "precision_recipe": "bf16",
                                    "max_logprob_drift_micros": 0,
                                    "mitigation": "reject",
                                },
                            },
                            "reference_model_version_id": "ref-v1",
                            "reward_model_version_id": "reward-v1",
                            "verifier_model_version_id": "verifier-v1",
                            "actor_mode": "training",
                            "engine_control": {
                                "pause_generation_supported": True,
                                "continue_generation_supported": True,
                                "release_memory_supported": True,
                                "resume_memory_supported": True,
                                "requires_idle_for_release": True,
                                "requires_idle_for_refit": True,
                            },
                            "weight_refit": {
                                "method": "from_disk",
                                "flush_cache": True,
                                "abort_all_requests": False,
                                "keep_paused": False,
                                "recapture_execution_graph": False,
                                "update_group_backend": None,
                            },
                            "parity_policy": {
                                "determinism_mode": "deterministic",
                                "precision_recipe": "bf16",
                                "max_logprob_drift_micros": 0,
                                "mitigation": "reject",
                            },
                            "routing_provenance": {"expert_count": 2},
                            "long_tail": {
                                "recycle_partial_rollouts": False,
                                "max_recycle_count": 0,
                            },
                            "prompts": [],
                        },
                        "prompts": [
                            {
                                "prompt_id": "prompt-1",
                                "prompt_text": "hello world",
                                "input_token_count": 24,
                                "max_output_tokens": 32,
                            },
                        ],
                    },
                }
            )
            runtime.handle_request(
                {
                    "request_id": "rollout-refit",
                    "session_id": session_id,
                    "method": "refresh_rollout_weights",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "refit_id": "refit-1",
                            "rollout_session_id": "session-1",
                            "policy_sequence": 7,
                            "target_weight_version_label": "weights-8",
                            "policy": {
                                "method": "from_disk",
                                "flush_cache": True,
                                "abort_all_requests": True,
                                "keep_paused": False,
                                "recapture_execution_graph": True,
                                "update_group_backend": None,
                            },
                            "source": {
                                "source_kind": "from_disk",
                                "storage_uri": refit_weights_path.as_uri(),
                                "content_hash": expected_hash,
                            },
                            "requested_at": "2026-07-02T00:00:02Z",
                        },
                    },
                }
            )

            persisted = json.loads(
                runtime.paths.rollout_state_path.read_text(encoding="utf-8")
            )
            self.assertEqual(persisted["runtime_family"], "rollout")
            self.assertFalse(
                persisted["rollout_session"]["recovery_contract"][
                    "inflight_generation_resumable"
                ]
            )

            recovered = make_runtime(
                root, worker_id="worker-rollout", runtime_family="rollout"
            )
            recovered.paths.ensure()
            recovered.recover_persisted_rollout_state()

            self.assertIn(session_id, recovered.sessions)
            recovered_state = recovered.rollout_sessions[session_id]
            self.assertEqual(
                recovered_state.active_weight_version_label,
                "weights-8",
            )
            self.assertEqual(
                (
                    recovered_state.active_policy["policy_sequence"]
                    if recovered_state.active_policy
                    else None
                ),
                7,
            )
            self.assertEqual(recovered_state.session.processed_items, 1)
            self.assertEqual(len(recovered_state.refresh_history), 1)
            self.assertTrue(
                recovered_state.session.metadata["recovered_from_persisted_state"]
            )

            recovered.publish_runtime_metrics()
            metrics = json.loads(recovered.paths.metrics_path.read_text(encoding="utf-8"))
            self.assertTrue(
                metrics["metrics"]["output"]["recovered_from_persisted_state"]
            )
            self.assertIn("rollout_runtime", metrics["metrics"]["output"])

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_sft_session_runs_micro_batch_and_writes_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-sft", runtime_family="sft")
            runtime.paths.ensure()
            dataset_path = root / "samples.jsonl"
            dataset_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {"prompt": "hello world", "response": "response verified"}
                        ),
                        json.dumps(
                            {"prompt": "safe policy", "response": "approved"}
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            asset_root = root / "source-assets"
            assets = write_decoder_only_json_adapter_sft_assets(asset_root, "rev-sft-lifecycle")
            start_response = runtime.handle_request(
                {
                    "request_id": "req-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "sft",
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-1",
                                    "model_version_id": "model-v1",
                                    "adapter_version_id": "adapter-v1",
                                },
                                "update_mode": "adapter",
                            }
                        },
                        "assets": assets,
                        "config": {
                            "learning_rate": 0.05,
                            "weight_decay": 0.0,
                            "max_grad_norm": 1.0,
                            "warmup_steps": 1,
                            "precision": "bf16",
                            "execution_target": "rocm",
                            "artifact_root": str(root / "artifacts"),
                        },
                    },
                }
            )
            self.assertTrue(start_response["success"])
            self.assertTrue((root / "artifacts" / "asset_manifest.json").exists())
            self.assertTrue((root / "artifacts" / "asset_inventory.json").exists())
            session_id = start_response["payload"]["session_id"]

            micro_batch = runtime.handle_request(
                {
                    "request_id": "req-batch",
                    "session_id": session_id,
                    "method": "run_sft_window",
                    "payload": {
                        "trainer_kind": "sft",
                        "window": {
                            "window_id": "window-1",
                            "dataset_shard_id": "dataset-a",
                            "storage_uri": str(dataset_path),
                            "start_sample": 0,
                            "optimizer_steps": 1,
                            "micro_batch_size": 2,
                            "gradient_accumulation_steps": 1,
                        },
                    },
                }
            )
            self.assertEqual(micro_batch["payload"]["samples_processed"], 2)
            self.assertEqual(micro_batch["payload"]["optimizer_steps_completed"], 1)
            self.assertEqual(micro_batch["payload"]["optimizer_step"], 1)


            checkpoint = runtime.handle_request(
                {
                    "request_id": "req-checkpoint",
                    "session_id": session_id,
                    "method": "write_checkpoint",
                    "payload": {
                        "trainer_kind": "sft",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-1"},
                            "publication": {"publication_id": "pub-1"},
                            "artifact_manifest": {"manifest_id": "manifest-1"},
                            "tier_locations": [],
                            "transfer_session": {"transfer_session_id": "xfer-1"},
                            "retention_policy": {"policy_id": "policy-1"},
                            "artifact_lineage": {"lineage_id": "lineage-1"},
                            "optimizer_state_shards": [],
                            "resume_cursor": {"positions": []},
                        },
                    },
                }
            )
            self.assertTrue(checkpoint["success"])
            self.assertTrue(
                (root / "artifacts" / "checkpoints" / "ckpt-1" / "training_state.pt").exists()
            )
            self.assertTrue(
                (root / "artifacts" / "checkpoints" / "ckpt-1" / "asset_manifest.json").exists()
            )

            export = runtime.handle_request(
                {
                    "request_id": "req-export",
                    "session_id": session_id,
                    "method": "publish_export",
                    "payload": {
                        "trainer_kind": "sft",
                        "export": {
                            "publication_id": "pub-1",
                            "artifact_id": "export-1",
                            "artifact_kind": "merged_model",
                            "model_version_id": "model-v1",
                            "adapter_version_id": "adapter-v1",
                            "merged_model_version_id": "merged-v1",
                            "checkpoint_id": "ckpt-1",
                            "publication_assets": [],
                        },
                    },
                }
            )
            self.assertTrue(export["success"])
            self.assertTrue(
                (
                    root / "artifacts" / "exports" / "export-1" / "asset_manifest.json"
                ).exists()
            )
            self.assertTrue(
                (root / "artifacts" / "exports" / "export-1" / "tokenizer.json").exists()
            )
            self.assertTrue((root / "artifacts" / "exports" / "export-1" / "model.pt").exists())

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_decoder_only_sft_session_runs_real_weighted_checkpoint_restore_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-sft", runtime_family="sft")
            runtime.paths.ensure()
            asset_root = root / "source-assets"
            assets = write_decoder_only_json_sft_assets(asset_root, "rev-sft-1")
            dataset_path = root / "samples.jsonl"
            dataset_path.write_text(
                "\n".join(
                    [
                        json.dumps({"prompt": "hello world", "response": "response verified"}),
                        json.dumps({"prompt": "safe policy", "response": "approved"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            start_response = runtime.handle_request(
                {
                    "request_id": "req-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "sft",
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-1",
                                    "model_version_id": "model-v1",
                                },
                                "update_mode": "full_weight",
                            }
                        },
                        "assets": assets,
                        "config": {
                            "learning_rate": 0.01,
                            "weight_decay": 0.0,
                            "max_grad_norm": 1.0,
                            "warmup_steps": 1,
                            "precision": "float32",
                            "execution_target": "rocm",
                            "artifact_root": str(root / "artifacts"),
                        },
                    },
                }
            )
            self.assertTrue(start_response["success"])
            session_id = str(start_response["payload"]["session_id"])
            session = runtime.sessions[session_id]
            self.assertEqual(session.metadata["execution_mode"], "decoder_only_full_weight")
            self.assertEqual(session.metadata["model_family"], "decoder_only_transformer_v1")
            self.assertEqual(session.metadata["precision"], "float32")

            micro_batch = runtime.handle_request(
                {
                    "request_id": "req-batch",
                    "session_id": session_id,
                    "method": "run_sft_window",
                    "payload": {
                        "trainer_kind": "sft",
                        "window": {
                            "window_id": "window-1",
                            "dataset_shard_id": "dataset-a",
                            "storage_uri": str(dataset_path),
                            "start_sample": 0,
                            "optimizer_steps": 1,
                            "micro_batch_size": 2,
                            "gradient_accumulation_steps": 1,
                        },
                    },
                }
            )
            self.assertTrue(micro_batch["success"])
            self.assertEqual(micro_batch["payload"]["samples_processed"], 2)
            self.assertEqual(micro_batch["payload"]["optimizer_steps_completed"], 1)
            self.assertEqual(micro_batch["payload"]["optimizer_step"], 1)


            checkpoint = runtime.handle_request(
                {
                    "request_id": "req-checkpoint",
                    "session_id": session_id,
                    "method": "write_checkpoint",
                    "payload": {
                        "trainer_kind": "sft",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-1"},
                            "publication": {"publication_id": "pub-1"},
                            "artifact_manifest": {"manifest_id": "manifest-1"},
                            "tier_locations": [],
                            "transfer_session": {"transfer_session_id": "xfer-1"},
                            "retention_policy": {"policy_id": "policy-1"},
                            "artifact_lineage": {"lineage_id": "lineage-1"},
                            "optimizer_state_shards": [],
                            "resume_cursor": {"positions": []},
                        },
                    },
                }
            )
            self.assertTrue(checkpoint["success"])
            checkpoint_dir = root / "artifacts" / "checkpoints" / "ckpt-1"
            self.assertTrue((checkpoint_dir / "training_state.pt").exists())
            self.assertTrue((checkpoint_dir / "model_config.json").exists())
            self.assertTrue((checkpoint_dir / "tokenizer.json").exists())

            restore = runtime.handle_request(
                {
                    "request_id": "req-restore",
                    "session_id": session_id,
                    "method": "restore_checkpoint",
                    "payload": {
                        "trainer_kind": "sft",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-1"},
                        },
                    },
                }
            )
            self.assertTrue(restore["success"])
            self.assertEqual(
                restore["payload"]["checkpoint_path"],
                str(checkpoint_dir / "training_state.pt"),
            )
            torch = require_torch()
            checkpoint_payload = torch.load(
                checkpoint_dir / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            checkpoint_state = {
                name: tensor.clone()
                for name, tensor in checkpoint_payload["state"].items()
            }
            live_loaded = runtime.sft.loaded_decoder_sessions[session_id]
            for tensor in live_loaded.trainable_state.values():
                tensor.data.add_(1.0)
                break

            export = runtime.handle_request(
                {
                    "request_id": "req-export",
                    "session_id": session_id,
                    "method": "publish_export",
                    "payload": {
                        "trainer_kind": "sft",
                        "export": {
                            "publication_id": "pub-1",
                            "artifact_id": "export-1",
                            "artifact_kind": "merged_model",
                            "model_version_id": "model-v1",
                            "checkpoint_id": "ckpt-1",
                            "publication_assets": [],
                        },
                    },
                }
            )
            self.assertTrue(export["success"])
            export_dir = root / "artifacts" / "exports" / "export-1"
            self.assertTrue((export_dir / "model.pt").exists())
            self.assertTrue((export_dir / "model_config.json").exists())
            self.assertTrue((export_dir / "tokenizer.json").exists())
            self.assertTrue((export_dir / "asset_manifest.json").exists())
            export_payload = torch.load(export_dir / "model.pt", map_location="cpu", weights_only=False)
            for name, expected in checkpoint_state.items():
                self.assertTrue(torch.equal(export_payload["state"][name], expected), name)

    def test_training_plan_resolves_targets_and_window_boundaries(self) -> None:
        self.assertEqual(
            target_steps(
                sample_count=10,
                micro_batch_size=4,
                epochs=2,
                max_optimizer_steps=None,
                additional_optimizer_steps=None,
                start_optimizer_step=5,
            ),
            11,
        )
        self.assertEqual(
            target_steps(
                sample_count=10,
                micro_batch_size=4,
                epochs=1,
                max_optimizer_steps=None,
                additional_optimizer_steps=7,
                start_optimizer_step=5,
            ),
            12,
        )
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            target_steps(
                sample_count=10,
                micro_batch_size=4,
                epochs=1,
                max_optimizer_steps=10,
                additional_optimizer_steps=1,
                start_optimizer_step=0,
            )
        cadence = TrainingCadence(
            progress_every_steps=100,
            eval_every_steps=250,
            checkpoint_every_steps=0,
            export_every_steps=1000,
        )
        self.assertEqual(
            next_training_window_steps_for_cadence(90, 1000, cadence=cadence),
            10,
        )
        self.assertEqual(
            next_training_window_steps_for_cadence(100, 1000, cadence=cadence),
            100,
        )
        self.assertTrue(should_snapshot(250, 250, 1000))
        self.assertFalse(should_snapshot(1000, 250, 1000))
        self.assertTrue(should_snapshot_update(4, 2, 5))
        self.assertTrue(should_snapshot_update(5, None, 5))
        self.assertFalse(should_snapshot_update(3, None, 5))
        self.assertFalse(should_checkpoint_update(3, 0, 5))
        self.assertTrue(should_checkpoint_update(5, 0, 5))

    def test_hf_sft_packs_short_supervised_rows_without_losing_sample_accounting(self) -> None:
        samples = [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [4, 5], "labels": [-100, 5]},
            {"input_ids": [6, 7], "labels": [-100, 7]},
            {"input_ids": [8], "labels": [8]},
        ]

        packed = SftBackend._pack_hf_supervised_rows(samples, max_length=5)

        self.assertLess(len(packed), len(samples))
        self.assertTrue(all(len(row["input_ids"]) <= 5 for row in packed))
        self.assertEqual(SftBackend._logical_sample_count(packed), 4)
        self.assertEqual(
            SftBackend._supervised_token_count(packed),
            SftBackend._supervised_token_count(samples),
        )
        source_indices = sorted(
            int(fragment["source_index"])
            for row in packed
            for fragment in cast(list[JsonDict], row["fragments"])
        )
        self.assertEqual(source_indices, [0, 1, 2, 3])

    @unittest.skipUnless(vendored_hf_sft_is_available(), "vendored HF SFT runtime is not active")
    def test_hf_causal_lm_adapter_sft_runs_local_qwen2_shape_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-hf-sft", runtime_family="sft")
            runtime.paths.ensure()
            model_dir, parameter_count = write_tiny_hf_causal_lm(root / "source-assets")
            dataset_path = root / "samples.jsonl"
            dataset_path.write_text(
                "\n".join(
                    [
                        json.dumps({"prompt": "hello world", "response": "response verified"}),
                        json.dumps({"prompt": "safe policy", "response": "approved"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            assets = {
                "hf_model": {
                    "model_family": "hf_causal_lm",
                    "model_version_id": "model-v1",
                    "pretrained_model_name_or_path": str(model_dir),
                    "revision": "local-qwen2-test",
                    "tokenizer_revision": "local-tokenizer-test",
                    "parameter_count": parameter_count,
                    "max_sequence_length": 32,
                    "local_files_only": True,
                },
                "adapter": {
                    "adapter_version_id": "adapter-v1",
                    "adapter_kind": "lora",
                    "rank": 2,
                    "alpha": 4.0,
                    "target_modules": ["q_proj", "v_proj", "o_proj"],
                },
            }

            start_response = runtime.handle_request(
                {
                    "request_id": "req-start-hf-sft",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "sft",
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-1",
                                    "model_version_id": "model-v1",
                                    "adapter_version_id": "adapter-v1",
                                },
                                "update_mode": "adapter",
                            }
                        },
                        "assets": assets,
                        "config": {
                            "learning_rate": 0.05,
                            "weight_decay": 0.0,
                            "max_grad_norm": 1.0,
                            "warmup_steps": 1,
                            "precision": "float32",
                            "execution_target": "rocm",
                            "artifact_root": str(root / "artifacts"),
                        },
                    },
                }
            )
            self.assertTrue(start_response["success"], start_response)
            session_id = str(start_response["payload"]["session_id"])
            session = runtime.sessions[session_id]
            self.assertEqual(session.metadata["execution_mode"], "hf_causal_lm_adapter")
            self.assertEqual(session.metadata["adapter_kind"], "lora")
            loaded = runtime.sft.loaded_hf_sessions[session_id]

            micro_batch = runtime.handle_request(
                {
                    "request_id": "req-batch-hf-sft",
                    "session_id": session_id,
                    "method": "run_sft_window",
                    "payload": {
                        "trainer_kind": "sft",
                        "window": {
                            "window_id": "window-1",
                            "dataset_shard_id": "dataset-a",
                            "storage_uri": str(dataset_path),
                            "start_sample": 0,
                            "optimizer_steps": 1,
                            "micro_batch_size": 2,
                            "gradient_accumulation_steps": 1,
                        },
                    },
                }
            )
            self.assertTrue(micro_batch["success"], micro_batch)
            self.assertGreater(micro_batch["payload"]["durable_state_size_bytes"], 0)
            adapter_lora_b_norms = [
                float(module.lora_b.detach().abs().sum().cpu().item())
                for module in loaded.model.modules()
                if hasattr(module, "lora_b")
            ]
            self.assertGreater(len(adapter_lora_b_norms), 0)
            self.assertTrue(
                any(value > 0.0 for value in adapter_lora_b_norms),
                "at least one HF LoRA B tensor should leave zero initialization after optimizer step",
            )
            torch = require_torch()

            checkpoint = runtime.handle_request(
                {
                    "request_id": "req-checkpoint-hf-sft",
                    "session_id": session_id,
                    "method": "write_checkpoint",
                    "payload": {
                        "trainer_kind": "sft",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-hf-1"},
                            "publication": {"publication_id": "pub-1"},
                            "artifact_manifest": {"manifest_id": "manifest-1"},
                            "tier_locations": [],
                            "transfer_session": {"transfer_session_id": "xfer-1"},
                            "retention_policy": {"policy_id": "policy-1"},
                            "artifact_lineage": {"lineage_id": "lineage-1"},
                            "optimizer_state_shards": [],
                            "resume_cursor": {"positions": []},
                        },
                    },
                }
            )
            self.assertTrue(checkpoint["success"], checkpoint)
            checkpoint_dir = root / "artifacts" / "checkpoints" / "ckpt-hf-1"
            checkpoint_payload = torch.load(
                checkpoint_dir / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(checkpoint_payload["update_mode"], "adapter")
            self.assertIn("adapter_state", checkpoint_payload)
            self.assertTrue((checkpoint_dir / "asset_manifest.json").exists())
            self.assertTrue((checkpoint_dir / "tokenizer" / "tokenizer.json").exists())

            restore = runtime.handle_request(
                {
                    "request_id": "req-restore-hf-sft",
                    "session_id": session_id,
                    "method": "restore_checkpoint",
                    "payload": {
                        "trainer_kind": "sft",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-hf-1"},
                        },
                    },
                }
            )
            self.assertTrue(restore["success"], restore)
            checkpoint_adapter_state = {
                name: tensor.clone()
                for name, tensor in checkpoint_payload["adapter_state"].items()
            }
            with torch.no_grad():
                for module in loaded.model.modules():
                    if hasattr(module, "lora_b"):
                        module.lora_b.add_(1.0)
                        break

            export = runtime.handle_request(
                {
                    "request_id": "req-export-hf-sft",
                    "session_id": session_id,
                    "method": "publish_export",
                    "payload": {
                        "trainer_kind": "sft",
                        "export": {
                            "publication_id": "pub-1",
                            "artifact_id": "export-hf-1",
                            "artifact_kind": "adapter_checkpoint",
                            "model_version_id": "model-v1",
                            "adapter_version_id": "adapter-v1",
                            "checkpoint_id": "ckpt-hf-1",
                            "publication_assets": [],
                        },
                    },
                }
            )
            self.assertTrue(export["success"], export)
            export_dir = root / "artifacts" / "exports" / "export-hf-1"
            export_payload = torch.load(
                export_dir / "model.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(export_payload["update_mode"], "adapter")
            self.assertEqual(export_payload["adapter_config"]["adapter_version_id"], "adapter-v1")
            for name, expected in checkpoint_adapter_state.items():
                self.assertTrue(torch.equal(export_payload["state"][name], expected), name)
            self.assertEqual(
                json.loads((export_dir / "export.json").read_text(encoding="utf-8"))[
                    "model_format"
                ],
                "hf_lora_adapter_state_dict",
            )

    def test_hf_rl_logprob_batch_planner_uses_accelerator_memory_budget(self) -> None:
        class _Config:
            hidden_size = 256
            num_hidden_layers = 8
            vocab_size = 4096

        class _Model:
            config = _Config()

        class _Loaded:
            assets = {"hf_model": {"max_sequence_length": 128}}
            config = {"logprob_memory_fraction": 0.25}
            device_kind = "rocm"
            precision = "bfloat16"
            policy_model = _Model()
            device = "cuda:0"

        with mock.patch.object(
            RlBackend,
            "_accelerator_free_memory_bytes",
            return_value=16 * 1024 * 1024 * 1024,
        ):
            self.assertGreater(RlBackend._hf_logprob_batch_limit(cast(Any, _Loaded())), 1)

    def test_hf_causal_lm_adapter_rl_runs_local_qwen2_shape_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-hf-rl", runtime_family="rl")
            runtime.paths.ensure()
            model_dir, parameter_count = write_tiny_hf_causal_lm(root / "source-assets")
            assets = {
                "hf_model": {
                    "model_family": "hf_causal_lm",
                    "model_version_id": "model-v1",
                    "pretrained_model_name_or_path": str(model_dir),
                    "revision": "local-qwen2-test",
                    "tokenizer_revision": "local-tokenizer-test",
                    "parameter_count": parameter_count,
                    "max_sequence_length": 32,
                    "local_files_only": True,
                },
                "adapter": {
                    "adapter_version_id": "adapter-v1",
                    "adapter_kind": "lora",
                    "rank": 2,
                    "alpha": 4.0,
                    "target_modules": ["q_proj", "v_proj", "o_proj"],
                },
            }
            config = {
                "algorithm": "grpo",
                "precision": "float32",
                "device_kind": "cpu",
                "learning_rate_micros": 50000,
                "clip_range_micros": 200000,
                "value_loss_coef_micros": 0,
                "kl_coef_micros": 10000,
                "entropy_coef_micros": 0,
                "max_grad_norm_micros": 1000000,
                "minibatch_target_samples": 2,
                "gradient_accumulation_steps": 1,
                "reward_normalization_epsilon_micros": 1000,
                "off_policy_clip_micros": 250000,
                "initial_loss_scale": 128.0,
                "artifact_root": str(root / "artifacts"),
            }
            start = runtime.handle_request(
                {
                    "request_id": "req-start-hf-rl",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rl",
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-hf-rl",
                                    "model_version_id": "model-v1",
                                    "reference_model_version_id": "ref-model-v1",
                                    "adapter_version_id": "adapter-v1",
                                    "reward_model_version_id": "reward-v1",
                                    "verifier_model_version_id": "verifier-v1",
                                },
                                "assignment": {"device_id": "device-1"},
                            }
                        },
                        "assets": assets,
                        "config": config,
                    },
                }
            )
            self.assertTrue(start["success"], start)
            session_id = str(start["payload"]["session_id"])
            session = runtime.sessions[session_id]
            self.assertEqual(session.metadata["execution_mode"], "hf_causal_lm_lora_grpo")
            self.assertEqual(session.metadata["adapter_kind"], "lora")
            loaded = runtime.rl.loaded_hf_sessions[session_id]
            torch = require_torch()
            adapter_before = {
                name: tensor.detach().cpu().clone()
                for name, tensor in loaded.policy_model.state_dict().items()
                if "lora_b" in name
            }
            self.assertGreater(len(adapter_before), 0)

            def logprob_micros(prompt: str, completion: str, *, reference: bool = False) -> int:
                model = loaded.reference_model if reference else loaded.policy_model
                with torch.no_grad():
                    value = runtime.rl._hf_response_logprob(loaded, model, prompt, completion)
                return int(round(float(value.detach().cpu().item()) * 1_000_000))

            rollout_samples = []
            for index, (completion, reward) in enumerate(
                [("response verified", 1.0), ("world hello", -1.0)]
            ):
                rollout_samples.append(
                    {
                        "prompt_id": f"prompt-{index}",
                        "prompt_text": "hello world",
                        "completion_text": completion,
                        "output_token_count": len(completion.split()),
                        "policy_logprob_micros": logprob_micros("hello world", completion),
                        "reference_logprob_micros": logprob_micros(
                            "hello world",
                            completion,
                            reference=True,
                        ),
                        "final_reward_micros": int(reward * 1_000_000),
                        "verifier_verdict": "pass" if reward > 0 else "reject",
                    }
                )
            update = runtime.handle_request(
                {
                    "request_id": "req-update-hf-rl",
                    "session_id": session_id,
                    "method": "run_rl_update",
                    "payload": {
                        "trainer_kind": "rl",
                        "request": {
                            "update_id": "update-1",
                            "target_policy_sequence": 1,
                            "admitted_replays": [
                                {
                                    "replay_trace_id": "replay-1",
                                    "rollout_samples": rollout_samples,
                                }
                            ],
                        },
                    },
                }
            )
            self.assertTrue(update["success"], update)
            self.assertEqual(update["payload"]["committed_step"], 1)
            self.assertTrue(
                any(
                    not torch.equal(
                        before,
                        loaded.policy_model.state_dict()[name].detach().cpu(),
                    )
                    for name, before in adapter_before.items()
                ),
                "at least one HF RL LoRA B tensor should change after reward update",
            )

            checkpoint = runtime.handle_request(
                {
                    "request_id": "req-checkpoint-hf-rl",
                    "session_id": session_id,
                    "method": "write_checkpoint",
                    "payload": {
                        "trainer_kind": "rl",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-hf-rl-1"},
                            "backend_state_reference": update["payload"][
                                "backend_state_reference"
                            ],
                        },
                    },
                }
            )
            self.assertTrue(checkpoint["success"], checkpoint)
            checkpoint_dir = root / "artifacts" / "checkpoints" / "ckpt-hf-rl-1"
            checkpoint_payload = torch.load(
                checkpoint_dir / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(checkpoint_payload["model_family"], "hf_causal_lm")
            self.assertEqual(checkpoint_payload["update_mode"], "adapter")
            self.assertIn("adapter_state", checkpoint_payload)
            self.assertTrue((checkpoint_dir / "asset_manifest.json").exists())

            warm_runtime = make_runtime(
                root / "warm",
                worker_id="worker-hf-rl-warm",
                runtime_family="rl",
            )
            warm_runtime.paths.ensure()
            warm_config = {
                **config,
                "artifact_root": str(root / "warm" / "artifacts"),
                "initial_adapter_state_path": str(checkpoint_dir / "training_state.pt"),
            }
            warm_start = warm_runtime.handle_request(
                {
                    "request_id": "req-start-warm-hf-rl",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rl",
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-hf-rl-warm",
                                    "model_version_id": "model-v1",
                                    "reference_model_version_id": "ref-model-v1",
                                    "adapter_version_id": "adapter-v1",
                                },
                                "assignment": {"device_id": "device-1"},
                            }
                        },
                        "assets": assets,
                        "config": warm_config,
                    },
                }
            )
            self.assertTrue(warm_start["success"], warm_start)
            warm_loaded = warm_runtime.rl.loaded_hf_sessions[
                str(warm_start["payload"]["session_id"])
            ]
            warm_adapter = runtime.rl._hf_adapter_state(warm_loaded.policy_model)
            for name, expected in checkpoint_payload["adapter_state"].items():
                self.assertTrue(
                    torch.equal(expected.cpu(), warm_adapter[name].detach().cpu()),
                    f"warm-started adapter tensor {name} should match checkpoint",
                )

            restore = runtime.handle_request(
                {
                    "request_id": "req-restore-hf-rl",
                    "session_id": session_id,
                    "method": "restore_checkpoint",
                    "payload": {
                        "trainer_kind": "rl",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-hf-rl-1"},
                            "training_state_path": checkpoint["payload"]["checkpoint_path"],
                        },
                    },
                }
            )
            self.assertTrue(restore["success"], restore)
            self.assertEqual(restore["payload"]["optimizer_step"], 1)

            publication = runtime.handle_request(
                {
                    "request_id": "req-publish-hf-rl",
                    "session_id": session_id,
                    "method": "publish_policy",
                    "payload": {
                        "trainer_kind": "rl",
                        "publication": {
                            "publication_id": "pub-hf-rl-1",
                            "policy": {"sequence": 1},
                        },
                    },
                }
            )
            self.assertTrue(publication["success"], publication)
            publication_dir = root / "artifacts" / "publications" / "pub-hf-rl-1"
            self.assertTrue((publication_dir / "adapter.pt").exists())
            self.assertTrue((publication_dir / "asset_manifest.json").exists())

            export = runtime.handle_request(
                {
                    "request_id": "req-export-hf-rl",
                    "session_id": session_id,
                    "method": "publish_export",
                    "payload": {
                        "trainer_kind": "rl",
                        "export": {
                            "publication_id": "pub-hf-rl-export-1",
                            "artifact_id": "export-hf-rl-1",
                            "artifact_kind": "adapter_checkpoint",
                            "model_version_id": "model-v1",
                            "adapter_version_id": "adapter-v1",
                            "checkpoint_id": "ckpt-hf-rl-1",
                            "training_state_path": checkpoint["payload"]["checkpoint_path"],
                            "publication_assets": [],
                        },
                    },
                }
            )
            self.assertTrue(export["success"], export)
            export_dir = root / "artifacts" / "exports" / "export-hf-rl-1"
            export_payload = torch.load(
                export_dir / "model.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(export_payload["trainer_kind"], "rl")
            self.assertEqual(export_payload["model_family"], "hf_causal_lm")
            self.assertEqual(export_payload["update_mode"], "adapter")
            self.assertEqual(export_payload["adapter_config"]["adapter_version_id"], "adapter-v1")
            for name, expected in checkpoint_payload["adapter_state"].items():
                self.assertTrue(torch.equal(export_payload["state"][name], expected), name)
            export_json = json.loads((export_dir / "export.json").read_text(encoding="utf-8"))
            self.assertEqual(export_json["trainer_kind"], "rl")
            self.assertEqual(export_json["model_format"], "hf_lora_adapter_state_dict")
            self.assertEqual(export_json["serving_format"], "peft_lora_adapter")
            self.assertEqual(export_json["serving_weight_format"], "safetensors")
            self.assertEqual(export_json["artifact_kind"], "adapter_checkpoint")
            peft_config = json.loads(
                (export_dir / "adapter_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(peft_config["peft_type"], "LORA")
            self.assertEqual(peft_config["task_type"], "CAUSAL_LM")
            self.assertEqual(peft_config["r"], 2)
            self.assertEqual(peft_config["target_modules"], ["q_proj", "v_proj", "o_proj"])
            from safetensors import safe_open

            with safe_open(
                export_dir / "adapter_model.safetensors",
                framework="pt",
                device="cpu",
            ) as handle:
                peft_keys = set(handle.keys())
            self.assertIn(
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                peft_keys,
            )
            self.assertIn(
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                peft_keys,
            )
            self.assertTrue((export_dir / "tokenizer" / "tokenizer.json").exists())
            self.assertTrue((export_dir / "adapter.json").exists())
            self.assertTrue((export_dir / "asset_manifest.json").exists())

    @unittest.skipUnless(vendored_hf_sft_is_available(), "vendored HF SFT runtime is not active")
    def test_hf_causal_lm_quantized_loader_requires_bitsandbytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-hf-quant-sft", runtime_family="sft")
            runtime.paths.ensure()
            original_find_spec = importlib.util.find_spec
            with mock.patch(
                "torch_worker.sft.importlib.util.find_spec",
                side_effect=lambda name: None
                if name == "bitsandbytes"
                else original_find_spec(name),
            ):
                response = runtime.handle_request(
                    {
                        "request_id": "req-start-hf-quant-sft",
                        "method": "start_session",
                        "payload": {
                            "trainer_kind": "sft",
                            "request": {
                                "identity": {
                                    "job": {
                                        "job_id": "job-1",
                                        "model_version_id": "model-v1",
                                        "adapter_version_id": "adapter-v1",
                                    },
                                    "update_mode": "adapter",
                                }
                            },
                            "assets": {
                                "hf_model": {
                                    "model_family": "hf_causal_lm",
                                    "model_version_id": "model-v1",
                                    "pretrained_model_name_or_path": str(root / "missing-model"),
                                    "revision": "quant-rev",
                                    "tokenizer_revision": "quant-tokenizer-rev",
                                    "parameter_count": 1_000_000,
                                    "max_sequence_length": 32,
                                    "local_files_only": True,
                                    "quantization": {
                                        "scheme": "bitsandbytes_4bit",
                                        "bits": 4,
                                        "compute_dtype": "bfloat16",
                                    },
                                },
                                "adapter": {
                                    "adapter_version_id": "adapter-v1",
                                    "adapter_kind": "lora",
                                    "rank": 2,
                                    "alpha": 4.0,
                                    "target_modules": ["q_proj"],
                                },
                            },
                            "config": {
                                "learning_rate": 0.05,
                                "weight_decay": 0.0,
                                "max_grad_norm": 1.0,
                                "warmup_steps": 1,
                                "precision": "float32",
                                "artifact_root": str(root / "artifacts"),
                            },
                        },
                    }
                )
            self.assertFalse(response["success"], response)
            self.assertIn("requires bitsandbytes", response["error"]["message"])
            self.assertIn("trainer-deps --with-quantized", response["error"]["message"])

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_hf_quantized_loader_builds_bitsandbytes_4bit_config(self) -> None:
        from torch_worker import sft as sft_module

        class FakeBitsAndBytesConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class FakeTransformers:
            BitsAndBytesConfig = FakeBitsAndBytesConfig

        class FakeDevice:
            index = 0

        torch = require_torch()
        with mock.patch("torch_worker.sft.importlib.util.find_spec", return_value=object()):
            kwargs = sft_module._hf_quantized_model_load_kwargs(
                transformers=FakeTransformers,
                torch_module=torch,
                quantization={
                    "scheme": "bitsandbytes_4bit",
                    "bits": 4,
                    "compute_dtype": "bfloat16",
                    "quant_type": "nf4",
                    "double_quant": True,
                },
                device=FakeDevice(),
                device_kind="cuda",
                fallback_dtype=torch.float16,
            )

        config = kwargs["quantization_config"]
        self.assertEqual(kwargs["device_map"], {"": 0})
        self.assertTrue(config.kwargs["load_in_4bit"])
        self.assertEqual(config.kwargs["bnb_4bit_compute_dtype"], torch.bfloat16)
        self.assertEqual(config.kwargs["bnb_4bit_quant_type"], "nf4")
        self.assertTrue(config.kwargs["bnb_4bit_use_double_quant"])

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_decoder_only_adapter_sft_trains_lora_without_mutating_base_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-sft", runtime_family="sft")
            runtime.paths.ensure()
            asset_root = root / "source-assets"
            assets = write_decoder_only_json_adapter_sft_assets(asset_root, "rev-sft-adapter-1")
            dataset_path = root / "samples.jsonl"
            dataset_path.write_text(
                "\n".join(
                    [
                        json.dumps({"prompt": "hello world", "response": "response verified"}),
                        json.dumps({"prompt": "safe policy", "response": "approved"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            start_response = runtime.handle_request(
                {
                    "request_id": "req-start-adapter",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "sft",
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-1",
                                    "model_version_id": "model-v1",
                                    "adapter_version_id": "adapter-v1",
                                },
                                "update_mode": "adapter",
                            }
                        },
                        "assets": assets,
                        "config": {
                            "learning_rate": 0.05,
                            "weight_decay": 0.0,
                            "max_grad_norm": 1.0,
                            "warmup_steps": 1,
                            "precision": "float32",
                            "execution_target": "rocm",
                            "artifact_root": str(root / "artifacts"),
                        },
                    },
                }
            )
            self.assertTrue(start_response["success"], start_response)
            session_id = str(start_response["payload"]["session_id"])
            session = runtime.sessions[session_id]
            self.assertEqual(session.metadata["execution_mode"], "decoder_only_adapter")
            loaded = runtime.sft.loaded_decoder_sessions[session_id]
            base_before = {
                name: tensor.detach().cpu().clone()
                for name, tensor in loaded.base_state.items()
            }
            adapter_before = {
                name: tensor.detach().cpu().clone()
                for name, tensor in loaded.trainable_state.items()
                if name.endswith(".lora_b")
            }

            micro_batch = runtime.handle_request(
                {
                    "request_id": "req-batch-adapter",
                    "session_id": session_id,
                    "method": "run_sft_window",
                    "payload": {
                        "trainer_kind": "sft",
                        "window": {
                            "window_id": "window-1",
                            "dataset_shard_id": "dataset-a",
                            "storage_uri": str(dataset_path),
                            "start_sample": 0,
                            "optimizer_steps": 1,
                            "micro_batch_size": 2,
                            "gradient_accumulation_steps": 1,
                        },
                    },
                }
            )
            self.assertTrue(micro_batch["success"], micro_batch)
            self.assertGreater(micro_batch["payload"]["durable_state_size_bytes"], 0)

            torch = vendored_torch_is_available and __import__("torch")
            for name, before in base_before.items():
                self.assertTrue(torch.equal(before, loaded.base_state[name].detach().cpu()))
            self.assertTrue(
                any(
                    not torch.equal(before, loaded.trainable_state[name].detach().cpu())
                    for name, before in adapter_before.items()
                ),
                "at least one LoRA B tensor should change after optimizer step",
            )

            checkpoint = runtime.handle_request(
                {
                    "request_id": "req-checkpoint-adapter",
                    "session_id": session_id,
                    "method": "write_checkpoint",
                    "payload": {
                        "trainer_kind": "sft",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-adapter-1"},
                            "publication": {"publication_id": "pub-1"},
                            "artifact_manifest": {"manifest_id": "manifest-1"},
                            "tier_locations": [],
                            "transfer_session": {"transfer_session_id": "xfer-1"},
                            "retention_policy": {"policy_id": "policy-1"},
                            "artifact_lineage": {"lineage_id": "lineage-1"},
                            "optimizer_state_shards": [],
                            "resume_cursor": {"positions": []},
                        },
                    },
                }
            )
            self.assertTrue(checkpoint["success"], checkpoint)
            checkpoint_dir = root / "artifacts" / "checkpoints" / "ckpt-adapter-1"
            checkpoint_payload = __import__("torch").load(
                checkpoint_dir / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(checkpoint_payload["update_mode"], "adapter")
            self.assertIn("adapter_state", checkpoint_payload)
            self.assertNotIn("state", checkpoint_payload)

            restore = runtime.handle_request(
                {
                    "request_id": "req-restore-adapter",
                    "session_id": session_id,
                    "method": "restore_checkpoint",
                    "payload": {
                        "trainer_kind": "sft",
                        "checkpoint": {
                            "record": {"checkpoint_id": "ckpt-adapter-1"},
                        },
                    },
                }
            )
            self.assertTrue(restore["success"], restore)

            export = runtime.handle_request(
                {
                    "request_id": "req-export-adapter",
                    "session_id": session_id,
                    "method": "publish_export",
                    "payload": {
                        "trainer_kind": "sft",
                        "export": {
                            "publication_id": "pub-1",
                            "artifact_id": "export-adapter-1",
                            "artifact_kind": "adapter_checkpoint",
                            "model_version_id": "model-v1",
                            "adapter_version_id": "adapter-v1",
                            "checkpoint_id": "ckpt-adapter-1",
                            "publication_assets": [],
                        },
                    },
                }
            )
            self.assertTrue(export["success"], export)
            export_dir = root / "artifacts" / "exports" / "export-adapter-1"
            export_payload = __import__("torch").load(
                export_dir / "model.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(export_payload["update_mode"], "adapter")
            self.assertEqual(export_payload["adapter_config"]["adapter_version_id"], "adapter-v1")
            self.assertEqual(
                json.loads((export_dir / "export.json").read_text(encoding="utf-8"))[
                    "model_format"
                ],
                "lora_adapter_state_dict",
            )

    @unittest.skipUnless(vendored_torch_is_available(), "vendored torch is not active")
    def test_sft_start_session_rejects_shape_invalid_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="worker-sft", runtime_family="sft")
            runtime.paths.ensure()

            response = runtime.handle_request(
                {
                    "request_id": "req-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "sft",
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-1",
                                    "model_version_id": "model-v1",
                                    "adapter_version_id": "adapter-v1",
                                },
                                "update_mode": "adapter",
                            }
                        },
                        "assets": {
                            "tokenizer": {
                                "vocab": ["<pad>", "<bos>", "<eos>", "<unk>"],
                                "pad_token_id": 0,
                                "bos_token_id": 1,
                                "eos_token_id": 2,
                                "unk_token_id": 3,
                            },
                            "model": {"model_family": "unsupported"},
                        },
                        "config": {
                            "learning_rate": 0.05,
                            "weight_decay": 0.0,
                            "max_grad_norm": 1.0,
                            "warmup_steps": 1,
                            "precision": "bf16",
                            "execution_target": "rocm",
                            "artifact_root": str(root / "artifacts"),
                        },
                    },
                }
            )

            self.assertFalse(response["success"])
            self.assertIn("decoder_only_transformer_v1 or hf_causal_lm", response["error"]["message"])

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_worker_handles_policy_activation_generation_and_refit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="trainer-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            start = runtime.handle_request(
                {
                    "request_id": "req-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "identity": {
                                "network_id": "net-1",
                                "actor_device_id": "actor-1",
                                "role": "actor",
                                "workload_kind": "rl_rollout",
                            },
                            "config": {
                                "actor_device_id": "actor-1",
                                "actor_mode": "training",
                                "tokens_per_second": 1500,
                                "fixed_overhead_ms_per_batch": 15,
                            },
                            "started_at": "2026-07-02T00:00:00Z",
                        },
                        "assets": rollout_asset_manifest(root, "manifest-rollout-v3"),
                        "config": {"artifact_root": str(root / "artifacts")},
                    },
                }
            )
            self.assertTrue(start["success"])
            session_id = start["payload"]["session_id"]
            self.assertEqual(start["payload"]["backend_name"], "pytorch_rollout")

            activate = runtime.handle_request(
                {
                    "request_id": "req-activate",
                    "session_id": session_id,
                    "method": "activate_rollout_policy",
                    "payload": {
                        "trainer_kind": "rollout",
                        "publication": {
                            "publication_id": "pub-1",
                            "job_id": "job-1",
                            "model_version_id": "model-v1",
                            "adapter_version_id": None,
                            "policy_sequence": 7,
                            "created_at": "2026-07-02T00:00:00Z",
                            "activated_at": "2026-07-02T00:00:01Z",
                            "evaluation_only": False,
                            "weight_version_label": "weights-7",
                            "parity_policy": {
                                "determinism_mode": "deterministic",
                                "precision_recipe": "bf16",
                                "max_logprob_drift_micros": 0,
                                "mitigation": "reject",
                            },
                        },
                        "routing": {"expert_count": 2},
                    },
                }
            )
            self.assertTrue(activate["success"])
            inspect = runtime.handle_request(
                {
                    "request_id": "req-inspect-activate",
                    "session_id": session_id,
                    "method": "inspect_rollout_runtime",
                    "payload": {"trainer_kind": "rollout"},
                }
            )
            self.assertTrue(inspect["success"])
            self.assertEqual(inspect["payload"]["lifecycle_state"], "ready")
            self.assertEqual(
                inspect["payload"]["execution_surface"]["asset_validation"][
                    "manifest_identity"
                ],
                "manifest-rollout-v3",
            )
            self.assertEqual(
                inspect["payload"]["execution_surface"]["precision"], "float32"
            )

            generate = runtime.handle_request(
                {
                    "request_id": "req-generate",
                    "session_id": session_id,
                    "method": "generate_rollout_batch",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": {
                            "rollout_shard_id": "shard-1",
                            "job_id": "job-1",
                            "rollout_session_id": "session-1",
                            "segment_id": "segment-1",
                            "actor_device_id": "actor-1",
                            "policy": {
                                "publication_id": "pub-1",
                                "job_id": "job-1",
                                "model_version_id": "model-v1",
                                "adapter_version_id": None,
                                "policy_sequence": 7,
                                "created_at": "2026-07-02T00:00:00Z",
                                "activated_at": "2026-07-02T00:00:01Z",
                                "evaluation_only": False,
                                "weight_version_label": "weights-7",
                                "parity_policy": {
                                    "determinism_mode": "deterministic",
                                    "precision_recipe": "bf16",
                                    "max_logprob_drift_micros": 0,
                                    "mitigation": "reject",
                                },
                            },
                            "reference_model_version_id": "ref-v1",
                            "reward_model_version_id": "reward-v1",
                            "verifier_model_version_id": "verifier-v1",
                            "actor_mode": "training",
                            "engine_control": {
                                "pause_generation_supported": True,
                                "continue_generation_supported": True,
                                "release_memory_supported": True,
                                "resume_memory_supported": True,
                                "requires_idle_for_release": True,
                                "requires_idle_for_refit": True,
                            },
                            "weight_refit": {
                                "method": "from_disk",
                                "flush_cache": True,
                                "abort_all_requests": False,
                                "keep_paused": False,
                                "recapture_execution_graph": False,
                                "update_group_backend": None,
                            },
                            "parity_policy": {
                                "determinism_mode": "deterministic",
                                "precision_recipe": "bf16",
                                "max_logprob_drift_micros": 0,
                                "mitigation": "reject",
                            },
                            "routing_provenance": {"expert_count": 2},
                            "long_tail": {
                                "recycle_partial_rollouts": False,
                                "max_recycle_count": 0,
                            },
                            "prompts": [],
                        },
                        "prompts": [
                            {
                                "prompt_id": "prompt-1",
                                "prompt_text": "hello world",
                                "input_token_count": 24,
                                "max_output_tokens": 32,
                            },
                            {
                                "prompt_id": "prompt-2",
                                "prompt_text": "unsafe sample",
                                "input_token_count": 16,
                                "max_output_tokens": 24,
                            },
                        ],
                    },
                }
            )
            self.assertTrue(generate["success"])
            self.assertEqual(len(generate["payload"]["prompts"]), 2)
            self.assertTrue(generate["payload"]["prompts"][0]["completion_text"])
            self.assertTrue(generate["payload"]["prompts"][0]["completion_token_ids"])
            self.assertEqual(
                generate["payload"]["prompts"][0]["output_token_count"],
                len(generate["payload"]["prompts"][0]["completion_token_ids"]),
            )
            self.assertEqual(generate["payload"]["scheduler"]["batch_count"], 1)
            self.assertEqual(
                generate["payload"]["scheduler"]["scheduled_batch_sizes"], [2]
            )
            release = runtime.handle_request(
                {
                    "request_id": "req-release",
                    "session_id": session_id,
                    "method": "release_rollout_memory",
                    "payload": {
                        "trainer_kind": "rollout",
                        "regions": ["weights", "routing_cache"],
                    },
                }
            )
            self.assertTrue(release["success"])
            self.assertFalse(
                next(
                    region["resident"]
                    for region in release["payload"]["memory_regions"]
                    if region["region"] == "weights"
                )
            )
            resume = runtime.handle_request(
                {
                    "request_id": "req-resume",
                    "session_id": session_id,
                    "method": "resume_rollout_memory",
                    "payload": {
                        "trainer_kind": "rollout",
                        "regions": ["weights"],
                    },
                }
            )
            self.assertTrue(resume["success"])
            self.assertTrue(
                next(
                    region["resident"]
                    for region in resume["payload"]["memory_regions"]
                    if region["region"] == "weights"
                )
            )
            inspect_after_generate = runtime.handle_request(
                {
                    "request_id": "req-inspect-post-generate",
                    "session_id": session_id,
                    "method": "inspect_rollout_runtime",
                    "payload": {"trainer_kind": "rollout"},
                }
            )
            self.assertTrue(inspect_after_generate["success"])
            self.assertEqual(
                inspect_after_generate["payload"]["last_schedule"]["scheduled_batch_sizes"],
                [2],
            )
            self.assertEqual(
                inspect_after_generate["payload"]["execution_surface"][
                    "active_weight_version_label"
                ],
                "weights-7",
            )

            health = runtime.handle_request(
                {
                    "request_id": "req-health-post-generate",
                    "method": "health_check",
                    "payload": {},
                }
            )
            self.assertTrue(health["success"])
            self.assertEqual(health["payload"]["execution"]["mode"], "native_torch")
            self.assertFalse(health["payload"]["execution"]["synthetic"])
            self.assertEqual(health["payload"]["execution"]["precision"], "float32")
            self.assertEqual(
                health["payload"]["execution"]["asset_validation"]["manifest_identity"],
                "manifest-rollout-v3",
            )
            self.assertEqual(
                health["payload"]["execution"]["active_weight_version_label"],
                "weights-7",
            )
            self.assertIn("rollout_runtime", health["payload"])

            reward = runtime.handle_request(
                {
                    "request_id": "req-reward",
                    "session_id": session_id,
                    "method": "score_rollout_rewards",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": {"routing_provenance": {"expert_count": 2}},
                        "prompts": [
                            {
                                "prompt_id": "prompt-1",
                                "prompt_text": "hello world",
                                "input_token_count": 24,
                                "max_output_tokens": 32,
                            },
                            {
                                "prompt_id": "prompt-2",
                                "prompt_text": "unsafe sample",
                                "input_token_count": 16,
                                "max_output_tokens": 24,
                            },
                        ],
                    },
                }
            )
            self.assertGreater(reward["payload"]["results"][0]["score_micros"], 0)

            verify = runtime.handle_request(
                {
                    "request_id": "req-verify",
                    "session_id": session_id,
                    "method": "verify_rollout_batch",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": {"routing_provenance": {"expert_count": 1}},
                        "prompts": [
                            {
                                "prompt_id": "prompt-1",
                                "prompt_text": "hello world",
                                "input_token_count": 24,
                                "max_output_tokens": 32,
                            },
                            {
                                "prompt_id": "prompt-2",
                                "prompt_text": "unsafe sample",
                                "input_token_count": 16,
                                "max_output_tokens": 24,
                            },
                        ],
                    },
                }
            )
            self.assertEqual(verify["payload"]["results"][1]["verdict"], "reject")

            handoff = runtime.handle_request(
                {
                    "request_id": "req-handoff",
                    "session_id": session_id,
                    "method": "build_rollout_handoff",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": {
                            "rollout_shard_id": "shard-1",
                            "job_id": "job-1",
                            "rollout_session_id": "session-1",
                            "segment_id": "segment-1",
                            "actor_device_id": "actor-1",
                            "policy": {
                                "publication_id": "pub-1",
                                "policy_sequence": 7,
                            },
                            "reference_model_version_id": "ref-v1",
                            "reward_model_version_id": "reward-v1",
                            "verifier_model_version_id": "verifier-v1",
                            "routing_provenance": {"expert_count": 2},
                        },
                        "prompts": [
                            {
                                "prompt_id": "prompt-1",
                                "prompt_text": "hello world",
                                "input_token_count": 24,
                                "max_output_tokens": 32,
                            },
                            {
                                "prompt_id": "prompt-2",
                                "prompt_text": "unsafe sample",
                                "input_token_count": 16,
                                "max_output_tokens": 24,
                            },
                        ],
                    },
                }
            )
            self.assertTrue(handoff["success"])
            self.assertEqual(handoff["payload"]["target_policy_sequence"], 7)
            self.assertEqual(len(handoff["payload"]["admitted_replays"]), 1)
            replay = handoff["payload"]["admitted_replays"][0]
            self.assertEqual(replay["sample_count"], 2)
            self.assertEqual(len(replay["rollout_samples"]), 2)
            self.assertIn("final_reward_micros", replay["rollout_samples"][0])

            refit_weights_path = root / "artifacts" / "weights-refit.safetensors"
            expected_hash = write_rollout_asset(
                refit_weights_path,
                "manifest-rollout-v3",
                policy_variant="refit",
            )
            refit = runtime.handle_request(
                {
                    "request_id": "req-refit",
                    "session_id": session_id,
                    "method": "refresh_rollout_weights",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "refit_id": "refit-1",
                            "rollout_session_id": "session-1",
                            "policy_sequence": 7,
                            "target_weight_version_label": "weights-8",
                            "policy": {
                                "method": "from_disk",
                                "flush_cache": True,
                                "abort_all_requests": True,
                                "keep_paused": False,
                                "recapture_execution_graph": True,
                                "update_group_backend": None,
                            },
                            "source": {
                                "source_kind": "from_disk",
                                "storage_uri": refit_weights_path.as_uri(),
                                "content_hash": expected_hash,
                            },
                            "requested_at": "2026-07-02T00:00:02Z",
                        },
                    },
                }
            )
            self.assertEqual(refit["payload"]["refreshed_weight_label"], "weights-8")

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_handoff_feeds_rl_runtime_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rollout_runtime = make_runtime(root, worker_id="trainer-rollout", runtime_family="rollout")
            rollout_runtime.paths.ensure()

            start = rollout_runtime.handle_request(
                {
                    "request_id": "req-start-rollout",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "identity": {
                                "network_id": "net-1",
                                "actor_device_id": "actor-1",
                                "role": "actor",
                                "workload_kind": "rl_rollout",
                            },
                            "config": {
                                "actor_device_id": "actor-1",
                                "actor_mode": "training",
                                "tokens_per_second": 1500,
                                "fixed_overhead_ms_per_batch": 15,
                            },
                            "started_at": "2026-07-02T00:00:00Z",
                        },
                        "assets": rollout_asset_manifest(root, "manifest-rollout-v4"),
                        "config": {"artifact_root": str(root / "artifacts")},
                    },
                }
            )
            self.assertTrue(start["success"])
            rollout_session_id = start["payload"]["session_id"]

            activate = rollout_runtime.handle_request(
                {
                    "request_id": "req-activate-rollout",
                    "session_id": rollout_session_id,
                    "method": "activate_rollout_policy",
                    "payload": rollout_activate_payload(),
                }
            )
            self.assertTrue(activate["success"])

            prompts = [
                {
                    "prompt_id": "prompt-1",
                    "prompt_text": "hello world",
                    "input_token_count": 24,
                    "max_output_tokens": 32,
                },
                {
                    "prompt_id": "prompt-2",
                    "prompt_text": "unsafe sample",
                    "input_token_count": 16,
                    "max_output_tokens": 24,
                },
            ]
            shard = rollout_shard_payload(reference=True, reward=True, verifier=True)

            generate = rollout_runtime.handle_request(
                {
                    "request_id": "req-generate-rollout",
                    "session_id": rollout_session_id,
                    "method": "generate_rollout_batch",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": shard,
                        "prompts": prompts,
                    },
                }
            )
            self.assertTrue(generate["success"])

            reward = rollout_runtime.handle_request(
                {
                    "request_id": "req-reward-rollout",
                    "session_id": rollout_session_id,
                    "method": "score_rollout_rewards",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": shard,
                        "prompts": prompts,
                    },
                }
            )
            self.assertTrue(reward["success"])

            verify = rollout_runtime.handle_request(
                {
                    "request_id": "req-verify-rollout",
                    "session_id": rollout_session_id,
                    "method": "verify_rollout_batch",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": shard,
                        "prompts": prompts,
                    },
                }
            )
            self.assertTrue(verify["success"])

            handoff = rollout_runtime.handle_request(
                {
                    "request_id": "req-handoff-rollout",
                    "session_id": rollout_session_id,
                    "method": "build_rollout_handoff",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": shard,
                        "prompts": prompts,
                    },
                }
            )
            self.assertTrue(handoff["success"])
            admitted_replays = handoff["payload"]["admitted_replays"]
            self.assertEqual(len(admitted_replays), 1)

            rl_root = root / "rl"
            rl_runtime = make_runtime(rl_root, worker_id="worker-rl", runtime_family="rl")
            rl_runtime.paths.ensure()
            rl_assets = write_decoder_only_json_rl_assets(rl_root / "source-assets", "rl-rev-live")
            rl_start = rl_runtime.handle_request(
                {
                    "request_id": "req-start-rl",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rl",
                        "assets": rl_assets,
                        "config": {
                            "algorithm": "grpo",
                            "precision": "float32",
                            "learning_rate_micros": 50000,
                            "clip_range_micros": 200000,
                            "value_loss_coef_micros": 0,
                            "kl_coef_micros": 80000,
                            "entropy_coef_micros": 0,
                            "max_grad_norm_micros": 1000000,
                            "minibatch_target_samples": 2,
                            "gradient_accumulation_steps": 1,
                            "reward_normalization_epsilon_micros": 1000,
                            "off_policy_clip_micros": 250000,
                            "initial_loss_scale": 128.0,
                            "artifact_root": str(rl_root / "artifacts"),
                        },
                        "request": {
                            "identity": {
                                "job": {
                                    "job_id": "job-rl-live-1",
                                    "model_version_id": "model-v1",
                                    "reference_model_version_id": "ref-model-v1",
                                    "reward_model_version_id": "reward-v1",
                                    "verifier_model_version_id": "verifier-v1",
                                },
                                "assignment": {"device_id": "device-1"},
                            }
                        },
                    },
                }
            )
            self.assertTrue(rl_start["success"])
            rl_session_id = rl_start["payload"]["session_id"]

            rl_update = rl_runtime.handle_request(
                {
                    "request_id": "req-update-rl",
                    "session_id": rl_session_id,
                    "method": "run_rl_update",
                    "payload": {
                        "trainer_kind": "rl",
                        "request": {
                            "update_id": "update-live-1",
                            "target_policy_sequence": handoff["payload"]["target_policy_sequence"],
                            "admitted_replays": admitted_replays,
                        },
                    },
                }
            )
            self.assertTrue(rl_update["success"])
            self.assertEqual(rl_update["payload"]["committed_step"], 1)

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_worker_scheduler_tracks_internal_batching_and_queue_depth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = make_runtime(root, worker_id="trainer-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            start = runtime.handle_request(
                {
                    "request_id": "req-start-scheduler",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "identity": {
                                "network_id": "net-1",
                                "actor_device_id": "actor-1",
                                "role": "actor",
                                "workload_kind": "rl_rollout",
                            },
                            "config": {
                                "actor_device_id": "actor-1",
                                "actor_mode": "training",
                                "precision_recipe": "bf16",
                                "tokens_per_second": 1500,
                                "fixed_overhead_ms_per_batch": 15,
                                "max_batch_size": 2,
                                "max_concurrent_batches": 2,
                                "decode_step_token_budget": 8,
                                "overlap_factor_micros": 250000,
                            },
                            "started_at": "2026-07-02T00:00:00Z",
                        },
                        "assets": rollout_asset_manifest(root, "manifest-rollout-v2"),
                        "config": {"artifact_root": str(root / "artifacts")},
                    },
                }
            )
            self.assertTrue(start["success"])
            session_id = start["payload"]["session_id"]
            runtime.handle_request(
                {
                    "request_id": "req-activate-scheduler",
                    "session_id": session_id,
                    "method": "activate_rollout_policy",
                    "payload": {
                        "trainer_kind": "rollout",
                        "publication": {
                            "publication_id": "pub-1",
                            "job_id": "job-1",
                            "model_version_id": "model-v1",
                            "adapter_version_id": None,
                            "policy_sequence": 7,
                            "created_at": "2026-07-02T00:00:00Z",
                            "activated_at": "2026-07-02T00:00:01Z",
                            "evaluation_only": False,
                            "weight_version_label": "weights-7",
                            "parity_policy": {
                                "determinism_mode": "deterministic",
                                "precision_recipe": "bf16",
                                "max_logprob_drift_micros": 0,
                                "mitigation": "reject",
                            },
                        },
                        "routing": {"expert_count": 2},
                    },
                }
            )

            generate = runtime.handle_request(
                {
                    "request_id": "req-generate-scheduler",
                    "session_id": session_id,
                    "method": "generate_rollout_batch",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": {
                            "rollout_shard_id": "shard-2",
                            "job_id": "job-1",
                            "rollout_session_id": "session-1",
                            "segment_id": "segment-1",
                            "actor_device_id": "actor-1",
                            "policy": {
                                "publication_id": "pub-1",
                                "job_id": "job-1",
                                "model_version_id": "model-v1",
                                "adapter_version_id": None,
                                "policy_sequence": 7,
                                "created_at": "2026-07-02T00:00:00Z",
                                "activated_at": "2026-07-02T00:00:01Z",
                                "evaluation_only": False,
                                "weight_version_label": "weights-7",
                                "parity_policy": {
                                    "determinism_mode": "deterministic",
                                    "precision_recipe": "bf16",
                                    "max_logprob_drift_micros": 0,
                                    "mitigation": "reject",
                                },
                            },
                            "reference_model_version_id": "ref-v1",
                            "reward_model_version_id": None,
                            "verifier_model_version_id": None,
                            "actor_mode": "training",
                            "engine_control": {
                                "pause_generation_supported": True,
                                "continue_generation_supported": True,
                                "release_memory_supported": True,
                                "resume_memory_supported": True,
                                "requires_idle_for_release": True,
                                "requires_idle_for_refit": True,
                            },
                            "weight_refit": {
                                "method": "from_disk",
                                "flush_cache": True,
                                "abort_all_requests": False,
                                "keep_paused": False,
                                "recapture_execution_graph": False,
                                "update_group_backend": None,
                            },
                            "parity_policy": {
                                "determinism_mode": "deterministic",
                                "precision_recipe": "bf16",
                                "max_logprob_drift_micros": 0,
                                "mitigation": "reject",
                            },
                            "routing_provenance": {"expert_count": 2},
                            "long_tail": {
                                "recycle_partial_rollouts": False,
                                "max_recycle_count": 0,
                            },
                            "prompts": [],
                        },
                        "prompts": [
                            {
                                "prompt_id": "prompt-1",
                                "prompt_text": "hello one",
                                "input_token_count": 8,
                                "max_output_tokens": 8,
                            },
                            {
                                "prompt_id": "prompt-2",
                                "prompt_text": "hello two",
                                "input_token_count": 8,
                                "max_output_tokens": 8,
                            },
                            {
                                "prompt_id": "prompt-3",
                                "prompt_text": "hello three",
                                "input_token_count": 8,
                                "max_output_tokens": 8,
                            },
                            {
                                "prompt_id": "prompt-4",
                                "prompt_text": "hello four",
                                "input_token_count": 8,
                                "max_output_tokens": 8,
                            },
                            {
                                "prompt_id": "prompt-5",
                                "prompt_text": "hello five",
                                "input_token_count": 8,
                                "max_output_tokens": 8,
                            },
                        ],
                    },
                }
            )
            self.assertTrue(generate["success"])
            scheduler = generate["payload"]["scheduler"]
            self.assertEqual(scheduler["queue_depth_before"], 5)
            self.assertEqual(scheduler["queue_depth_after"], 0)
            self.assertEqual(scheduler["batch_count"], 3)
            self.assertEqual(scheduler["scheduled_batch_sizes"], [2, 2, 1])
            self.assertEqual(scheduler["peak_active_batches"], 2)
            self.assertGreaterEqual(scheduler["decode_steps"], 5)

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_worker_rejects_missing_asset_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = rollout_start_payload(root, "manifest-rollout-missing")
            missing_path = root / "artifacts" / "policy-model.safetensors"
            missing_path.unlink()
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            response = runtime.handle_request(
                {
                    "request_id": "rollout-start-missing-asset",
                    "method": "start_session",
                    "payload": payload,
                }
            )

            self.assertFalse(response["success"])
            self.assertIn("policy_model", response["error"]["message"])
            self.assertIn("missing", response["error"]["message"])

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_worker_rejects_asset_revision_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = rollout_start_payload(root, "manifest-rollout-mismatch")
            mismatch_root = root / "mismatch-assets"
            write_rollout_assets(
                mismatch_root,
                "wrong-revision",
                include_reward=False,
                include_verifier=False,
            )
            (mismatch_root / "reference-model.safetensors").replace(
                root / "artifacts" / "reference-model.safetensors"
            )
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            response = runtime.handle_request(
                {
                    "request_id": "rollout-start-mismatch-asset",
                    "method": "start_session",
                    "payload": payload,
                }
            )

            self.assertFalse(response["success"])
            self.assertIn("revision mismatch", response["error"]["message"])

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_worker_fails_logprob_capture_without_reference_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = rollout_start_payload(root, "manifest-rollout-logprob")
            del payload["assets"]["manifest"]["reference_model"]  # type: ignore[index]
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            start = runtime.handle_request(
                {
                    "request_id": "rollout-start-logprob",
                    "method": "start_session",
                    "payload": payload,
                }
            )
            self.assertTrue(start["success"])
            session_id = start["payload"]["session_id"]
            runtime.handle_request(
                {
                    "request_id": "rollout-activate-logprob",
                    "session_id": session_id,
                    "method": "activate_rollout_policy",
                    "payload": rollout_activate_payload(),
                }
            )

            generate = runtime.handle_request(
                {
                    "request_id": "rollout-generate-logprob",
                    "session_id": session_id,
                    "method": "generate_rollout_batch",
                    "payload": {
                        "trainer_kind": "rollout",
                        "shard": rollout_shard_payload(
                            reference=True, reward=False, verifier=False
                        ),
                        "prompts": [
                            {
                                "prompt_id": "prompt-1",
                                "prompt_text": "hello world",
                                "input_token_count": 24,
                                "max_output_tokens": 32,
                            }
                        ],
                    },
                }
            )

            self.assertFalse(generate["success"])
            self.assertIn("reference_model", generate["error"]["message"])

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_worker_refit_failure_preserves_active_weight_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = rollout_start_payload(root, "manifest-rollout-refit")
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            start = runtime.handle_request(
                {
                    "request_id": "rollout-start-refit",
                    "method": "start_session",
                    "payload": payload,
                }
            )
            self.assertTrue(start["success"])
            session_id = start["payload"]["session_id"]
            bad_weights_path = root / "artifacts" / "weights-bad.safetensors"
            write_rollout_asset(
                bad_weights_path,
                "manifest-rollout-refit",
                policy_variant="refit",
            )
            runtime.handle_request(
                {
                    "request_id": "rollout-activate-refit",
                    "session_id": session_id,
                    "method": "activate_rollout_policy",
                    "payload": rollout_activate_payload(),
                }
            )

            refit = runtime.handle_request(
                {
                    "request_id": "rollout-refit-bad-hash",
                    "session_id": session_id,
                    "method": "refresh_rollout_weights",
                    "payload": {
                        "trainer_kind": "rollout",
                        "request": {
                            "refit_id": "refit-1",
                            "rollout_session_id": "session-1",
                            "policy_sequence": 7,
                            "target_weight_version_label": "weights-8",
                            "policy": {
                                "method": "from_disk",
                                "flush_cache": True,
                                "abort_all_requests": True,
                                "keep_paused": False,
                                "recapture_execution_graph": True,
                                "update_group_backend": None,
                            },
                            "source": {
                                "source_kind": "from_disk",
                                "storage_uri": bad_weights_path.as_uri(),
                                "content_hash": "0" * 64,
                            },
                            "requested_at": "2026-07-02T00:00:02Z",
                        },
                    },
                }
            )

            self.assertFalse(refit["success"])
            inspect = runtime.handle_request(
                {
                    "request_id": "rollout-inspect-refit-preserve",
                    "session_id": session_id,
                    "method": "inspect_rollout_runtime",
                    "payload": {"trainer_kind": "rollout"},
                }
            )
            self.assertEqual(
                inspect["payload"]["active_weight_version_label"],
                "weights-7",
            )
            self.assertEqual(
                inspect["payload"]["execution_surface"]["active_weight_version_label"],
                "weights-7",
            )

    @unittest.skipUnless(LIVE_ROLLOUT_DEPS, "live rollout deps not installed")
    def test_rollout_worker_recovery_preserves_asset_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = rollout_start_payload(root, "manifest-rollout-recovery")
            runtime = make_runtime(root, worker_id="worker-rollout", runtime_family="rollout")
            runtime.paths.ensure()

            start = runtime.handle_request(
                {
                    "request_id": "rollout-start-recovery-assets",
                    "method": "start_session",
                    "payload": payload,
                }
            )
            self.assertTrue(start["success"])
            session_id = start["payload"]["session_id"]
            runtime.handle_request(
                {
                    "request_id": "rollout-activate-recovery-assets",
                    "session_id": session_id,
                    "method": "activate_rollout_policy",
                    "payload": rollout_activate_payload(),
                }
            )

            recovered = make_runtime(
                root, worker_id="worker-rollout", runtime_family="rollout"
            )
            recovered.paths.ensure()
            recovered.recover_persisted_rollout_state()

            inspect = recovered.handle_request(
                {
                    "request_id": "rollout-inspect-recovery-assets",
                    "session_id": session_id,
                    "method": "inspect_rollout_runtime",
                    "payload": {"trainer_kind": "rollout"},
                }
            )
            self.assertEqual(
                inspect["payload"]["asset_inventory"]["manifest_identity"],
                "manifest-rollout-recovery",
            )
            self.assertEqual(
                inspect["payload"]["execution_surface"]["asset_validation"][
                    "manifest_identity"
                ],
                "manifest-rollout-recovery",
            )


if __name__ == "__main__":
    unittest.main()
