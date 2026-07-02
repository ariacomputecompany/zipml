from __future__ import annotations

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path

from zipml_torch_worker.worker import TrainerWorkerRuntime, WorkerPaths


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
        checkpoints_dir=control_dir / "checkpoints",
    )


class TrainerWorkerRuntimeTests(unittest.TestCase):
    def test_start_session_checkpoint_and_metrics_are_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = TrainerWorkerRuntime(
                worker_id="worker-a",
                runtime_family="sft",
                protocol="zipml_trainer_worker_v1",
                paths=make_paths(root),
            )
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
                    "request_id": "req-2",
                    "session_id": "session-1",
                    "method": "finish_optimizer_step",
                    "payload": {"steps": 2},
                }
            )
            self.assertEqual(response["payload"]["optimizer_step"], 2)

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
            runtime = TrainerWorkerRuntime(
                worker_id="worker-b",
                runtime_family="preference",
                protocol="zipml_trainer_worker_v1",
                paths=make_paths(root),
            )
            runtime.paths.ensure()
            request_path = runtime.paths.requests_dir / "req-1.json"
            request_path.write_text(
                json.dumps(
                    {
                        "request_id": "req-1",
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

    def test_preference_session_runs_window_and_writes_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = TrainerWorkerRuntime(
                worker_id="worker-pref",
                runtime_family="preference",
                protocol="zipml_trainer_worker_v1",
                paths=make_paths(root),
            )
            runtime.paths.ensure()

            start = runtime.handle_request(
                {
                    "request_id": "pref-start",
                    "method": "start_session",
                    "payload": {
                        "trainer_kind": "preference",
                        "artifact_root": str(root / "artifacts"),
                        "request": {
                            "seed": {
                                "job": {
                                    "job_id": "job-pref-1",
                                    "model_version_id": "model-v1",
                                },
                                "contract": {
                                    "method": "dpo",
                                    "version_binding": {"binding_id": "bind-1"},
                                },
                            }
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
                                        "chosen_logprob_micros": 2200000,
                                        "rejected_logprob_micros": 1700000,
                                        "reference_chosen_logprob_micros": 2050000,
                                        "reference_rejected_logprob_micros": 1820000,
                                        "chosen_token_count": 32,
                                        "rejected_token_count": 28,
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
                (root / "artifacts" / "checkpoints" / "pref-ckpt-1" / "state.json").exists()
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
                            "mean_loss_micros": 10,
                            "mean_reward_margin_micros": 2,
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

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_sft_session_runs_micro_batch_and_writes_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = TrainerWorkerRuntime(
                worker_id="worker-sft",
                runtime_family="sft",
                protocol="zipml_trainer_worker_v1",
                paths=make_paths(root),
            )
            runtime.paths.ensure()
            dataset_path = root / "samples.jsonl"
            dataset_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {"prompt": "user hi", "response": "assistant hello"}
                        ),
                        json.dumps(
                            {"prompt": "user hi", "response": "assistant hello"}
                        ),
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
                                    "adapter_version_id": "adapter-v1",
                                },
                                "update_mode": "adapter",
                            }
                        },
                        "assets": {
                            "tokenizer": {
                                "vocab": [
                                    "<pad>",
                                    "<bos>",
                                    "<eos>",
                                    "<unk>",
                                    "user",
                                    "hi",
                                    "assistant",
                                    "hello",
                                ],
                                "pad_token_id": 0,
                                "bos_token_id": 1,
                                "eos_token_id": 2,
                                "unk_token_id": 3,
                            },
                            "model": {
                                "model_version_id": "model-v1",
                                "tokenizer_revision": "tok-r1",
                                "sequence_length": 32,
                                "base_weights": [[0.0] * 8 for _ in range(8)],
                            },
                            "adapter": {
                                "adapter_version_id": "adapter-v1",
                                "rank": 2,
                                "alpha": 8.0,
                            },
                        },
                        "config": {
                            "learning_rate": 0.05,
                            "weight_decay": 0.0,
                            "max_grad_norm": 1.0,
                            "warmup_steps": 1,
                            "precision": "bf16",
                            "artifact_root": str(root / "artifacts"),
                        },
                    },
                }
            )
            self.assertTrue(start_response["success"])
            session_id = start_response["payload"]["session_id"]

            micro_batch = runtime.handle_request(
                {
                    "request_id": "req-batch",
                    "session_id": session_id,
                    "method": "run_micro_batch",
                    "payload": {
                        "trainer_kind": "sft",
                        "slice": {
                            "window_id": "window-1",
                            "dataset_shard_id": "dataset-a",
                            "storage_uri": str(dataset_path),
                            "start_sample": 0,
                            "sample_count": 2,
                            "micro_batch_index": 0,
                            "gradient_accumulation_step": 1,
                            "optimizer_step": 1,
                        },
                    },
                }
            )
            self.assertEqual(micro_batch["payload"]["samples_processed"], 2)

            finish = runtime.handle_request(
                {
                    "request_id": "req-finish",
                    "session_id": session_id,
                    "method": "finish_optimizer_step",
                    "payload": {
                        "trainer_kind": "sft",
                        "window_id": "window-1",
                        "optimizer_step": 1,
                    },
                }
            )
            self.assertEqual(finish["payload"]["optimizer_step_completed"], 1)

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
            self.assertTrue((root / "artifacts" / "checkpoints" / "ckpt-1" / "state.json").exists())


if __name__ == "__main__":
    unittest.main()
