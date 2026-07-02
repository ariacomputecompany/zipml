from __future__ import annotations

import json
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


if __name__ == "__main__":
    unittest.main()
