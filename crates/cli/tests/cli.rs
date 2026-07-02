use std::fs;
use std::path::PathBuf;

use assert_cmd::Command;
use predicates::prelude::*;
use serde_json::json;
use tempfile::TempDir;

fn bin() -> Command {
    Command::cargo_bin("zipml").expect("zipml binary")
}

fn write_json(temp: &TempDir, name: &str, value: serde_json::Value) -> PathBuf {
    let path = temp.path().join(name);
    fs::write(&path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    path
}

fn fixture_topology() -> serde_json::Value {
    json!({
      "workers": [{
        "device_id": "device-1",
        "peer_id": "peer-1",
        "position": 0,
        "status": "ready",
        "contributed_memory": 17179869184u64,
        "shard": {
          "artifact_family": "model",
          "shard_key": "layers-0-7",
          "estimated_memory": 8589934592u64
        },
        "shard_worker_position": 0,
        "shard_total_workers": 2,
        "left_neighbor": "device-2",
        "right_neighbor": "device-2",
        "supported_roles": ["actor", "reference_model"]
      }],
      "topology_stable": true,
      "peer_punch_plans": []
    })
}

fn fixture_scheduler() -> serde_json::Value {
    json!({
      "success": true,
      "network_id": "net-1",
      "jobs": [{
        "job_id": "job-1",
        "model_version_id": "model-v1",
        "workload_kind": "rl_rollout",
        "status": "running",
        "active_segment_id": "segment-1",
        "processed_items": 128,
        "updated_at": "2026-07-01T00:00:00Z"
      }],
      "metrics": {
        "work_queue_depth": 4,
        "runnable_work_items": 3,
        "blocked_work_items": 1,
        "leased_work_items": 1,
        "active_work_items": 2,
        "blocked_on_dataset_items": 0,
        "blocked_on_transfer_items": 1,
        "items_with_batch_telemetry": 1,
        "peak_batch_size": 16,
        "peak_active_work_items": 2,
        "deferred_work_items": 0,
        "state_residency_slice_count": 2,
        "remote_state_residency_slice_count": 0,
        "pinned_state_residency_slice_count": 2,
        "evictable_state_residency_slice_count": 0,
        "state_cached_items": 32,
        "state_payload_bytes": 2048,
        "state_transfer_count": 1,
        "active_state_transfer_count": 0,
        "state_transfer_bytes_total": 4096,
        "state_transfer_bytes_transferred": 4096,
        "checkpoint_fallback_transfer_count": 0,
        "checkpoint_fallback_rate": 0.0,
        "checkpoint_handoff_transfer_count": 0,
        "live_state_handoff_transfer_count": 1,
        "recent_recovery_event_count": 0,
        "recent_recovery_failure_count": 0,
        "recent_recovery_sample_count": 0,
        "recent_degraded_session_count": 0
      },
      "readiness": {
        "ready": true,
        "blockers": [],
        "thresholds": {
          "max_checkpoint_fallback_rate": 0.05,
          "max_recent_recovery_failures": 0,
          "max_peak_recovery_latency_ms": 5000,
          "min_peak_batch_size": 8
        }
      },
      "work_queue": [{
        "session_id": "session-1",
        "job_id": "job-1",
        "network_id": "net-1",
        "segment_id": "segment-1",
        "role_group_id": "group-1",
        "status": "ready",
        "updated_at": "2026-07-01T00:00:00Z"
      }],
      "role_groups": [{
        "group_id": "group-1",
        "session_id": "session-1",
        "job_id": "job-1",
        "network_id": "net-1",
        "model_version_id": "model-v1",
        "workload_kind": "rl_rollout",
        "role": "actor",
        "execution_island_id": "island-1",
        "compatibility_class": "metal_fast_path",
        "backend_contract_hash": "contract-hash-1",
        "fast_path_eligible": true,
        "island_class": "provider_homogeneous_fast_pod",
        "transport_tier": "direct_preferred",
        "member_count": 1,
        "members": [],
        "rollout_engine": {
          "engine_id": "actor-engine-1",
          "backend": "zipml-native-rollout",
          "backend_version": "0.1.0",
          "active_weight_version_label": "policy-v3",
          "determinism_mode": "deterministic",
          "paused_request_count": 2,
          "resumed_request_count": 5,
          "refit_in_progress": true,
          "refit_method": "from_distributed",
          "refit_propagation_lag_ms": 42,
          "memory_regions": [{
            "region": "weights",
            "resident": true,
            "bytes_reserved": 4096
          }]
        }
      }],
      "state_residency": [],
      "recovery_events": [],
      "scheduler_events": [],
      "observability_manifest_version": 1
    })
}

fn fixture_job_status() -> serde_json::Value {
    json!({
      "success": true,
      "observability_manifest_version": 1,
      "job_id": "job-1",
      "network_id": "net-1",
      "workload_kind": "rl_rollout",
      "model_version_id": "model-v1",
      "status": "running",
      "processed_items": 128,
      "execution_time_ms": 6400,
      "active_segment_id": "segment-1",
      "error": null,
      "assignments": [],
      "session": {
        "session_id": "session-1",
        "status": "ready",
        "active_segment_id": "segment-1",
        "state_owner_device_id": "device-1",
        "state_transfer_policy": "checkpoint_handoff",
        "state_sequence_position": 32,
        "updated_at": "2026-07-01T00:00:00Z",
        "state_checkpoint_device_id": "device-1",
        "state_checkpoint_created_at": "2026-07-01T00:00:00Z",
        "replicas": [],
        "recent_batches": [],
        "rollout_engine": {
          "engine_id": "actor-engine-1",
          "backend": "zipml-native-rollout",
          "backend_version": "0.1.0",
          "active_weight_version_label": "policy-v3",
          "determinism_mode": "deterministic",
          "paused_request_count": 2,
          "resumed_request_count": 5,
          "refit_in_progress": true,
          "refit_method": "from_distributed",
          "refit_propagation_lag_ms": 42,
          "memory_regions": [{
            "region": "weights",
            "resident": true,
            "bytes_reserved": 4096
          }]
        }
      }
    })
}

fn fixture_doctor_bad() -> serde_json::Value {
    json!({
      "topology": fixture_topology(),
      "scheduler": {
        "success": true,
        "network_id": "net-1",
        "jobs": [],
        "metrics": {
          "work_queue_depth": 1,
          "runnable_work_items": 0,
          "blocked_work_items": 1,
          "leased_work_items": 0,
          "active_work_items": 0,
          "blocked_on_dataset_items": 1,
          "blocked_on_transfer_items": 0,
          "items_with_batch_telemetry": 0,
          "deferred_work_items": 0,
          "state_residency_slice_count": 0,
          "remote_state_residency_slice_count": 0,
          "pinned_state_residency_slice_count": 0,
          "evictable_state_residency_slice_count": 0,
          "state_cached_items": 0,
          "state_payload_bytes": 0,
          "state_transfer_count": 0,
          "active_state_transfer_count": 0,
          "state_transfer_bytes_total": 0,
          "state_transfer_bytes_transferred": 0,
          "checkpoint_fallback_transfer_count": 0,
          "checkpoint_fallback_rate": 0.0,
          "checkpoint_handoff_transfer_count": 0,
          "live_state_handoff_transfer_count": 0,
          "recent_recovery_event_count": 0,
          "recent_recovery_failure_count": 1,
          "recent_recovery_sample_count": 0,
          "recent_degraded_session_count": 0
        },
        "readiness": {
          "ready": false,
          "blockers": ["waiting_for_dataset"],
          "thresholds": {
            "max_checkpoint_fallback_rate": 0.05,
            "max_recent_recovery_failures": 0,
            "max_peak_recovery_latency_ms": 5000,
            "min_peak_batch_size": 8
          }
        },
        "work_queue": [],
        "role_groups": [],
        "state_residency": [],
        "recovery_events": [],
        "scheduler_events": [],
        "observability_manifest_version": 1
      }
    })
}

fn fixture_submit() -> serde_json::Value {
    json!({
      "request_id": "req-1",
      "device_id": "device-1",
      "network_id": "net-1",
      "workload_kind": "adapter_sft",
      "runtime_family": "sft",
      "runtime_mode": "fit_first",
      "ownership_mode": "embedded_trainer_backend",
      "trainer_backend": "trl",
      "model_version_id": "model-v1",
      "adapter_version_id": "adapter-v1",
      "dataset_shard_ids": ["dataset-1"],
      "replay_trace_ids": [],
      "required_roles": ["learner", "checkpoint_store"]
    })
}

fn fixture_verification_runs() -> serde_json::Value {
    json!({
      "items": [
        {
          "run_id": "adapter-doctor",
          "scenario_id": "adapter-sft-resume",
          "workload_kind": "adapter_sft",
          "runner_kind": "fozzy_doctor",
          "status": "passing",
          "deterministic_seed": 18,
          "provider_shape": "mixed_capacity",
          "host_backed": false,
          "started_at": "2026-07-01T01:00:00Z",
          "completed_at": "2026-07-01T01:01:00Z"
        },
        {
          "run_id": "adapter-test",
          "scenario_id": "adapter-sft-resume",
          "workload_kind": "adapter_sft",
          "runner_kind": "fozzy_test",
          "status": "passing",
          "deterministic_seed": 18,
          "provider_shape": "mixed_capacity",
          "host_backed": false,
          "metrics": {
            "recovery_success_count": 1,
            "recovery_attempt_count": 1
          },
          "started_at": "2026-07-01T01:02:00Z",
          "completed_at": "2026-07-01T01:03:00Z"
        },
        {
          "run_id": "adapter-run",
          "scenario_id": "adapter-sft-resume",
          "workload_kind": "adapter_sft",
          "runner_kind": "fozzy_run",
          "status": "passing",
          "deterministic_seed": 18,
          "provider_shape": "mixed_capacity",
          "host_backed": true,
          "trace_record_path": "artifacts/fozzy/adapter-sft-resume.trace.fozzy",
          "metrics": {
            "learner_steps_per_hour": 4096,
            "recovery_time_ms": 30000,
            "recovery_success_count": 1,
            "recovery_attempt_count": 1
          },
          "started_at": "2026-07-01T01:04:00Z",
          "completed_at": "2026-07-01T01:05:00Z"
        },
        {
          "run_id": "adapter-verify",
          "scenario_id": "adapter-sft-resume",
          "workload_kind": "adapter_sft",
          "runner_kind": "fozzy_trace_verify",
          "status": "passing",
          "deterministic_seed": 18,
          "provider_shape": "mixed_capacity",
          "host_backed": true,
          "trace_record_path": "artifacts/fozzy/adapter-sft-resume.trace.fozzy",
          "started_at": "2026-07-01T01:06:00Z",
          "completed_at": "2026-07-01T01:07:00Z"
        },
        {
          "run_id": "adapter-replay",
          "scenario_id": "adapter-sft-resume",
          "workload_kind": "adapter_sft",
          "runner_kind": "fozzy_replay",
          "status": "passing",
          "deterministic_seed": 18,
          "provider_shape": "mixed_capacity",
          "host_backed": true,
          "trace_record_path": "artifacts/fozzy/adapter-sft-resume.trace.fozzy",
          "started_at": "2026-07-01T01:08:00Z",
          "completed_at": "2026-07-01T01:09:00Z"
        },
        {
          "run_id": "adapter-ci",
          "scenario_id": "adapter-sft-resume",
          "workload_kind": "adapter_sft",
          "runner_kind": "fozzy_ci",
          "status": "passing",
          "deterministic_seed": 18,
          "provider_shape": "mixed_capacity",
          "host_backed": true,
          "trace_record_path": "artifacts/fozzy/adapter-sft-resume.trace.fozzy",
          "started_at": "2026-07-01T01:10:00Z",
          "completed_at": "2026-07-01T01:11:00Z"
        }
      ]
    })
}

fn fixture_event_history() -> serde_json::Value {
    json!({
      "items": [
        {
          "event_id": 1,
          "network_id": "net-1",
          "event_kind": "network_created",
          "detail": "network admitted to durable control plane",
          "created_at": "2026-07-01T00:00:00Z"
        },
        {
          "event_id": 2,
          "network_id": "net-1",
          "job_id": "req-1",
          "device_id": "device-1",
          "event_kind": "job_submitted",
          "detail": "job admitted and queued for planning",
          "created_at": "2026-07-01T00:01:00Z"
        }
      ]
    })
}

fn fixture_job_debug() -> serde_json::Value {
    json!({
      "success": true,
      "observability_manifest_version": 1,
      "job_id": "req-1",
      "network_id": "net-1",
      "model_version_id": "model-v1",
      "workload_kind": "adapter_sft",
      "status": "queued",
      "active_segment_id": "segment-1",
      "processed_items": 12,
      "updated_at": "2026-07-01T00:02:00Z",
      "metrics": {
        "work_queue_depth": 4,
        "runnable_work_items": 2,
        "blocked_work_items": 1,
        "leased_work_items": 1,
        "active_work_items": 1,
        "blocked_on_dataset_items": 0,
        "blocked_on_transfer_items": 1,
        "items_with_batch_telemetry": 1,
        "peak_batch_size": 8,
        "peak_active_work_items": 1,
        "deferred_work_items": 0,
        "state_residency_slice_count": 0,
        "remote_state_residency_slice_count": 0,
        "pinned_state_residency_slice_count": 0,
        "evictable_state_residency_slice_count": 0,
        "state_cached_items": 0,
        "state_payload_bytes": 0,
        "state_transfer_count": 0,
        "active_state_transfer_count": 0,
        "state_transfer_bytes_total": 0,
        "state_transfer_bytes_transferred": 0,
        "checkpoint_fallback_transfer_count": 0,
        "checkpoint_fallback_rate": 0.0,
        "checkpoint_handoff_transfer_count": 0,
        "live_state_handoff_transfer_count": 0,
        "recent_recovery_event_count": 0,
        "recent_recovery_failure_count": 0,
        "recent_recovery_sample_count": 0,
        "recent_degraded_session_count": 0
      },
      "readiness": {
        "ready": false,
        "blockers": ["waiting_for_transfer"],
        "thresholds": {
          "max_checkpoint_fallback_rate": 0.05,
          "max_recent_recovery_failures": 1,
          "max_peak_recovery_latency_ms": 30000,
          "min_peak_batch_size": 1
        }
      },
      "work_queue": [{
        "session_id": "session-1",
        "job_id": "req-1",
        "network_id": "net-1",
        "segment_id": "segment-1",
        "role_group_id": "group-1",
        "status": "blocked",
        "blocked_reason": "waiting_for_transfer",
        "updated_at": "2026-07-01T00:02:00Z"
      }],
      "role_groups": [{
        "group_id": "group-1",
        "session_id": "session-1",
        "job_id": "req-1",
        "network_id": "net-1",
        "model_version_id": "model-v1",
        "workload_kind": "adapter_sft",
        "role": "learner",
        "execution_island_id": "island-1",
        "compatibility_class": "metal_fast_path",
        "backend_contract_hash": "hash-1",
        "fast_path_eligible": true,
        "island_class": "provider_homogeneous_fast_pod",
        "transport_tier": "direct_preferred",
        "member_count": 1,
        "members": [],
        "workload": {
          "queued_work_items": 1,
          "runnable_work_items": 0,
          "blocked_work_items": 1,
          "leased_work_items": 0,
          "active_work_items": 0,
          "peak_batch_size": 8,
          "peak_active_work_items": 1,
          "deferred_work_items": 0
        },
        "provider_telemetry": {
          "network_id": "net-1",
          "provider": "metal",
          "compatibility_class": "metal_fast_path",
          "rejection_count": 0,
          "low_vram_rejection_count": 0,
          "runtime_bind_failure_count": 0,
          "updated_at": "2026-07-01T00:02:00Z"
        }
      }],
      "state_residency": [],
      "recovery_events": [],
      "scheduler_events": [{
        "event_id": 9,
        "network_id": "net-1",
        "job_id": "req-1",
        "session_id": "session-1",
        "device_id": "device-1",
        "segment_id": "segment-1",
        "group_id": "group-1",
        "event_kind": "scheduler.work_blocked",
        "queue_status": "blocked",
        "detail": "waiting on checkpoint handoff",
        "created_at": "2026-07-01T00:02:00Z"
      }],
      "job_telemetry": {
        "job_id": "req-1",
        "network_id": "net-1",
        "workload_kind": "adapter_sft",
        "version_skew_count": 0,
        "replay_lag_items": 0,
        "checkpoint_backlog_count": 2,
        "recovery_inflight_count": 0,
        "scheduler_blocked_count": 1,
        "planner_replan_count": 0,
        "tokens_per_second": null,
        "updated_at": "2026-07-01T00:02:00Z"
      },
      "provider_telemetry": [],
      "observability_events": [{
        "event_name": "scheduler.work_blocked",
        "severity": "warn",
        "category": "scheduler",
        "observed_at": "2026-07-01T00:02:00Z",
        "network_id": "net-1",
        "job_id": "req-1",
        "session_id": "session-1",
        "fields": [{"key": "blocked_reason", "value": "waiting_for_transfer"}]
      }]
    })
}

#[test]
fn device_topology_renders_text() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "topology.json", fixture_topology());

    bin()
        .args(["device", "topology"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("topology_stable=true"))
        .stdout(predicate::str::contains("device-1"));
}

#[test]
fn scheduler_status_renders_json() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "scheduler.json", fixture_scheduler());

    bin()
        .args(["--format", "json", "status", "scheduler"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("\"network_id\": \"net-1\""))
        .stdout(predicate::str::contains("\"ready\": true"));
}

#[test]
fn scheduler_status_renders_rollout_group_summary_in_text() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "scheduler.json", fixture_scheduler());

    bin()
        .args(["status", "scheduler"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("role_group=group-1"))
        .stdout(predicate::str::contains("engine=actor-engine-1"))
        .stdout(predicate::str::contains("refit_in_progress=true"));
}

#[test]
fn job_status_renders_rollout_engine_summary_in_text() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "job-status.json", fixture_job_status());

    bin()
        .args(["job", "status"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("session=session-1"))
        .stdout(predicate::str::contains("rollout_engine=actor-engine-1"))
        .stdout(predicate::str::contains("weights=policy-v3"));
}

#[test]
fn doctor_exits_non_zero_when_not_ready() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "doctor.json", fixture_doctor_bad());

    bin()
        .arg("doctor")
        .arg(path)
        .assert()
        .code(2)
        .stdout(predicate::str::contains("doctor: ready=false"))
        .stdout(predicate::str::contains(
            "scheduler blocker: waiting_for_dataset",
        ));
}

#[test]
fn submit_job_requires_confirm() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "submit.json", fixture_submit());

    bin()
        .args(["--format", "json", "mutate", "submit-job"])
        .arg(path)
        .assert()
        .failure()
        .stderr(predicate::str::contains("requires --confirm"));
}

#[test]
fn submit_job_emits_confirmed_payload() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "submit.json", fixture_submit());

    bin()
        .args(["--format", "json", "mutate", "submit-job", "--confirm"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "\"workload_kind\": \"adapter_sft\"",
        ))
        .stdout(predicate::str::contains("\"required_roles\": ["));
}

#[test]
fn inspect_manifest_renders_runbooks() {
    bin()
        .args(["inspect", "manifest"])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "observability_manifest: schema_version=1",
        ))
        .stdout(predicate::str::contains("runbook=Scheduler Stall Runbook"))
        .stdout(predicate::str::contains("surface=job_status"));
}

#[test]
fn inspect_events_reads_control_plane_history() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "events.json", fixture_event_history());

    bin()
        .args(["inspect", "events"])
        .arg(path)
        .args(["--limit", "1", "--job-id", "req-1"])
        .assert()
        .success()
        .stdout(predicate::str::contains("events: 1"))
        .stdout(predicate::str::contains("kind=job_submitted"));
}

#[test]
fn inspect_job_renders_live_job_debug_surface() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "job-debug.json", fixture_job_debug());

    bin()
        .args(["inspect", "job"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("job_debug: req-1"))
        .stdout(predicate::str::contains("scheduler_metrics:"))
        .stdout(predicate::str::contains("job_telemetry:"));
}

#[test]
fn verify_runs_renders_metrics_in_text() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "verification-runs.json", fixture_verification_runs());

    bin()
        .args(["verify", "runs"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("verification_runs: 6"))
        .stdout(predicate::str::contains("scenario=adapter-sft-resume"))
        .stdout(predicate::str::contains("runner=FozzyRun"));
}

#[test]
fn release_gate_report_renders_passing_json() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "verification-runs.json", fixture_verification_runs());

    bin()
        .args([
            "--format",
            "json",
            "verify",
            "release-gate",
            "--workload",
            "adapter-sft",
        ])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("\"status\": \"passing\""))
        .stdout(predicate::str::contains(
            "\"gate\": \"trace_capture_and_replay\"",
        ))
        .stdout(predicate::str::contains(
            "\"gate\": \"performance_readiness\"",
        ));
}
