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
      "model_version_id": "model-v1",
      "adapter_version_id": "adapter-v1",
      "dataset_shard_ids": ["dataset-1"],
      "replay_trace_ids": [],
      "required_roles": ["learner", "checkpoint_store"],
      "max_steps": 1000,
      "target_global_batch_size": 128,
      "target_micro_batch_size": 4,
      "gradient_accumulation_steps": 32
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
