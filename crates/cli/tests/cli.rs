#![recursion_limit = "256"]

use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use assert_cmd::Command;
use cli::{
    launch_training_assignment, reconcile_training_assignment_runtime,
    shutdown_training_assignment_runtime, TrainingAssignmentLaunchConfig,
    TrainingAssignmentLaunchReport,
};
use control_plane::ControlPlane;
use predicates::prelude::*;
use serde_json::json;
use shared::{
    AdapterVersion, BackendContractDescriptor, ConnectivityPath, CreateNetworkRequest,
    DatasetShard, DeviceCapabilities, ExecutionIslandClass, ExecutionPlan, ExecutionProtocolClass,
    ExecutionProviderInfo, ExecutionProviderKind, ExternalTrainerBackend, MemoryModel,
    ModelVersion, NetworkConnectivity, PersistedWorkSessionRecord, ProviderCompatibilityClass,
    RegisterDeviceRequest, RoleAssignment, RoleGroup, RoleKind, RolePermissionPolicyRecord,
    RuntimeFamily, RuntimeMode, RuntimeOwnershipMode, SchedulerEventRecord, Tier,
    TrainerWorkerMetricsRecord, TrainerWorkerTerminalState, TrainerWorkerTerminalStatus,
    TransportCapabilityTier, TransportPolicy, WorkAssignmentRecord, WorkClaimMode, WorkLeaseRecord,
    WorkSchedulingPolicy, WorkSegment, WorkerHeartbeat, WorkerTrustRecord, WorkloadKind,
};
use tempfile::TempDir;
use worker::{
    read_persisted_worker_logs, read_persisted_worker_runtime_status, RuntimeHome,
    TrainingAssignmentBootstrap, TrainingAssignmentLaunchOutcome, WorkerRuntimeHost,
};

fn bin() -> Command {
    Command::cargo_bin("zipml").expect("zipml binary")
}

fn uv_available() -> bool {
    std::process::Command::new("sh")
        .arg("-c")
        .arg("command -v uv >/dev/null 2>&1")
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn write_json(temp: &TempDir, name: &str, value: serde_json::Value) -> PathBuf {
    let path = temp.path().join(name);
    fs::write(&path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    path
}

#[test]
fn pytorch_runtime_reports_vendored_source_contract() {
    let temp = TempDir::new().unwrap();
    fs::create_dir_all(temp.path().join("vendor")).unwrap();
    fs::create_dir_all(temp.path().join("pytorch").join("torch")).unwrap();
    fs::write(
        temp.path().join("pytorch").join("ZIPML_VENDOR_REVISION"),
        "rev-test\n",
    )
    .unwrap();
    fs::write(
        temp.path().join("vendor").join("pytorch-vendor.json"),
        serde_json::to_vec_pretty(&json!({
            "schemaVersion": "zipml.vendor.pytorch.v0",
            "name": "pytorch",
            "source": "https://github.com/pytorch/pytorch.git",
            "tag": "v0.0.0-test",
            "revision": "rev-test",
            "sourceRoot": "./pytorch",
            "runtimePolicy": {"importBuiltSourceOnly": true}
        }))
        .unwrap(),
    )
    .unwrap();

    bin()
        .args([
            "--format",
            "json",
            "pytorch",
            "runtime",
            "--repo-root",
            temp.path().to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "\"source_revision\": \"rev-test\"",
        ))
        .stdout(predicate::str::contains(
            "\"manifest_revision\": \"rev-test\"",
        ));
}

fn sample_capabilities() -> DeviceCapabilities {
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Mps);
    DeviceCapabilities {
        tier: Tier::Tier3,
        cpu_cores: 10,
        ram_mb: 32_768,
        gpu_present: true,
        gpu_vram_mb: Some(24_576),
        os: "macos".to_string(),
        arch: "arm64".to_string(),
        execution_providers: vec![ExecutionProviderInfo {
            kind: ExecutionProviderKind::Mps,
            available: true,
            reason: None,
            contract: contract.clone(),
        }],
        default_execution_provider: ExecutionProviderKind::Mps,
        provider_contracts: vec![contract.clone()],
        default_provider_contract_hash: contract.contract_hash,
        memory_model: MemoryModel::UnifiedMemory,
    }
}

fn authorize_submitter(
    control_plane: &ControlPlane,
    network_id: &str,
    device_id: &str,
    roles: &[RoleKind],
    workloads: &[WorkloadKind],
) {
    let role_labels = roles
        .iter()
        .map(|role| {
            serde_json::to_value(role)
                .expect("serialize role")
                .as_str()
                .expect("role label")
                .to_string()
        })
        .collect::<Vec<_>>();
    let workload_labels = workloads
        .iter()
        .map(|workload| {
            serde_json::to_value(workload)
                .expect("serialize workload")
                .as_str()
                .expect("workload label")
                .to_string()
        })
        .collect::<Vec<_>>();

    control_plane
        .upsert_worker_trust(WorkerTrustRecord {
            device_id: device_id.to_string(),
            network_id: network_id.to_string(),
            pool_id: Some("pool-a".to_string()),
            trust_tier: "privileged".to_string(),
            attestation_mode: "signed_heartbeat".to_string(),
            allow_public_peering: false,
            allow_untrusted_artifact_write: false,
            allowed_roles: role_labels.clone(),
            allowed_workloads: workload_labels.clone(),
            verified_at: "2026-07-01T00:07:30Z".to_string(),
            expires_at: None,
        })
        .expect("upsert worker trust");

    for (index, role) in role_labels.iter().enumerate() {
        control_plane
            .upsert_role_permission_policy(RolePermissionPolicyRecord {
                rule_id: format!("rule-{device_id}-{index}"),
                network_id: network_id.to_string(),
                role: role.clone(),
                allowed_capabilities: vec!["claim_role".to_string()],
                required_trust_tier: "standard".to_string(),
                allowed_workloads: workload_labels.clone(),
                allow_cross_pool_claims: false,
                updated_at: "2026-07-01T00:07:35Z".to_string(),
            })
            .expect("upsert role permission");
    }
}

fn seed_live_control_plane(temp: &TempDir, session_error: Option<&str>) -> PathBuf {
    let db = temp.path().join("control-plane.sqlite");
    let control_plane = ControlPlane::open(&db).expect("open control plane");

    control_plane
        .create_network(CreateNetworkRequest {
            network_id: "net-1".to_string(),
            name: "prod".to_string(),
            owner_user_id: "owner-1".to_string(),
            connectivity: NetworkConnectivity {
                preferred_path: ConnectivityPath::Direct,
                attachments: Vec::new(),
            },
            scheduling_policy: WorkSchedulingPolicy::default(),
            transport_policy: TransportPolicy::default(),
        })
        .expect("create network");

    control_plane
        .publish_model_version(ModelVersion {
            model_version_id: "model-v1".to_string(),
            model_family: "llama".to_string(),
            base_model: "llama-3".to_string(),
            revision: "r1".to_string(),
            tokenizer_revision: "tok-r1".to_string(),
            parameter_count: 8_000_000_000,
            precision: "bf16".to_string(),
            sequence_length: 8192,
            tags: vec!["policy".to_string()],
            created_at: "2026-07-01T00:00:00Z".to_string(),
        })
        .expect("publish model");

    control_plane
        .publish_adapter_version(AdapterVersion {
            adapter_version_id: "adapter-v1".to_string(),
            model_version_id: "model-v1".to_string(),
            adapter_kind: "lora".to_string(),
            rank: 16,
            alpha: 32,
            target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
            parameter_count: 8_388_608,
            created_at: "2026-07-01T00:05:00Z".to_string(),
        })
        .expect("publish adapter");

    control_plane
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            name: "worker-1".to_string(),
            peer_id: "peer-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");

    authorize_submitter(
        &control_plane,
        "net-1",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
    );

    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 4_096,
            size_bytes: 65_536,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");

    control_plane
        .submit_job(shared::SubmitWorkRequest {
            request_id: "job-1".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::FitFirst,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        })
        .expect("submit job");

    control_plane
        .upsert_work_session(PersistedWorkSessionRecord {
            session_id: "session-1".to_string(),
            job_id: "job-1".to_string(),
            network_id: "net-1".to_string(),
            model_version_id: "model-v1".to_string(),
            status: "ready".to_string(),
            active_segment_id: Some("segment-1".to_string()),
            state_owner_device_id: "device-1".to_string(),
            state_transfer_policy: "checkpoint_handoff".to_string(),
            state_sequence_position: Some(3),
            last_error: session_error.map(ToString::to_string),
            updated_at: "2026-07-01T00:08:00Z".to_string(),
        })
        .expect("upsert work session");

    control_plane
        .record_scheduler_event(SchedulerEventRecord {
            event_id: 0,
            network_id: "net-1".to_string(),
            job_id: Some("job-1".to_string()),
            session_id: Some("session-1".to_string()),
            event_kind: "scheduler.work_blocked".to_string(),
            detail: Some("waiting on checkpoint handoff".to_string()),
            created_at: "2026-07-01T00:09:00Z".to_string(),
        })
        .expect("record scheduler event");

    db
}

fn seed_live_worker_runtime(temp: &TempDir) -> (PathBuf, String, String) {
    let home = RuntimeHome::new(temp.path().join("zipml-home"));
    let mut host = WorkerRuntimeHost::new(
        "net-worker",
        home.clone(),
        shared::SampleTransportConfig::default(),
        shared::DrainCoordinatorConfig::default(),
    )
    .expect("worker host");
    let node_id = host.node_identity().node_id.clone();

    host.launch_worker(shared::WorkerProcessSpec {
        worker_id: "worker-live".to_string(),
        network_id: "net-worker".to_string(),
        device_id: "device-live".to_string(),
        role: RoleKind::Actor,
        workload_kind: WorkloadKind::RlRollout,
        command: vec![
            "/bin/sh".to_string(),
            "-c".to_string(),
            "echo live-worker-log".to_string(),
        ],
        env: Vec::new(),
        cwd: None,
        trainer_launch: None,
        heartbeat_ttl_ms: 5_000,
        restart_policy: shared::RestartPolicy {
            max_restarts: 0,
            restart_backoff_ms: 0,
            restart_on_clean_exit: false,
        },
        capacity_units: 2,
    })
    .expect("launch worker");
    host.enqueue_sample(shared::SampleEnvelope {
        sample_id: "sample-live".to_string(),
        session_id: "session-live".to_string(),
        payload_bytes: 64,
    })
    .expect("enqueue sample");
    wait_for_worker_log(
        &home,
        &node_id,
        "net-worker",
        "worker-live",
        "live-worker-log",
    );
    host.persist_status().expect("persist status");
    let persisted = read_persisted_worker_runtime_status(&home, &node_id, "net-worker")
        .expect("read persisted status");
    assert_eq!(persisted.workers.len(), 1);
    (home.root().to_path_buf(), node_id, "net-worker".to_string())
}

fn seed_live_training_assignment_control_plane(temp: &TempDir) -> PathBuf {
    let db = temp.path().join("training-control-plane.sqlite");
    let control_plane = ControlPlane::open(&db).expect("open control plane");

    control_plane
        .create_network(CreateNetworkRequest {
            network_id: "net-1".to_string(),
            name: "prod".to_string(),
            owner_user_id: "owner-1".to_string(),
            connectivity: NetworkConnectivity {
                preferred_path: ConnectivityPath::Direct,
                attachments: Vec::new(),
            },
            scheduling_policy: WorkSchedulingPolicy::default(),
            transport_policy: TransportPolicy::default(),
        })
        .expect("create network");

    control_plane
        .publish_model_version(ModelVersion {
            model_version_id: "model-v1".to_string(),
            model_family: "qwen".to_string(),
            base_model: "qwen-2.5".to_string(),
            revision: "r1".to_string(),
            tokenizer_revision: "tok-r1".to_string(),
            parameter_count: 3_000_000_000,
            precision: "bf16".to_string(),
            sequence_length: 8192,
            tags: vec!["policy".to_string()],
            created_at: "2026-07-01T00:00:00Z".to_string(),
        })
        .expect("publish model");

    control_plane
        .publish_adapter_version(AdapterVersion {
            adapter_version_id: "adapter-v1".to_string(),
            model_version_id: "model-v1".to_string(),
            adapter_kind: "lora".to_string(),
            rank: 16,
            alpha: 32,
            target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
            parameter_count: 8_388_608,
            created_at: "2026-07-01T00:05:00Z".to_string(),
        })
        .expect("publish adapter");

    control_plane
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            name: "worker-1".to_string(),
            peer_id: "peer-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");

    authorize_submitter(
        &control_plane,
        "net-1",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
    );

    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 4_096,
            size_bytes: 65_536,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");

    control_plane
        .submit_job(shared::SubmitWorkRequest {
            request_id: "job-1".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::ThroughputFirst,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::PytorchWorker,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        })
        .expect("submit job");

    control_plane
        .upsert_work_session(PersistedWorkSessionRecord {
            session_id: "session-1".to_string(),
            job_id: "job-1".to_string(),
            network_id: "net-1".to_string(),
            model_version_id: "model-v1".to_string(),
            status: "ready".to_string(),
            active_segment_id: Some("segment-1".to_string()),
            state_owner_device_id: "device-1".to_string(),
            state_transfer_policy: "checkpoint_handoff".to_string(),
            state_sequence_position: Some(3),
            last_error: None,
            updated_at: "2026-07-01T00:08:00Z".to_string(),
        })
        .expect("upsert work session");

    let execution_plan = ExecutionPlan {
        plan_id: "plan-1".to_string(),
        runtime_mode: RuntimeMode::ThroughputFirst,
        role_groups: vec![RoleGroup {
            group_id: "group-1".to_string(),
            execution_island_id: "island-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            model_family: "qwen".to_string(),
            compatibility_class: ProviderCompatibilityClass::MpsFastPath,
            backend_contract_hash: Some("contract-hash-1".to_string()),
            fast_path_eligible: true,
            protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
            island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
            transport_tier: TransportCapabilityTier::DirectPreferred,
            total_capacity_units: 4,
            members: Vec::new(),
            peer_punch_plans: Vec::new(),
        }],
        auxiliary_groups: Vec::new(),
        segments: vec![WorkSegment {
            segment_id: "segment-1".to_string(),
            session_id: "session-1".to_string(),
            role_group_id: "group-1".to_string(),
            execution_island_id: "island-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            model_version_id: "model-v1".to_string(),
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            participant_device_ids: vec!["device-1".to_string()],
        }],
        initial_segment_id: "segment-1".to_string(),
    };
    let role_assignment = RoleAssignment {
        assignment_id: "assignment-1".to_string(),
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        role: RoleKind::Learner,
        execution_plan: execution_plan.clone(),
        active_segment: execution_plan.segments[0].clone(),
    };

    control_plane
        .upsert_work_assignment(
            WorkAssignmentRecord {
                assignment_id: "assignment-1".to_string(),
                job_id: "job-1".to_string(),
                session_id: "session-1".to_string(),
                network_id: "net-1".to_string(),
                device_id: "device-1".to_string(),
                segment_id: "segment-1".to_string(),
                workload_kind: WorkloadKind::AdapterSft,
                role: RoleKind::Learner,
                claim_mode: WorkClaimMode::Learner,
                status: "leased".to_string(),
                created_at: "2026-07-01T00:08:30Z".to_string(),
                assigned_at: "2026-07-01T00:08:30Z".to_string(),
                lease_expires_at: Some("2026-07-01T00:13:30Z".to_string()),
            },
            role_assignment,
        )
        .expect("upsert work assignment");

    control_plane
        .upsert_work_lease(WorkLeaseRecord {
            lease_id: "lease-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            segment_id: "segment-1".to_string(),
            network_id: "net-1".to_string(),
            device_id: "device-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            status: "leased".to_string(),
            lease_target_worker_count: Some(1),
            lease_target_batch_size: Some(4),
            lease_expires_at: Some("2026-07-01T00:13:30Z".to_string()),
            updated_at: "2026-07-01T00:08:35Z".to_string(),
        })
        .expect("upsert work lease");

    db
}

fn wait_for_worker_log(
    home: &RuntimeHome,
    node_id: &str,
    network_id: &str,
    worker_id: &str,
    needle: &str,
) {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let logs = read_persisted_worker_logs(home, node_id, network_id, worker_id, 0, 256)
            .expect("read persisted worker logs");
        if logs.log.chunk.contains(needle) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for worker log chunk to contain {needle}"
        );
        thread::sleep(Duration::from_millis(10));
    }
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
        "compatibility_class": "mps_fast_path",
        "backend_contract_hash": "contract-hash-1",
        "fast_path_eligible": true,
        "island_class": "provider_homogeneous_fast_pod",
        "transport_tier": "direct_preferred",
        "member_count": 1,
        "members": [],
        "rollout_engine": {
          "engine_id": "actor-engine-1",
          "backend": "zipml-rollout-test-fixture",
          "backend_version": "0.1.0",
          "model_sync": {
            "source_kind": "weight_refit",
            "publication_id": "policy-pub-1",
            "refit_id": "refit-1",
            "policy_sequence": 3,
            "method": "from_distributed",
            "target_weight_version_label": "policy-v3",
            "active_weight_version_label": "policy-v3",
            "phase": "active",
            "requested_at": "2026-07-01T00:00:00Z",
            "started_at": "2026-07-01T00:00:01Z",
            "completed_at": "2026-07-01T00:00:02Z",
            "propagation_lag_ms": 42
          },
          "determinism_mode": "deterministic",
          "paused_request_count": 2,
          "resumed_request_count": 5,
          "active_batch_count": 1,
          "pending_prompt_count": 3,
          "draining": false,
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
          "backend": "zipml-rollout-test-fixture",
          "backend_version": "0.1.0",
          "model_sync": {
            "source_kind": "weight_refit",
            "publication_id": "policy-pub-1",
            "refit_id": "refit-1",
            "policy_sequence": 3,
            "method": "from_distributed",
            "target_weight_version_label": "policy-v3",
            "active_weight_version_label": "policy-v3",
            "phase": "active",
            "requested_at": "2026-07-01T00:00:00Z",
            "started_at": "2026-07-01T00:00:01Z",
            "completed_at": "2026-07-01T00:00:02Z",
            "propagation_lag_ms": 42
          },
          "determinism_mode": "deterministic",
          "paused_request_count": 2,
          "resumed_request_count": 5,
          "active_batch_count": 1,
          "pending_prompt_count": 3,
          "draining": false,
          "memory_regions": [{
            "region": "weights",
            "resident": true,
            "bytes_reserved": 4096
          }]
        }
      }
    })
}

fn fixture_worker_runtime() -> serde_json::Value {
    json!({
      "success": true,
      "network_id": "net-1",
      "node": {
        "node_id": "node-1",
        "install_id": "install-1",
        "machine_name": "worker-host",
        "runtime_home": "/tmp/.zipml",
        "created_at": "2026-07-02T00:00:00Z"
      },
      "workers": [{
        "worker_id": "worker-1",
        "node_id": "node-1",
        "network_id": "net-1",
        "device_id": "device-1",
        "runtime_generation": "runtime-1",
        "runtime_version": "0.1.0",
        "trainer_protocol": "zipml_trainer_worker_v1",
        "role": "learner",
        "workload_kind": "rl_learn",
        "status": "running",
        "pid": 4242,
        "restart_epoch": 2,
        "restart_count": 1,
        "capacity_units": 4,
        "last_started_at": "2026-07-02T00:00:01Z",
        "last_heartbeat_at": "2026-07-02T00:00:05Z",
        "log_path": "/tmp/worker-1.log",
        "state_path": "/tmp/worker-1.json"
      }],
      "transport": {
        "queued_items": 3,
        "queued_bytes": 2048,
        "inflight_items": 1,
        "dropped_items": 0,
        "backpressure_ratio": 0.25
      },
      "learner_drain": {
        "kind": "continue",
        "paused_worker_ids": []
      },
      "observed_at": "2026-07-02T00:00:06Z"
    })
}

fn fixture_worker_logs() -> serde_json::Value {
    json!({
      "success": true,
      "node_id": "node-1",
      "worker": {
        "worker_id": "worker-1",
        "node_id": "node-1",
        "network_id": "net-1",
        "device_id": "device-1",
        "runtime_generation": "runtime-1",
        "runtime_version": "0.1.0",
        "trainer_protocol": "zipml_trainer_worker_v1",
        "role": "actor",
        "workload_kind": "rl_rollout",
        "status": "restarting",
        "pid": 99,
        "restart_epoch": 3,
        "restart_count": 2,
        "capacity_units": 2,
        "last_started_at": "2026-07-02T00:00:03Z",
        "last_error": "heartbeat_timeout",
        "log_path": "/tmp/worker-1.log",
        "state_path": "/tmp/worker-1.json"
      },
      "log": {
        "worker_id": "worker-1",
        "next_offset": 17,
        "chunk": "worker restarted"
      },
      "observed_at": "2026-07-02T00:00:07Z"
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
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/release_gate_runs.json"
    ))
    .expect("deserialize verification runs fixture")
}

fn fixture_rollout_worker_health(mode: &str, synthetic: bool) -> serde_json::Value {
    json!({
      "worker_id": "worker-rollout-1",
      "backend": "pytorch_worker",
      "runtime_family": "rollout",
      "framework": "pytorch",
      "runtime_manager": "uv",
      "protocol": "zipml_trainer_worker_v1",
      "runtime_generation": "runtime-gen-1",
      "worker_version": "0.1.0",
      "status": "ready",
      "torch_version": "2.6.0",
      "cuda_available": true,
      "capabilities": {
        "supported_runtime_families": ["rollout"],
        "supported_worker_kinds": ["rollout"],
        "supported_execution_targets": ["cpu", "cuda"],
        "supported_precisions": ["float32", "bfloat16"],
        "supported_dtypes": ["float32", "bfloat16"],
        "supported_model_families": ["decoder_only_transformer_v1"],
        "supports_generation": true,
        "supports_training": false,
        "supports_hot_refit": true,
        "supports_checkpoint_import": false,
        "supports_checkpoint_export": false,
        "max_tested_context_length": 64,
        "process_model": "separate_supervised_process"
      },
      "execution": {
        "mode": mode,
        "synthetic": synthetic,
        "device_kind": "cuda",
        "device_id": "actor-1",
        "precision": "bf16",
        "model_sync": {
          "source_kind": "policy_activation",
          "publication_id": "pub-42",
          "policy_sequence": 42,
          "target_weight_version_label": "weights-42",
          "active_weight_version_label": "weights-42",
          "phase": "active",
          "requested_at": "2026-07-01T00:00:00Z",
          "started_at": "2026-07-01T00:00:01Z",
          "completed_at": "2026-07-01T00:00:02Z"
        },
        "failure_mode": null,
        "asset_validation": {
          "validated": true,
          "manifest_identity": "manifest-rollout-v1",
          "failure_mode": null
        }
      },
      "rollout_runtime": {
        "binding": {
          "binding_id": "binding-actor-1",
          "tokenizer_id": "tok-1",
          "runtime_family": "pytorch-rollout"
        },
        "execution_surface": {
          "mode": mode,
          "synthetic": synthetic,
          "device_kind": "cuda",
          "device_id": "actor-1",
          "precision": "bf16",
          "model_sync": {
            "source_kind": "policy_activation",
            "publication_id": "pub-42",
            "policy_sequence": 42,
            "target_weight_version_label": "weights-42",
            "active_weight_version_label": "weights-42",
            "phase": "active",
            "requested_at": "2026-07-01T00:00:00Z",
            "started_at": "2026-07-01T00:00:01Z",
            "completed_at": "2026-07-01T00:00:02Z"
          },
          "failure_mode": null,
          "asset_validation": {
            "validated": true,
            "manifest_identity": "manifest-rollout-v1",
            "failure_mode": null
          }
        },
        "memory_regions": [{
          "region": "weights",
          "resident": true,
          "bytes_reserved": 4096
        }]
      }
    })
}

fn fixture_rollout_live_gate_runs() -> serde_json::Value {
    let scenarios = [
        ("environment-vector-fanout", 18, 1_200u32, Some(25u32)),
        ("rollout-throughput", 18, 700u32, Some(35u32)),
        ("agent-tool-loop", 41, 4u32, None),
        ("transport-class-governance", 12, 400u32, None),
    ];
    let mut items = Vec::new();
    for (scenario_id, seed, rollout_items_per_second, soak_minutes) in scenarios {
        let trace_path = format!("artifacts/fozzy/{scenario_id}.trace.fozzy");
        let metrics = if let Some(soak_duration_minutes) = soak_minutes {
            json!({
              "rollout_items_per_second": rollout_items_per_second,
              "recovery_time_ms": 1000,
              "soak_duration_minutes": soak_duration_minutes,
              "restart_events": 0,
              "failed_runs": 0
            })
        } else {
            json!({
              "rollout_items_per_second": rollout_items_per_second,
              "recovery_time_ms": 1000
            })
        };
        for (suffix, runner_kind, trace_record_path) in [
            ("doctor", "fozzy_doctor", None),
            ("test", "fozzy_test", None),
            ("run", "fozzy_run", Some(trace_path.clone())),
            ("verify", "fozzy_trace_verify", None),
            ("replay", "fozzy_replay", None),
            ("ci", "fozzy_ci", None),
        ] {
            items.push(json!({
              "run_id": format!("{scenario_id}-{suffix}"),
              "scenario_id": scenario_id,
              "workload_kind": "rl_rollout",
              "runner_kind": runner_kind,
              "status": "passing",
              "deterministic_seed": seed,
              "provider_shape": "mixed_provider",
              "host_backed": true,
              "trace_record_path": trace_record_path,
              "metrics": metrics.clone(),
              "started_at": "2026-07-02T00:00:00Z",
              "completed_at": "2026-07-02T00:01:00Z"
            }));
        }
    }
    json!({ "items": items })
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
        .stdout(predicate::str::contains("model_sync_phase=Active"));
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
        .stdout(predicate::str::contains("weight_label=policy-v3"));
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
fn inspect_events_reads_live_control_plane_history() {
    let temp = TempDir::new().unwrap();
    let db = seed_live_control_plane(&temp, None);

    bin()
        .args(["inspect", "events", "--db"])
        .arg(db)
        .args([
            "--network-id",
            "net-1",
            "--limit",
            "1",
            "--job-id",
            "job-1",
            "--event-kind",
            "job_submitted",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("events: 1"))
        .stdout(predicate::str::contains("kind=job_submitted"));
}

#[test]
fn inspect_scheduler_reads_live_control_plane_status() {
    let temp = TempDir::new().unwrap();
    let db = seed_live_control_plane(&temp, None);

    bin()
        .args(["inspect", "scheduler", "--db"])
        .arg(db)
        .args(["--network-id", "net-1"])
        .assert()
        .success()
        .stdout(predicate::str::contains("scheduler: network=net-1"))
        .stdout(predicate::str::contains("jobs=1"));
}

#[test]
fn inspect_job_renders_live_job_debug_surface() {
    let temp = TempDir::new().unwrap();
    let db = seed_live_control_plane(&temp, None);

    bin()
        .args(["inspect", "job", "--db"])
        .arg(db)
        .args(["--job-id", "job-1"])
        .assert()
        .success()
        .stdout(predicate::str::contains("job_debug: job-1"))
        .stdout(predicate::str::contains("scheduler_metrics:"))
        .stdout(predicate::str::contains("job_telemetry:"));
}

#[test]
fn status_worker_runtime_renders_operator_surface() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "worker-runtime.json", fixture_worker_runtime());

    bin()
        .args(["status", "worker-runtime"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains("worker_runtime: network=net-1"))
        .stdout(predicate::str::contains("install=install-1"))
        .stdout(predicate::str::contains("learner_drain: kind=Continue"))
        .stdout(predicate::str::contains("worker=worker-1 role=Learner"))
        .stdout(predicate::str::contains(
            "generation=runtime-1 version=0.1.0",
        ));
}

#[test]
fn inspect_worker_logs_renders_streamed_chunk() {
    let temp = TempDir::new().unwrap();
    let path = write_json(&temp, "worker-logs.json", fixture_worker_logs());

    bin()
        .args(["inspect", "worker-logs"])
        .arg(path)
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "worker_log: node=node-1 worker=worker-1",
        ))
        .stdout(predicate::str::contains("worker restarted"));
}

#[test]
fn status_worker_runtime_reads_live_home_snapshot() {
    let temp = TempDir::new().unwrap();
    let (home, node_id, network_id) = seed_live_worker_runtime(&temp);

    bin()
        .args(["status", "worker-runtime", "--home"])
        .arg(home)
        .args(["--node-id", &node_id, "--network-id", &network_id])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "worker_runtime: network=net-worker",
        ))
        .stdout(predicate::str::contains("worker=worker-live role=Actor"));
}

#[test]
fn inspect_worker_logs_reads_live_home_snapshot() {
    let temp = TempDir::new().unwrap();
    let (home, node_id, network_id) = seed_live_worker_runtime(&temp);

    bin()
        .args(["inspect", "worker-logs", "--home"])
        .arg(home)
        .args([
            "--node-id",
            &node_id,
            "--network-id",
            &network_id,
            "--worker-id",
            "worker-live",
            "--max-bytes",
            "256",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("worker_log: node="))
        .stdout(predicate::str::contains("live-worker-log"));
}

#[test]
fn doctor_live_exits_non_zero_when_session_reports_error() {
    let temp = TempDir::new().unwrap();
    let db = seed_live_control_plane(&temp, Some("checkpoint handoff stuck"));

    bin()
        .args(["doctor", "--db"])
        .arg(db)
        .args(["--network-id", "net-1"])
        .assert()
        .code(2)
        .stdout(predicate::str::contains("doctor: ready=false"))
        .stdout(predicate::str::contains(
            "session session-1 reports last_error=checkpoint handoff stuck",
        ));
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
        .stdout(predicate::str::contains("verification_runs: 24"))
        .stdout(predicate::str::contains("scenario=adapter-sft-resume"))
        .stdout(predicate::str::contains(
            "scenario=worker-supervisor-runtime",
        ))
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
        ))
        .stdout(predicate::str::contains("\"gate\": \"soak_readiness\""));
}

#[test]
fn release_gate_blocks_when_worker_supervisor_runs_are_missing() {
    let temp = TempDir::new().unwrap();
    let mut fixture = fixture_verification_runs();
    let items = fixture["items"].as_array_mut().expect("verification items");
    items.retain(|item| item["scenario_id"] != "worker-supervisor-runtime");
    let path = write_json(&temp, "verification-runs-missing-worker.json", fixture);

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
        .stdout(predicate::str::contains("\"status\": \"blocked\""))
        .stdout(predicate::str::contains("worker-supervisor-runtime"));
}

#[test]
fn rollout_live_gate_blocks_synthetic_execution_backend() {
    let temp = TempDir::new().unwrap();
    let runs_path = write_json(&temp, "verification-runs.json", fixture_verification_runs());
    let health_path = write_json(
        &temp,
        "rollout-health.json",
        fixture_rollout_worker_health("test_fixture", true),
    );

    bin()
        .args([
            "--format",
            "json",
            "verify",
            "rollout-live-gate",
            "--health",
        ])
        .arg(health_path)
        .arg(runs_path)
        .assert()
        .success()
        .stdout(predicate::str::contains("\"ready\": false"))
        .stdout(predicate::str::contains("synthetic execution backend"))
        .stdout(predicate::str::contains("execution mode must be live"));
}

#[test]
fn rollout_live_gate_passes_when_runtime_and_verification_are_ready() {
    let temp = TempDir::new().unwrap();
    let runs_path = write_json(
        &temp,
        "verification-runs.json",
        fixture_rollout_live_gate_runs(),
    );
    let health_path = write_json(
        &temp,
        "rollout-health.json",
        fixture_rollout_worker_health("live", false),
    );

    bin()
        .args([
            "--format",
            "json",
            "verify",
            "rollout-live-gate",
            "--health",
        ])
        .arg(health_path)
        .arg(runs_path)
        .assert()
        .success()
        .stdout(predicate::str::contains("\"ready\": true"))
        .stdout(predicate::str::contains("\"status\": \"passing\""));
}

#[test]
fn launch_training_assignment_reconstructs_bundle_launches_worker_and_persists_running_state() {
    if !uv_available() {
        return;
    }
    let temp = TempDir::new().unwrap();
    let db = seed_live_training_assignment_control_plane(&temp);
    let control_plane = ControlPlane::open(&db).expect("open control plane");
    let home = RuntimeHome::new(temp.path().join("zipml-home"));
    let mut host = WorkerRuntimeHost::new(
        "net-1",
        home.clone(),
        shared::SampleTransportConfig::default(),
        shared::DrainCoordinatorConfig::default(),
    )
    .expect("worker host");

    let report: TrainingAssignmentLaunchReport = launch_training_assignment(
        &control_plane,
        &mut host,
        TrainingAssignmentLaunchConfig {
            assignment_id: "assignment-1".to_string(),
            lease_id: "lease-1".to_string(),
            worker_id: "trainer-1".to_string(),
            project_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            artifact_root: None,
            python_module: "torch_worker".to_string(),
            python_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python")),
            poll_interval_ms: 250,
            heartbeat_ttl_ms: 5_000,
            restart_policy: shared::RestartPolicy {
                max_restarts: 1,
                restart_backoff_ms: 100,
                restart_on_clean_exit: false,
            },
            capacity_units: 4,
            frozen_lockfile: true,
        },
    )
    .expect("launch training assignment");

    assert_eq!(report.job_id, "job-1");
    assert_eq!(report.session_id, "session-1");
    let node_id = host.node_identity().node_id.clone();
    let status = control_plane.job_status("job-1").expect("job status");
    assert_eq!(status.status, "running");
    assert_eq!(
        status.session.as_ref().expect("session status").status,
        "running"
    );
    assert_eq!(status.error, None);

    match report.outcome {
        TrainingAssignmentLaunchOutcome::ExternalWorker {
            bootstrap_path,
            record,
        } => {
            assert_eq!(record.worker_id, "trainer-1");
            let bootstrap: TrainingAssignmentBootstrap =
                home.read_json(&bootstrap_path).expect("read bootstrap");
            assert_eq!(bootstrap.worker_id, "trainer-1");
            assert_eq!(bootstrap.job.job_id, "job-1");
            assert_eq!(bootstrap.lease.lease_id, "lease-1");

            let persisted =
                read_persisted_worker_runtime_status(&home, &node_id, "net-1").expect("status");
            assert!(persisted
                .workers
                .iter()
                .any(|worker| worker.worker_id == "trainer-1"));
            let spec_path = home.worker_spec_path(&node_id, "trainer-1");
            assert!(spec_path.exists(), "expected persisted worker spec");
        }
        TrainingAssignmentLaunchOutcome::InProcessNative { .. } => {
            panic!("expected pytorch worker launch")
        }
    }
}

#[test]
fn reconcile_training_assignment_runtime_persists_heartbeat_progress_and_completion() {
    if !uv_available() {
        return;
    }
    let temp = TempDir::new().unwrap();
    let db = seed_live_training_assignment_control_plane(&temp);
    let control_plane = ControlPlane::open(&db).expect("open control plane");
    let home = RuntimeHome::new(temp.path().join("zipml-home"));
    let mut host = WorkerRuntimeHost::new(
        "net-1",
        home.clone(),
        shared::SampleTransportConfig::default(),
        shared::DrainCoordinatorConfig::default(),
    )
    .expect("worker host");
    let report = launch_training_assignment(
        &control_plane,
        &mut host,
        TrainingAssignmentLaunchConfig {
            assignment_id: "assignment-1".to_string(),
            lease_id: "lease-1".to_string(),
            worker_id: "trainer-1".to_string(),
            project_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            artifact_root: None,
            python_module: "torch_worker".to_string(),
            python_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python")),
            poll_interval_ms: 250,
            heartbeat_ttl_ms: 5_000,
            restart_policy: shared::RestartPolicy {
                max_restarts: 1,
                restart_backoff_ms: 100,
                restart_on_clean_exit: false,
            },
            capacity_units: 4,
            frozen_lockfile: true,
        },
    )
    .expect("launch training assignment");
    let node_id = host.node_identity().node_id.clone();

    home.write_json(
        &home.worker_heartbeat_path(&node_id, "trainer-1"),
        &WorkerHeartbeat {
            observed_at: "2026-07-02T15:00:00Z".to_string(),
            runtime_generation: host.runtime_generation().to_string(),
            queue_depth: 0,
            inflight_samples: 1,
            drained: false,
        },
    )
    .expect("write heartbeat");
    home.write_json(
        &home.worker_metrics_path(&node_id, "trainer-1"),
        &TrainerWorkerMetricsRecord {
            session_id: "session-1".to_string(),
            published_at: "2026-07-02T15:00:02Z".to_string(),
            metrics: json!({
                "processed_items": 64,
                "execution_time_ms": 3200,
                "output": "learner warm"
            }),
        },
    )
    .expect("write metrics");
    home.write_json(
        &home.worker_terminal_state_path(&node_id, "trainer-1"),
        &TrainerWorkerTerminalState {
            status: TrainerWorkerTerminalStatus::Completed,
            observed_at: "2026-07-02T15:00:03Z".to_string(),
            session_id: Some("session-1".to_string()),
            message: Some("trainer completed".to_string()),
            error: None,
        },
    )
    .expect("write terminal state");

    let reconcile = reconcile_training_assignment_runtime(
        &control_plane,
        &mut host,
        "assignment-1",
        "lease-1",
        "trainer-1",
    )
    .expect("reconcile runtime");

    assert_eq!(reconcile.assignment_id, "assignment-1");
    assert_eq!(reconcile.lease_id, "lease-1");
    assert_eq!(reconcile.worker_id, "trainer-1");
    assert!(matches!(
        reconcile.terminal_state.as_ref().map(|value| value.status),
        Some(TrainerWorkerTerminalStatus::Completed)
    ));

    let status = control_plane
        .job_status(&report.job_id)
        .expect("job status");
    assert_eq!(status.status, "completed");
    assert_eq!(status.processed_items, 64);
    assert_eq!(status.execution_time_ms, 3200);
    assert_eq!(status.output.as_deref(), Some("trainer completed"));
    assert_eq!(
        status.session.as_ref().expect("session status").status,
        "completed"
    );

    let bundle = control_plane
        .training_assignment_bundle("assignment-1", "lease-1")
        .expect("bundle");
    assert_eq!(bundle.lease.session.status, "completed");
    let events = control_plane.event_history("net-1").expect("event history");
    assert!(events.iter().any(|event| {
        event.event_kind == "training_assignment_runtime_completed"
            && event.detail.contains("trainer completed")
    }));
}

#[test]
fn shutdown_training_assignment_runtime_completes_via_rpc_and_reconcile() {
    if !uv_available() {
        return;
    }
    let temp = TempDir::new().unwrap();
    let db = seed_live_training_assignment_control_plane(&temp);
    let control_plane = ControlPlane::open(&db).expect("open control plane");
    let home = RuntimeHome::new(temp.path().join("zipml-home"));
    let mut host = WorkerRuntimeHost::new(
        "net-1",
        home,
        shared::SampleTransportConfig::default(),
        shared::DrainCoordinatorConfig::default(),
    )
    .expect("worker host");

    let report = launch_training_assignment(
        &control_plane,
        &mut host,
        TrainingAssignmentLaunchConfig {
            assignment_id: "assignment-1".to_string(),
            lease_id: "lease-1".to_string(),
            worker_id: "trainer-1".to_string(),
            project_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            artifact_root: None,
            python_module: "torch_worker".to_string(),
            python_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python")),
            poll_interval_ms: 20,
            heartbeat_ttl_ms: 5_000,
            restart_policy: shared::RestartPolicy {
                max_restarts: 1,
                restart_backoff_ms: 100,
                restart_on_clean_exit: false,
            },
            capacity_units: 4,
            frozen_lockfile: false,
        },
    )
    .expect("launch training assignment");

    let shutdown = shutdown_training_assignment_runtime(
        &control_plane,
        &mut host,
        "assignment-1",
        "lease-1",
        "trainer-1",
        Duration::from_secs(5),
    )
    .expect("shutdown training assignment");

    assert_eq!(shutdown.assignment_id, "assignment-1");
    assert_eq!(shutdown.lease_id, "lease-1");
    assert_eq!(shutdown.worker_id, "trainer-1");
    assert!(matches!(
        shutdown
            .reconcile
            .terminal_state
            .as_ref()
            .map(|value| value.status),
        Some(TrainerWorkerTerminalStatus::Completed)
    ));

    let status = control_plane
        .job_status(&report.job_id)
        .expect("job status");
    assert_eq!(status.status, "completed");
    assert_eq!(
        status.session.as_ref().expect("session status").status,
        "completed"
    );
    assert!(status.execution_time_ms > 0);
    assert!(status.output.is_some());
}
