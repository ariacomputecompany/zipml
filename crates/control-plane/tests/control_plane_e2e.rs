use control_plane::{
    ArtifactRegistration, CheckpointCustodyRecord, CheckpointRegistration, ControlPlane, ErrorCode,
    VersionPublicationKind, VersionPublicationRecord,
};
use rusqlite::Connection;
use shared::{
    AdapterVersion, ArtifactAccessPolicyRecord, ArtifactChecksum, ArtifactChunkRecord,
    ArtifactCleanupRecord, ArtifactFormat, ArtifactKind, ArtifactLineageRecord,
    ArtifactManifestRecord, ArtifactTier, ArtifactTierLocationRecord, ArtifactTransferDirection,
    ArtifactTransferSessionRecord, AuthorizationRequest, AuthorizationStatus,
    BackendContractDescriptor, CheckpointPromotionEvaluationBundle, CheckpointPublicationRecord,
    ConnectivityPath, ConnectivityStatus, CreateNetworkRequest, DataCursorKind, DataLeaseState,
    DataRequeueReason, DatasetProgressCursorRecord, DatasetShard, DatasetShardLeaseRecord,
    DeviceCapabilities, DeviceConnectivityState, DirectCandidateScope, DirectCandidateSource,
    DirectCandidateTransport, DirectPeerCandidate, EvaluationResult, ExecutionPlan,
    ExecutionProviderInfo, ExecutionProviderKind, ExternalTrainerBackend, GateStatus,
    HeartbeatRequest, IntegrityAlgorithm, MemoryModel, ModelSyncPhase, ModelSyncSourceKind,
    ModelSyncStatus, ModelVersion, NetworkConnectivity, PeerConnectivityPolicyRecord,
    PersistedCheckpointRecord, PersistedRolloutEngineStatusRecord, PersistedWorkSessionRecord,
    ProviderCompatibilityClass, RecoveryEventRecord, RecoveryFailureKind, RecoveryRoleState,
    RegisterDeviceRequest, ReplayDedupRecordRow, ReplayDedupScope, ReplayIntegrityStatus,
    ReplayTrace, ReplayTraceIndexRecord, ReplayTraceIngestionRecord, ReplayTraceState,
    RestoreOperationRecord, RestoreTargetKind, RetentionClass, RetentionPolicyRecord,
    RoleAssignment, RoleKind, RolePermissionPolicyRecord, RolloutDeterminismMode,
    RolloutEngineMemoryRegionStatus, RolloutMemoryRegion, RolloutWeightRefitMethod, RuntimeFamily,
    RuntimeMode, RuntimeOwnershipMode, SchedulerEventRecord, SensitiveActionKind,
    SubmitWorkRequest, Tier, TransportCapabilityTier, TransportPolicy, VerificationMetricSnapshot,
    VerificationProviderShape, VerificationRunSummary, VerificationRunnerKind,
    WorkAssignmentRecord, WorkClaimMode, WorkLeaseRecord, WorkSchedulingPolicy, WorkSegment,
    WorkerTrustRecord, WorkloadKind,
};
use tempfile::tempdir;

fn sample_capabilities() -> DeviceCapabilities {
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Mps);
    DeviceCapabilities {
        tier: Tier::Tier3,
        cpu_cores: 10,
        ram_mb: 32768,
        gpu_present: true,
        gpu_vram_mb: Some(24576),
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

fn sample_checkpoint_promotion_bundle(
    checkpoint_id: &str,
    job_id: &str,
    model_version_id: &str,
    adapter_version_id: Option<&str>,
    workload_kind: WorkloadKind,
) -> CheckpointPromotionEvaluationBundle {
    CheckpointPromotionEvaluationBundle {
        checkpoint_id: checkpoint_id.to_string(),
        workload_kind,
        benchmark_results: vec![EvaluationResult {
            evaluation_result_id: format!("eval-{checkpoint_id}"),
            job_id: job_id.to_string(),
            model_version_id: model_version_id.to_string(),
            adapter_version_id: adapter_version_id.map(ToString::to_string),
            benchmark: "coding_trust".to_string(),
            split: "validation".to_string(),
            metric_name: "pass_rate_micros".to_string(),
            metric_value_micros: 930_000,
            sample_count: 128,
            created_at: "2026-07-03T00:00:00Z".to_string(),
        }],
        verification_runs: vec![VerificationRunSummary {
            run_id: format!("run-{checkpoint_id}"),
            scenario_id: "agent-tool-loop".to_string(),
            workload_kind: WorkloadKind::RlRollout,
            runner: VerificationRunnerKind::FozzyRun,
            status: GateStatus::Passing,
            deterministic_seed: 41,
            provider_shape: VerificationProviderShape::MixedProvider,
            host_backed: true,
            trace_record_path: Some("artifacts/fozzy/agent-tool-loop.trace.fozzy".to_string()),
            metrics: VerificationMetricSnapshot {
                schema_break_count: Some(0),
                wrong_tool_count: Some(0),
                false_finish_count: Some(0),
                recovery_success_count: Some(1),
                recovery_attempt_count: Some(1),
                ..VerificationMetricSnapshot::default()
            },
            observed_at: "2026-07-03T00:00:00Z".to_string(),
        }],
        release_readiness_status: GateStatus::Passing,
    }
}

fn sample_direct_candidate() -> DirectPeerCandidate {
    DirectPeerCandidate {
        endpoint: "/ip4/127.0.0.1/udp/4100/quic-v1".to_string(),
        transport: DirectCandidateTransport::Quic,
        scope: DirectCandidateScope::Private,
        source: DirectCandidateSource::LocalListen,
        priority: 1,
        last_updated_ms: 1_720_000_000,
    }
}

fn authorize_device(
    control_plane: &ControlPlane,
    network_id: &str,
    device_id: &str,
    roles: &[RoleKind],
    workloads: &[WorkloadKind],
    capabilities: &[&str],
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
                allowed_capabilities: capabilities.iter().map(|value| value.to_string()).collect(),
                required_trust_tier: "standard".to_string(),
                allowed_workloads: workload_labels.clone(),
                allow_cross_pool_claims: false,
                updated_at: "2026-07-01T00:07:35Z".to_string(),
            })
            .expect("upsert role permission");
    }
}

fn authorize_submitter(
    control_plane: &ControlPlane,
    network_id: &str,
    device_id: &str,
    roles: &[RoleKind],
    workloads: &[WorkloadKind],
) {
    authorize_device(
        control_plane,
        network_id,
        device_id,
        roles,
        workloads,
        &["claim_role"],
    );
}

#[test]
fn engineer_two_flow_is_durable_and_queryable() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");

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
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![
                RoleKind::Learner,
                RoleKind::Actor,
                RoleKind::CheckpointStore,
            ],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");

    control_plane
        .heartbeat(
            "net-1",
            "device-1",
            HeartbeatRequest {
                connectivity_state: DeviceConnectivityState {
                    active_path: ConnectivityPath::Direct,
                    active_endpoint: Some("/ip4/127.0.0.1/tcp/4100".to_string()),
                    status: ConnectivityStatus::Connected,
                },
                listen_addrs: vec!["/ip4/127.0.0.1/tcp/4100".to_string()],
                direct_candidates: vec![sample_direct_candidate()],
            },
        )
        .expect("heartbeat");

    control_plane
        .publish_version(VersionPublicationRecord {
            publication_id: "policy-pub-1".to_string(),
            network_id: "net-1".to_string(),
            publication_kind: VersionPublicationKind::Policy,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            published_by_device_id: "device-1".to_string(),
            created_at: "2026-07-01T00:06:00Z".to_string(),
        })
        .expect("publish policy");

    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 4096,
            size_bytes: 65_536,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");

    authorize_submitter(
        &control_plane,
        "net-1",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
    );

    control_plane
        .submit_job(SubmitWorkRequest {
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
            state_sequence_position: Some(32),
            last_error: None,
            updated_at: "2026-07-01T00:08:00Z".to_string(),
        })
        .expect("upsert work session");

    control_plane
        .upsert_rollout_engine_status(PersistedRolloutEngineStatusRecord {
            engine_id: "actor-engine-1".to_string(),
            device_id: "device-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            network_id: "net-1".to_string(),
            group_id: "group-1".to_string(),
            execution_island_id: "island-1".to_string(),
            model_version_id: "model-v1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            ring_position: 0,
            assigned_capacity_units: 8,
            backend_contract_hash: Some("contract-hash-1".to_string()),
            compatibility_class: ProviderCompatibilityClass::MpsFastPath,
            fast_path_eligible: true,
            island_class: shared::ExecutionIslandClass::ProviderHomogeneousFastPod,
            transport_tier: TransportCapabilityTier::DirectPreferred,
            backend: "zipml-rollout-test-fixture".to_string(),
            backend_version: "0.1.0".to_string(),
            model_sync: Some(ModelSyncStatus {
                source_kind: ModelSyncSourceKind::WeightRefit,
                publication_id: Some("policy-pub-1".to_string()),
                refit_id: Some("refit-1".to_string()),
                policy_sequence: 3,
                method: Some(RolloutWeightRefitMethod::FromDistributed),
                target_weight_version_label: Some("policy-v3".to_string()),
                active_weight_version_label: Some("policy-v3".to_string()),
                phase: ModelSyncPhase::Active,
                requested_at: "2026-07-01T00:00:00Z".to_string(),
                started_at: Some("2026-07-01T00:00:01Z".to_string()),
                completed_at: Some("2026-07-01T00:00:02Z".to_string()),
                propagation_lag_ms: Some(42),
                last_error: None,
            }),
            bound_tokenizer_id: Some("tok-r1".to_string()),
            active_routing_artifact_id: Some("route-artifact-1".to_string()),
            determinism_mode: RolloutDeterminismMode::Deterministic,
            paused_request_count: 2,
            resumed_request_count: 5,
            active_batch_count: 3,
            pending_prompt_count: 7,
            draining: false,
            memory_regions: vec![
                RolloutEngineMemoryRegionStatus {
                    region: RolloutMemoryRegion::Weights,
                    resident: true,
                    bytes_reserved: Some(4096),
                },
                RolloutEngineMemoryRegionStatus {
                    region: RolloutMemoryRegion::KvCache,
                    resident: true,
                    bytes_reserved: Some(2048),
                },
            ],
            updated_at: "2026-07-01T00:09:00Z".to_string(),
        })
        .expect("upsert rollout engine status");

    control_plane
        .register_replay_trace(ReplayTrace {
            replay_trace_id: "trace-1".to_string(),
            job_id: "job-1".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            verifier_model_version_id: None,
            rollout_engine_id: "actor-engine-1".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: shared::RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: shared::RolloutParityMitigation::Reject,
            routing_provenance: shared::RolloutRoutingProvenance {
                routing_family: Some("moe_top2".to_string()),
                routing_artifact_id: Some("route-artifact-1".to_string()),
                router_contract_hash: Some("router-contract-hash".to_string()),
                expert_count: Some(16),
            },
            sample_count: 512,
            token_count: 65_536,
            storage_uri: "s3://zipml/replay/trace-1".to_string(),
            content_hash: "trace-hash".to_string(),
            created_at: "2026-07-01T00:10:00Z".to_string(),
        })
        .expect("register replay trace");

    control_plane
        .register_checkpoint(CheckpointRegistration {
            checkpoint: PersistedCheckpointRecord {
                checkpoint_id: "ckpt-1".to_string(),
                job_id: "job-1".to_string(),
                session_id: "session-1".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                workload_kind: WorkloadKind::AdapterSft,
                role: RoleKind::Learner,
                state_sequence_position: Some(32),
                size_bytes: 8192,
                content_hash: "ckpt-hash".to_string(),
                storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
                artifact_manifest_id: None,
                storage_tier: Some("warm".to_string()),
                checksum_algorithm: Some("sha256".to_string()),
                parallelism_layout: None,
                restore_compatibility: None,
                created_at: "2026-07-01T00:11:00Z".to_string(),
            },
            custody: CheckpointCustodyRecord {
                checkpoint_id: "ckpt-1".to_string(),
                custody_device_id: "device-1".to_string(),
                retention_class: "warm".to_string(),
                retain_until: Some("2026-08-01T00:00:00Z".to_string()),
                updated_at: "2026-07-01T00:11:00Z".to_string(),
            },
            lineage: Some(ArtifactLineageRecord {
                lineage_id: "lineage-1".to_string(),
                artifact_id: "ckpt-1".to_string(),
                artifact_kind: "checkpoint".to_string(),
                parent_artifact_id: Some("base-model".to_string()),
                source_job_id: "job-1".to_string(),
                source_kind: "adapter_sft".to_string(),
                content_hash: "ckpt-hash".to_string(),
                created_at: "2026-07-01T00:11:00Z".to_string(),
            }),
            promotion_bundle: Some(sample_checkpoint_promotion_bundle(
                "ckpt-1",
                "job-1",
                "model-v1",
                Some("adapter-v1"),
                WorkloadKind::AdapterSft,
            )),
            publications: vec![CheckpointPublicationRecord {
                publication_id: "pub-1".to_string(),
                checkpoint_id: "ckpt-1".to_string(),
                device_id: "device-1".to_string(),
                network_id: "net-1".to_string(),
                status: "published".to_string(),
                publication_uri: Some("s3://zipml/public/ckpt-1".to_string()),
                publication_tier: Some("warm".to_string()),
                created_at: "2026-07-01T00:12:00Z".to_string(),
            }],
        })
        .expect("register checkpoint");

    control_plane
        .record_scheduler_event(SchedulerEventRecord {
            event_id: 0,
            network_id: "net-1".to_string(),
            job_id: Some("job-1".to_string()),
            session_id: Some("session-1".to_string()),
            event_kind: "job_queued".to_string(),
            detail: Some("awaiting planner admission".to_string()),
            created_at: "2026-07-01T00:13:00Z".to_string(),
        })
        .expect("scheduler event");

    control_plane
        .record_recovery_event(RecoveryEventRecord {
            event_id: 0,
            network_id: "net-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            role_state: RecoveryRoleState::Healthy,
            failure_kind: RecoveryFailureKind::OperatorPaused,
            event_kind: "checkpoint_published".to_string(),
            reason: Some("steady-state checkpoint".to_string()),
            device_id: Some("device-1".to_string()),
            group_id: Some("group-1".to_string()),
            segment_id: Some("segment-1".to_string()),
            checkpoint_id: Some("ckpt-1".to_string()),
            stale_work_action: None,
            retry_attempt: Some(0),
            cooldown_until: None,
            observed_at: "2026-07-01T00:14:00Z".to_string(),
        })
        .expect("recovery event");

    assert_eq!(
        control_plane
            .pool_status("net-1")
            .expect("pool")
            .online_workers,
        1
    );
    assert_eq!(
        control_plane
            .role_status("net-1", RoleKind::Learner)
            .expect("role status")
            .registered_workers,
        1
    );
    assert_eq!(
        control_plane
            .planner_status("job-1")
            .expect("planner status")
            .planner_status,
        "pending"
    );
    assert_eq!(
        control_plane
            .recovery_status("job-1")
            .expect("recovery status")
            .recovery_state,
        shared::RecoveryState::Healthy
    );
    let job_status = control_plane.job_status("job-1").expect("job status");
    assert_eq!(job_status.status, "queued");
    assert_eq!(job_status.active_segment_id.as_deref(), Some("segment-1"));
    let session = job_status.session.expect("session status");
    let rollout_engine = session.rollout_engine.as_ref().expect("rollout engine");
    assert_eq!(session.state_owner_device_id, "device-1");
    assert_eq!(
        rollout_engine
            .model_sync
            .as_ref()
            .and_then(|status| status.active_weight_version_label.clone()),
        Some("policy-v3".to_string())
    );
    assert_eq!(rollout_engine.bound_tokenizer_id.as_deref(), Some("tok-r1"));

    let scheduler_status = control_plane
        .scheduler_status("net-1")
        .expect("scheduler status");
    assert_eq!(scheduler_status.scheduler_events.len(), 1);
    assert_eq!(scheduler_status.role_groups.len(), 1);
    assert_eq!(scheduler_status.role_groups[0].group_id, "group-1");
    assert_eq!(scheduler_status.role_groups[0].member_count, 1);
    assert_eq!(
        scheduler_status.role_groups[0]
            .rollout_engine
            .as_ref()
            .map(|engine| {
                (
                    engine.model_sync.as_ref().and_then(|status| status.method),
                    engine.active_batch_count,
                    engine.pending_prompt_count,
                    engine.active_routing_artifact_id.as_deref(),
                )
            }),
        Some((
            Some(RolloutWeightRefitMethod::FromDistributed),
            3,
            7,
            Some("route-artifact-1"),
        ))
    );
    assert_eq!(
        control_plane
            .checkpoint_lineage("job-1")
            .expect("checkpoint lineage")
            .len(),
        1
    );
    assert!(control_plane.event_history("net-1").expect("history").len() >= 5);
    assert_eq!(
        control_plane
            .replay_trace("trace-1")
            .expect("trace lookup")
            .expect("trace present")
            .token_count,
        65_536
    );
    assert_eq!(
        control_plane
            .replay_trace("trace-1")
            .expect("trace lookup")
            .expect("trace present")
            .routing_provenance,
        shared::RolloutRoutingProvenance {
            routing_family: Some("moe_top2".to_string()),
            routing_artifact_id: Some("route-artifact-1".to_string()),
            router_contract_hash: Some("router-contract-hash".to_string()),
            expert_count: Some(16),
        }
    );
}

#[test]
fn rollout_engine_status_migration_upgrades_existing_sqlite_files() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("control-plane.sqlite");
    let conn = Connection::open(&db_path).expect("open sqlite");
    conn.execute_batch(
        r#"
CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE rollout_engine_status_snapshots (
    engine_id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    execution_island_id TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    role TEXT NOT NULL,
    ring_position INTEGER NOT NULL,
    assigned_capacity_units INTEGER NOT NULL,
    backend_contract_hash TEXT,
    compatibility_class TEXT NOT NULL,
    fast_path_eligible INTEGER NOT NULL,
    island_class TEXT NOT NULL,
    transport_tier TEXT NOT NULL,
    backend TEXT NOT NULL,
    backend_version TEXT NOT NULL,
    model_sync_json TEXT,
    determinism_mode TEXT NOT NULL,
    paused_request_count INTEGER NOT NULL,
    resumed_request_count INTEGER NOT NULL,
    memory_regions_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"#,
    )
    .expect("seed legacy schema");
    for version in 1..=6_i64 {
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (?1, ?2)",
            rusqlite::params![version, "2026-07-02T00:00:00Z"],
        )
        .expect("insert migration row");
    }
    drop(conn);

    let control_plane = ControlPlane::open(&db_path).expect("migrate existing db");
    drop(control_plane);

    let conn = Connection::open(&db_path).expect("reopen sqlite");
    let mut stmt = conn
        .prepare("PRAGMA table_info(rollout_engine_status_snapshots)")
        .expect("prepare pragma");
    let rows = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .expect("query pragma")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect column names");

    assert!(rows.iter().any(|name| name == "bound_tokenizer_id"));
    assert!(rows.iter().any(|name| name == "active_routing_artifact_id"));
    assert!(rows.iter().any(|name| name == "active_batch_count"));
    assert!(rows.iter().any(|name| name == "pending_prompt_count"));
    assert!(rows.iter().any(|name| name == "draining"));

    let latest_version: i64 = conn
        .query_row("SELECT MAX(version) FROM schema_migrations", [], |row| {
            row.get(0)
        })
        .expect("latest schema migration version");
    assert_eq!(latest_version, 8);
}

#[test]
fn dataset_and_replay_lifecycle_records_round_trip() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");

    control_plane
        .create_network(CreateNetworkRequest {
            network_id: "net-data".to_string(),
            name: "data".to_string(),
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
            network_id: "net-data".to_string(),
            name: "worker-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::Actor],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");

    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 4096,
            size_bytes: 65_536,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");

    authorize_submitter(
        &control_plane,
        "net-data",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
    );

    control_plane
        .submit_job(SubmitWorkRequest {
            request_id: "job-1".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-data".to_string(),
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
            network_id: "net-data".to_string(),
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

    control_plane
        .register_replay_trace(ReplayTrace {
            replay_trace_id: "trace-1".to_string(),
            job_id: "job-1".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            verifier_model_version_id: None,
            rollout_engine_id: "actor-engine-1".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: shared::RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: shared::RolloutParityMitigation::Reject,
            routing_provenance: shared::RolloutRoutingProvenance::default(),
            sample_count: 512,
            token_count: 65_536,
            storage_uri: "s3://zipml/replay/trace-1".to_string(),
            content_hash: "trace-hash".to_string(),
            created_at: "2026-07-01T00:10:00Z".to_string(),
        })
        .expect("register replay trace");

    control_plane
        .upsert_dataset_shard_lease(DatasetShardLeaseRecord {
            lease_id: "lease-1".to_string(),
            dataset_shard_id: "dataset-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Requeued,
            lease_epoch: 2,
            cursor_id: Some("cursor-1".to_string()),
            lease_expires_at: Some("2026-07-01T00:20:00Z".to_string()),
            last_heartbeat_at: Some("2026-07-01T00:15:00Z".to_string()),
            requeue_reason: Some(DataRequeueReason::WorkerLost),
            requeue_count: 1,
            updated_at: "2026-07-01T00:15:00Z".to_string(),
        })
        .expect("upsert dataset lease");

    control_plane
        .upsert_dataset_progress_cursor(DatasetProgressCursorRecord {
            cursor_id: "cursor-1".to_string(),
            dataset_shard_id: "dataset-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            state: shared::DatasetShardState::Requeued,
            cursor_kind: DataCursorKind::SampleOffset,
            next_sample_offset: 128,
            consumed_samples: 128,
            consumed_bytes: 4096,
            completed_epochs: 0,
            last_sample_key: Some("sample-128".to_string()),
            updated_at: "2026-07-01T00:15:10Z".to_string(),
            completed_at: None,
        })
        .expect("upsert dataset cursor");

    control_plane
        .upsert_replay_trace_ingestion(ReplayTraceIngestionRecord {
            ingestion_id: "ingest-1".to_string(),
            replay_trace_id: "trace-1".to_string(),
            job_id: "job-1".to_string(),
            state: ReplayTraceState::Ready,
            integrity_status: ReplayIntegrityStatus::Verified,
            sample_count: 512,
            token_count: 65_536,
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            content_hash: "trace-hash".to_string(),
            storage_uri: "s3://zipml/replay/trace-1".to_string(),
            indexed_at: Some("2026-07-01T00:16:00Z".to_string()),
            created_at: "2026-07-01T00:15:30Z".to_string(),
            updated_at: "2026-07-01T00:16:00Z".to_string(),
        })
        .expect("upsert replay ingestion");

    control_plane
        .upsert_replay_trace_index(ReplayTraceIndexRecord {
            index_id: "index-1".to_string(),
            replay_trace_id: "trace-1".to_string(),
            job_id: "job-1".to_string(),
            state: ReplayTraceState::Ready,
            integrity_status: ReplayIntegrityStatus::Verified,
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            sample_count: 512,
            token_count: 65_536,
            content_hash: "trace-hash".to_string(),
            dedup_key: "job-1:trace-hash".to_string(),
            created_at: "2026-07-01T00:16:00Z".to_string(),
        })
        .expect("upsert replay index");

    control_plane
        .register_replay_dedup_record(ReplayDedupRecordRow {
            dedup_id: "dedup-1".to_string(),
            replay_trace_id: "trace-1".to_string(),
            scope: ReplayDedupScope::JobScoped,
            dedup_key: "job-1:trace-hash".to_string(),
            canonical_replay_trace_id: "trace-1".to_string(),
            status: "canonical".to_string(),
            created_at: "2026-07-01T00:16:00Z".to_string(),
        })
        .expect("register replay dedup");

    let leases = control_plane
        .dataset_shard_leases("dataset-1")
        .expect("load dataset leases");
    let cursors = control_plane
        .dataset_progress_cursors("dataset-1")
        .expect("load dataset cursors");
    let ingestions = control_plane
        .replay_trace_ingestions("trace-1")
        .expect("load replay ingestions");
    let indexes = control_plane
        .replay_trace_indexes("trace-1")
        .expect("load replay indexes");
    let dedup_records = control_plane
        .replay_dedup_records("trace-1")
        .expect("load replay dedup");

    assert_eq!(leases.len(), 1);
    assert_eq!(
        leases[0].requeue_reason,
        Some(DataRequeueReason::WorkerLost)
    );
    assert_eq!(cursors.len(), 1);
    assert_eq!(cursors[0].next_sample_offset, 128);
    assert_eq!(ingestions.len(), 1);
    assert_eq!(
        ingestions[0].integrity_status,
        ReplayIntegrityStatus::Verified
    );
    assert_eq!(indexes.len(), 1);
    assert_eq!(indexes[0].dedup_key, "job-1:trace-hash");
    assert_eq!(dedup_records.len(), 1);
    assert_eq!(dedup_records[0].scope, ReplayDedupScope::JobScoped);
}

#[test]
fn duplicate_delivery_and_replay_corruption_records_round_trip() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");

    control_plane
        .create_network(CreateNetworkRequest {
            network_id: "net-corrupt".to_string(),
            name: "corrupt".to_string(),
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
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-corrupt".to_string(),
            name: "worker-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::Actor],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");

    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-dup".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 4096,
            size_bytes: 65_536,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-dup".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");

    authorize_submitter(
        &control_plane,
        "net-corrupt",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::Sft],
    );

    control_plane
        .submit_job(SubmitWorkRequest {
            request_id: "job-dup".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-corrupt".to_string(),
            workload_kind: WorkloadKind::Sft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::FitFirst,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: vec!["dataset-dup".to_string()],
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        })
        .expect("submit job");

    control_plane
        .register_replay_trace(ReplayTrace {
            replay_trace_id: "trace-bad".to_string(),
            job_id: "job-dup".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            verifier_model_version_id: None,
            rollout_engine_id: "actor-engine-1".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: shared::RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: shared::RolloutParityMitigation::Reject,
            routing_provenance: shared::RolloutRoutingProvenance::default(),
            sample_count: 512,
            token_count: 65_536,
            storage_uri: "s3://zipml/replay/trace-bad".to_string(),
            content_hash: "trace-bad-hash".to_string(),
            created_at: "2026-07-01T00:10:00Z".to_string(),
        })
        .expect("register replay trace");

    control_plane
        .upsert_work_session(PersistedWorkSessionRecord {
            session_id: "session-dup".to_string(),
            job_id: "job-dup".to_string(),
            network_id: "net-corrupt".to_string(),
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

    control_plane
        .upsert_dataset_shard_lease(DatasetShardLeaseRecord {
            lease_id: "lease-dup".to_string(),
            dataset_shard_id: "dataset-dup".to_string(),
            job_id: "job-dup".to_string(),
            session_id: "session-dup".to_string(),
            assignment_id: "assignment-dup".to_string(),
            owner_device_id: "device-1".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Requeued,
            lease_epoch: 3,
            cursor_id: Some("cursor-dup".to_string()),
            lease_expires_at: Some("2026-07-01T00:20:00Z".to_string()),
            last_heartbeat_at: Some("2026-07-01T00:15:00Z".to_string()),
            requeue_reason: Some(DataRequeueReason::DuplicateDelivery),
            requeue_count: 2,
            updated_at: "2026-07-01T00:15:00Z".to_string(),
        })
        .expect("upsert duplicate-delivery lease");

    control_plane
        .upsert_dataset_progress_cursor(DatasetProgressCursorRecord {
            cursor_id: "cursor-dup".to_string(),
            dataset_shard_id: "dataset-dup".to_string(),
            job_id: "job-dup".to_string(),
            session_id: "session-dup".to_string(),
            assignment_id: "assignment-dup".to_string(),
            owner_device_id: "device-1".to_string(),
            state: shared::DatasetShardState::Requeued,
            cursor_kind: DataCursorKind::SampleOffset,
            next_sample_offset: 96,
            consumed_samples: 96,
            consumed_bytes: 3072,
            completed_epochs: 0,
            last_sample_key: Some("sample-96".to_string()),
            updated_at: "2026-07-01T00:15:10Z".to_string(),
            completed_at: None,
        })
        .expect("upsert duplicate cursor");

    control_plane
        .upsert_replay_trace_ingestion(ReplayTraceIngestionRecord {
            ingestion_id: "ingest-bad".to_string(),
            replay_trace_id: "trace-bad".to_string(),
            job_id: "job-dup".to_string(),
            state: ReplayTraceState::Quarantined,
            integrity_status: ReplayIntegrityStatus::Corrupt,
            sample_count: 512,
            token_count: 65_536,
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            content_hash: "trace-bad-hash".to_string(),
            storage_uri: "s3://zipml/replay/trace-bad".to_string(),
            indexed_at: None,
            created_at: "2026-07-01T00:15:30Z".to_string(),
            updated_at: "2026-07-01T00:16:00Z".to_string(),
        })
        .expect("upsert corrupt replay ingestion");

    control_plane
        .upsert_replay_trace_index(ReplayTraceIndexRecord {
            index_id: "index-bad".to_string(),
            replay_trace_id: "trace-bad".to_string(),
            job_id: "job-dup".to_string(),
            state: ReplayTraceState::Quarantined,
            integrity_status: ReplayIntegrityStatus::Corrupt,
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            sample_count: 512,
            token_count: 65_536,
            content_hash: "trace-bad-hash".to_string(),
            dedup_key: "job-dup:trace-bad-hash".to_string(),
            created_at: "2026-07-01T00:16:00Z".to_string(),
        })
        .expect("upsert corrupt replay index");

    let leases = control_plane
        .dataset_shard_leases("dataset-dup")
        .expect("load duplicate-delivery leases");
    let cursors = control_plane
        .dataset_progress_cursors("dataset-dup")
        .expect("load duplicate-delivery cursors");
    let ingestions = control_plane
        .replay_trace_ingestions("trace-bad")
        .expect("load corrupt replay ingestions");
    let indexes = control_plane
        .replay_trace_indexes("trace-bad")
        .expect("load corrupt replay indexes");

    assert_eq!(leases.len(), 1);
    assert_eq!(
        leases[0].requeue_reason,
        Some(DataRequeueReason::DuplicateDelivery)
    );
    assert_eq!(leases[0].requeue_count, 2);
    assert_eq!(cursors.len(), 1);
    assert_eq!(cursors[0].next_sample_offset, 96);
    assert_eq!(ingestions.len(), 1);
    assert_eq!(
        ingestions[0].integrity_status,
        ReplayIntegrityStatus::Corrupt
    );
    assert_eq!(ingestions[0].state, ReplayTraceState::Quarantined);
    assert_eq!(indexes.len(), 1);
    assert_eq!(indexes[0].integrity_status, ReplayIntegrityStatus::Corrupt);
    assert_eq!(indexes[0].state, ReplayTraceState::Quarantined);
}

#[test]
fn false_or_incomplete_submissions_are_rejected() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");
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
            tags: Vec::new(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        })
        .expect("publish model");
    control_plane
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            name: "worker-1".to_string(),
            public_key: vec![1],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: None,
        })
        .expect("register device");

    authorize_submitter(
        &control_plane,
        "net-1",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
    );

    let error = control_plane
        .submit_job(SubmitWorkRequest {
            request_id: "job-bad".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::FitFirst,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: Vec::new(),
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        })
        .expect_err("submission must reject");

    assert_eq!(error.as_detail().code, ErrorCode::Rejected);
}

#[test]
fn unauthorized_role_claim_is_denied_then_authorized_with_audit_trail() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");
    control_plane
        .create_network(CreateNetworkRequest {
            network_id: "net-sec".to_string(),
            name: "sec".to_string(),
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
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-sec".to_string(),
            name: "worker-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");
    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 2048,
            size_bytes: 32_768,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");

    let denied = control_plane
        .submit_job(SubmitWorkRequest {
            request_id: "job-denied".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-sec".to_string(),
            workload_kind: WorkloadKind::Sft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::FitFirst,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        })
        .expect_err("missing trust profile should deny submit")
        .as_detail();
    assert_eq!(denied.code, ErrorCode::Rejected);
    assert_eq!(denied.reason, "worker_trust_missing");

    control_plane
        .upsert_worker_trust(WorkerTrustRecord {
            device_id: "device-1".to_string(),
            network_id: "net-sec".to_string(),
            pool_id: Some("pool-a".to_string()),
            trust_tier: "standard".to_string(),
            attestation_mode: "signed_heartbeat".to_string(),
            allow_public_peering: false,
            allow_untrusted_artifact_write: false,
            allowed_roles: vec!["learner".to_string(), "checkpoint_store".to_string()],
            allowed_workloads: vec!["sft".to_string()],
            verified_at: "2026-07-01T00:08:00Z".to_string(),
            expires_at: None,
        })
        .expect("upsert trust");
    control_plane
        .upsert_role_permission_policy(RolePermissionPolicyRecord {
            rule_id: "rule-1".to_string(),
            network_id: "net-sec".to_string(),
            role: "learner".to_string(),
            allowed_capabilities: vec!["claim_role".to_string()],
            required_trust_tier: "standard".to_string(),
            allowed_workloads: vec!["sft".to_string()],
            allow_cross_pool_claims: false,
            updated_at: "2026-07-01T00:08:05Z".to_string(),
        })
        .expect("upsert role policy");
    control_plane
        .upsert_role_permission_policy(RolePermissionPolicyRecord {
            rule_id: "rule-2".to_string(),
            network_id: "net-sec".to_string(),
            role: "checkpoint_store".to_string(),
            allowed_capabilities: vec!["claim_role".to_string()],
            required_trust_tier: "standard".to_string(),
            allowed_workloads: vec!["sft".to_string()],
            allow_cross_pool_claims: false,
            updated_at: "2026-07-01T00:08:06Z".to_string(),
        })
        .expect("upsert checkpoint role policy");

    let allowed = control_plane
        .submit_job(SubmitWorkRequest {
            request_id: "job-allowed".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-sec".to_string(),
            workload_kind: WorkloadKind::Sft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::FitFirst,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        })
        .expect("authorized submit");
    assert_eq!(allowed.status, "queued");

    let audits = control_plane
        .security_audit_events("net-sec")
        .expect("load security audits");
    assert!(audits.iter().any(|event| {
        event.status == "denied"
            && event.principal_device_id.as_deref() == Some("device-1")
            && event.resource_id.as_deref() == Some("job-denied")
    }));
    assert!(audits.iter().any(|event| {
        event.status == "allowed"
            && event.principal_device_id.as_deref() == Some("device-1")
            && event.resource_id.as_deref() == Some("job-allowed")
    }));
}

#[test]
fn secured_data_paths_deny_then_allow_with_audit_trail() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");
    control_plane
        .create_network(CreateNetworkRequest {
            network_id: "net-auth".to_string(),
            name: "auth".to_string(),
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
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-auth".to_string(),
            name: "worker-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register learner");
    control_plane
        .register_device(RegisterDeviceRequest {
            device_id: "device-2".to_string(),
            network_id: "net-auth".to_string(),
            name: "worker-2".to_string(),
            public_key: vec![5, 6, 7, 8],
            peer_id: "peer-2".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Actor],
            contributed_memory: Some(8 * 1024 * 1024 * 1024),
        })
        .expect("register actor");
    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "train-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 2048,
            size_bytes: 32_768,
            content_hash: "sha256:dataset-1".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");

    authorize_submitter(
        &control_plane,
        "net-auth",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::Sft],
    );
    authorize_device(
        &control_plane,
        "net-auth",
        "device-2",
        &[RoleKind::Actor],
        &[WorkloadKind::Sft],
        &[
            "read_artifact",
            "read_dataset",
            "read_replay",
            "manage_peers",
        ],
    );

    control_plane
        .submit_job(SubmitWorkRequest {
            request_id: "job-1".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-auth".to_string(),
            workload_kind: WorkloadKind::Sft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::FitFirst,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        })
        .expect("submit job");
    control_plane
        .upsert_work_session(PersistedWorkSessionRecord {
            session_id: "session-1".to_string(),
            job_id: "job-1".to_string(),
            network_id: "net-auth".to_string(),
            model_version_id: "model-v1".to_string(),
            status: "running".to_string(),
            active_segment_id: Some("segment-1".to_string()),
            state_owner_device_id: "device-1".to_string(),
            state_transfer_policy: "checkpoint_handoff".to_string(),
            state_sequence_position: Some(64),
            last_error: None,
            updated_at: "2026-07-01T00:08:00Z".to_string(),
        })
        .expect("upsert session");
    control_plane
        .upsert_dataset_shard_lease(DatasetShardLeaseRecord {
            lease_id: "lease-1".to_string(),
            dataset_shard_id: "dataset-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Active,
            lease_epoch: 1,
            cursor_id: Some("cursor-1".to_string()),
            lease_expires_at: Some("2026-07-01T00:18:00Z".to_string()),
            last_heartbeat_at: Some("2026-07-01T00:11:30Z".to_string()),
            requeue_reason: None,
            requeue_count: 0,
            updated_at: "2026-07-01T00:11:30Z".to_string(),
        })
        .expect("upsert dataset lease");
    control_plane
        .upsert_dataset_progress_cursor(DatasetProgressCursorRecord {
            cursor_id: "cursor-1".to_string(),
            dataset_shard_id: "dataset-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            state: shared::DatasetShardState::Consuming,
            cursor_kind: DataCursorKind::SampleOffset,
            next_sample_offset: 256,
            consumed_samples: 256,
            consumed_bytes: 8_192,
            completed_epochs: 0,
            last_sample_key: Some("sample-256".to_string()),
            updated_at: "2026-07-01T00:11:31Z".to_string(),
            completed_at: None,
        })
        .expect("upsert dataset cursor");
    control_plane
        .register_replay_trace(ReplayTrace {
            replay_trace_id: "replay-1".to_string(),
            job_id: "job-1".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: Some("model-v1".to_string()),
            reward_model_version_id: None,
            verifier_model_version_id: None,
            rollout_engine_id: "actor-engine-1".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: shared::RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: shared::RolloutParityMitigation::Reject,
            routing_provenance: shared::RolloutRoutingProvenance::default(),
            sample_count: 128,
            token_count: 4096,
            storage_uri: "s3://zipml/replay/replay-1".to_string(),
            content_hash: "sha256:replay-1".to_string(),
            created_at: "2026-07-01T00:12:00Z".to_string(),
        })
        .expect("register replay trace");
    control_plane
        .register_artifact(ArtifactRegistration {
            manifest: ArtifactManifestRecord {
                manifest_id: "manifest-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                artifact_kind: ArtifactKind::ModelCheckpoint,
                format: ArtifactFormat::Safetensors,
                job_id: "job-1".to_string(),
                workload_kind: WorkloadKind::Sft,
                role: RoleKind::Learner,
                model_version_id: "model-v1".to_string(),
                adapter_version_id: None,
                created_by_device_id: "device-1".to_string(),
                size_bytes: 16_384,
                chunk_size_bytes: 4_096,
                checksum: ArtifactChecksum {
                    algorithm: IntegrityAlgorithm::Sha256,
                    value: "sha256:artifact-1".to_string(),
                },
                components: Vec::new(),
                chunks: vec![ArtifactChunkRecord {
                    chunk_id: "chunk-1".to_string(),
                    chunk_index: 0,
                    byte_offset: 0,
                    size_bytes: 4_096,
                    checksum: ArtifactChecksum {
                        algorithm: IntegrityAlgorithm::Sha256,
                        value: "sha256:chunk-1".to_string(),
                    },
                }],
                tiers: Vec::new(),
                parallelism_layout: None,
                checkpoint_restore_compatibility: None,
                created_at: "2026-07-01T00:13:00Z".to_string(),
            },
            tier_locations: vec![ArtifactTierLocationRecord {
                tier_location_id: "loc-1".to_string(),
                manifest_id: "manifest-1".to_string(),
                tier: ArtifactTier::Warm,
                storage_uri: "s3://zipml/checkpoints/manifest-1".to_string(),
                content_hash: "sha256:artifact-1".to_string(),
                size_bytes: 16_384,
                available: true,
                updated_at: "2026-07-01T00:13:30Z".to_string(),
            }],
            lineage: Some(ArtifactLineageRecord {
                lineage_id: "lineage-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                artifact_kind: "model_checkpoint".to_string(),
                parent_artifact_id: None,
                source_job_id: "job-1".to_string(),
                source_kind: "dataset_shard".to_string(),
                content_hash: "sha256:artifact-1".to_string(),
                created_at: "2026-07-01T00:13:45Z".to_string(),
            }),
            retention_policies: vec![RetentionPolicyRecord {
                policy_id: "ret-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                retention_class: RetentionClass::PublishedVersion,
                keep_hot_until: None,
                keep_warm_until: Some("2026-07-09T00:00:00Z".to_string()),
                delete_after: "2026-08-01T00:00:00Z".to_string(),
                pinned: true,
                updated_at: "2026-07-01T00:14:00Z".to_string(),
            }],
        })
        .expect("register artifact");

    control_plane
        .upsert_artifact_access_policy(ArtifactAccessPolicyRecord {
            policy_id: "artifact-policy".to_string(),
            network_id: "net-auth".to_string(),
            resource_kind: "checkpoint".to_string(),
            resource_id: "artifact-1".to_string(),
            access_mode: "read".to_string(),
            allowed_roles: vec!["learner".to_string()],
            allowed_device_ids: vec!["device-1".to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:14:10Z".to_string(),
        })
        .expect("upsert artifact policy");
    control_plane
        .upsert_artifact_access_policy(ArtifactAccessPolicyRecord {
            policy_id: "dataset-policy".to_string(),
            network_id: "net-auth".to_string(),
            resource_kind: "dataset_shard".to_string(),
            resource_id: "dataset-1".to_string(),
            access_mode: "read".to_string(),
            allowed_roles: vec!["learner".to_string()],
            allowed_device_ids: vec!["device-1".to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:14:11Z".to_string(),
        })
        .expect("upsert dataset policy");
    control_plane
        .upsert_artifact_access_policy(ArtifactAccessPolicyRecord {
            policy_id: "replay-policy".to_string(),
            network_id: "net-auth".to_string(),
            resource_kind: "replay_trace".to_string(),
            resource_id: "replay-1".to_string(),
            access_mode: "read".to_string(),
            allowed_roles: vec!["learner".to_string()],
            allowed_device_ids: vec!["device-1".to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:14:12Z".to_string(),
        })
        .expect("upsert replay policy");
    control_plane
        .upsert_peer_connectivity_policy(PeerConnectivityPolicyRecord {
            policy_id: "peer-policy".to_string(),
            network_id: "net-auth".to_string(),
            source_device_id: "device-2".to_string(),
            target_device_id: "device-1".to_string(),
            direction: "one_way".to_string(),
            disposition: "block".to_string(),
            reason: "actor may not contact learner directly".to_string(),
            updated_at: "2026-07-01T00:14:13Z".to_string(),
        })
        .expect("upsert peer policy");

    let actor_request = |request_id: &str, action: SensitiveActionKind| AuthorizationRequest {
        request_id: request_id.to_string(),
        network_id: "net-auth".to_string(),
        principal_device_id: Some("device-2".to_string()),
        principal_user_id: None,
        action,
        role: Some(RoleKind::Actor),
        workload_kind: Some(WorkloadKind::Sft),
        resource_kind: None,
        resource_id: None,
        target_device_id: Some("device-1".to_string()),
    };

    let artifact_denied = control_plane
        .authorized_artifact_inventory(
            actor_request("artifact-denied", SensitiveActionKind::ReadArtifact),
            "manifest-1",
        )
        .expect_err("artifact read should deny")
        .as_detail();
    assert_eq!(artifact_denied.code, ErrorCode::Rejected);
    assert_eq!(artifact_denied.reason, "resource_access_denied");

    let dataset_denied = control_plane
        .authorized_dataset_shard_leases(
            actor_request("dataset-denied", SensitiveActionKind::ReadDatasetShard),
            "dataset-1",
        )
        .expect_err("dataset read should deny")
        .as_detail();
    assert_eq!(dataset_denied.reason, "resource_access_denied");

    let replay_denied = control_plane
        .authorized_replay_trace(
            actor_request("replay-denied", SensitiveActionKind::ReadReplayTrace),
            "replay-1",
        )
        .expect_err("replay read should deny")
        .as_detail();
    assert_eq!(replay_denied.reason, "resource_access_denied");

    let peer_denied = control_plane
        .authorize_peer_connection(actor_request(
            "peer-denied",
            SensitiveActionKind::ConnectPeer,
        ))
        .expect_err("peer connect should deny")
        .as_detail();
    assert_eq!(peer_denied.reason, "peer_blocked");

    control_plane
        .upsert_artifact_access_policy(ArtifactAccessPolicyRecord {
            policy_id: "artifact-policy".to_string(),
            network_id: "net-auth".to_string(),
            resource_kind: "checkpoint".to_string(),
            resource_id: "artifact-1".to_string(),
            access_mode: "read".to_string(),
            allowed_roles: vec!["learner".to_string(), "actor".to_string()],
            allowed_device_ids: vec!["device-1".to_string(), "device-2".to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:14:20Z".to_string(),
        })
        .expect("expand artifact policy");
    control_plane
        .upsert_artifact_access_policy(ArtifactAccessPolicyRecord {
            policy_id: "dataset-policy".to_string(),
            network_id: "net-auth".to_string(),
            resource_kind: "dataset_shard".to_string(),
            resource_id: "dataset-1".to_string(),
            access_mode: "read".to_string(),
            allowed_roles: vec!["learner".to_string(), "actor".to_string()],
            allowed_device_ids: vec!["device-1".to_string(), "device-2".to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:14:21Z".to_string(),
        })
        .expect("expand dataset policy");
    control_plane
        .upsert_artifact_access_policy(ArtifactAccessPolicyRecord {
            policy_id: "replay-policy".to_string(),
            network_id: "net-auth".to_string(),
            resource_kind: "replay_trace".to_string(),
            resource_id: "replay-1".to_string(),
            access_mode: "read".to_string(),
            allowed_roles: vec!["learner".to_string(), "actor".to_string()],
            allowed_device_ids: vec!["device-1".to_string(), "device-2".to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:14:22Z".to_string(),
        })
        .expect("expand replay policy");
    control_plane
        .upsert_peer_connectivity_policy(PeerConnectivityPolicyRecord {
            policy_id: "peer-policy".to_string(),
            network_id: "net-auth".to_string(),
            source_device_id: "device-2".to_string(),
            target_device_id: "device-1".to_string(),
            direction: "one_way".to_string(),
            disposition: "allow".to_string(),
            reason: "actor may contact learner for secured control-plane flow".to_string(),
            updated_at: "2026-07-01T00:14:23Z".to_string(),
        })
        .expect("allow peer policy");

    let inventory = control_plane
        .authorized_artifact_inventory(
            actor_request("artifact-allowed", SensitiveActionKind::ReadArtifact),
            "manifest-1",
        )
        .expect("artifact read succeeds")
        .expect("artifact present");
    let leases = control_plane
        .authorized_dataset_shard_leases(
            actor_request("dataset-allowed", SensitiveActionKind::ReadDatasetShard),
            "dataset-1",
        )
        .expect("dataset leases succeed");
    let cursors = control_plane
        .authorized_dataset_progress_cursors(
            actor_request(
                "dataset-cursor-allowed",
                SensitiveActionKind::ReadDatasetShard,
            ),
            "dataset-1",
        )
        .expect("dataset cursors succeed");
    let replay = control_plane
        .authorized_replay_trace(
            actor_request("replay-allowed", SensitiveActionKind::ReadReplayTrace),
            "replay-1",
        )
        .expect("replay read succeeds")
        .expect("replay present");
    let peer_decision = control_plane
        .authorize_peer_connection(actor_request(
            "peer-allowed",
            SensitiveActionKind::ConnectPeer,
        ))
        .expect("peer allow succeeds");

    assert_eq!(inventory.manifest.artifact_id, "artifact-1");
    assert_eq!(leases.len(), 1);
    assert_eq!(cursors.len(), 1);
    assert_eq!(replay.replay_trace_id, "replay-1");
    assert_eq!(peer_decision.status, AuthorizationStatus::Allowed);

    let audits = control_plane
        .security_audit_events("net-auth")
        .expect("load security audits");
    assert!(audits.iter().any(
        |event| event.resource_id.as_deref() == Some("artifact-1") && event.status == "denied"
    ));
    assert!(
        audits
            .iter()
            .any(|event| event.resource_id.as_deref() == Some("dataset-1")
                && event.status == "denied")
    );
    assert!(audits
        .iter()
        .any(|event| event.resource_id.as_deref() == Some("replay-1") && event.status == "denied"));
    assert!(audits
        .iter()
        .any(|event| event.resource_id.as_deref() == Some("device-1") && event.status == "denied"));
    assert!(audits.iter().any(
        |event| event.resource_id.as_deref() == Some("artifact-1") && event.status == "allowed"
    ));
    assert!(
        audits
            .iter()
            .any(|event| event.resource_id.as_deref() == Some("replay-1")
                && event.status == "allowed")
    );
}

#[test]
fn artifact_registry_tracks_manifest_transfer_restore_and_retention() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");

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
    for (device_id, peer_id) in [("device-1", "peer-1"), ("device-2", "peer-2")] {
        control_plane
            .register_device(RegisterDeviceRequest {
                device_id: device_id.to_string(),
                network_id: "net-1".to_string(),
                name: format!("worker-{device_id}"),
                public_key: vec![1, 2, 3, 4],
                peer_id: peer_id.to_string(),
                capabilities: sample_capabilities(),
                supported_roles: vec![
                    RoleKind::Learner,
                    RoleKind::Actor,
                    RoleKind::CheckpointStore,
                ],
                contributed_memory: Some(16 * 1024 * 1024 * 1024),
            })
            .expect("register device");
    }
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
            dataset_id: "train-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 2048,
            size_bytes: 32_768,
            content_hash: "sha256:dataset-1".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:30Z".to_string(),
        })
        .expect("register dataset");
    control_plane
        .submit_job(SubmitWorkRequest {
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
            status: "running".to_string(),
            active_segment_id: Some("segment-1".to_string()),
            state_owner_device_id: "device-1".to_string(),
            state_transfer_policy: "checkpoint_handoff".to_string(),
            state_sequence_position: Some(64),
            last_error: None,
            updated_at: "2026-07-01T00:08:00Z".to_string(),
        })
        .expect("upsert session");
    control_plane
        .register_checkpoint(CheckpointRegistration {
            checkpoint: PersistedCheckpointRecord {
                checkpoint_id: "ckpt-1".to_string(),
                job_id: "job-1".to_string(),
                session_id: "session-1".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                workload_kind: WorkloadKind::AdapterSft,
                role: RoleKind::Learner,
                state_sequence_position: Some(64),
                size_bytes: 16_384,
                content_hash: "sha256:ckpt-1".to_string(),
                storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
                artifact_manifest_id: Some("manifest-1".to_string()),
                storage_tier: Some("warm".to_string()),
                checksum_algorithm: Some("sha256".to_string()),
                parallelism_layout: None,
                restore_compatibility: None,
                created_at: "2026-07-01T00:11:00Z".to_string(),
            },
            custody: CheckpointCustodyRecord {
                checkpoint_id: "ckpt-1".to_string(),
                custody_device_id: "device-1".to_string(),
                retention_class: "published_version".to_string(),
                retain_until: Some("2026-08-01T00:00:00Z".to_string()),
                updated_at: "2026-07-01T00:11:00Z".to_string(),
            },
            lineage: Some(ArtifactLineageRecord {
                lineage_id: "lineage-ckpt-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                artifact_kind: "model_checkpoint".to_string(),
                parent_artifact_id: Some("base-model".to_string()),
                source_job_id: "job-1".to_string(),
                source_kind: "rl_learn".to_string(),
                content_hash: "sha256:artifact-1".to_string(),
                created_at: "2026-07-01T00:11:00Z".to_string(),
            }),
            promotion_bundle: Some(sample_checkpoint_promotion_bundle(
                "ckpt-1",
                "job-1",
                "model-v1",
                Some("adapter-v1"),
                WorkloadKind::AdapterSft,
            )),
            publications: vec![CheckpointPublicationRecord {
                publication_id: "ckpt-pub-1".to_string(),
                checkpoint_id: "ckpt-1".to_string(),
                device_id: "device-1".to_string(),
                network_id: "net-1".to_string(),
                status: "published".to_string(),
                publication_uri: Some("s3://zipml/public/ckpt-1".to_string()),
                publication_tier: Some("warm".to_string()),
                created_at: "2026-07-01T00:12:00Z".to_string(),
            }],
        })
        .expect("register checkpoint");

    control_plane
        .register_artifact(ArtifactRegistration {
            manifest: ArtifactManifestRecord {
                manifest_id: "manifest-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                artifact_kind: ArtifactKind::ModelCheckpoint,
                format: ArtifactFormat::Safetensors,
                job_id: "job-1".to_string(),
                workload_kind: WorkloadKind::AdapterSft,
                role: RoleKind::Learner,
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                created_by_device_id: "device-1".to_string(),
                size_bytes: 16_384,
                chunk_size_bytes: 4_096,
                checksum: ArtifactChecksum {
                    algorithm: IntegrityAlgorithm::Sha256,
                    value: "sha256:artifact-1".to_string(),
                },
                components: Vec::new(),
                chunks: vec![
                    ArtifactChunkRecord {
                        chunk_id: "chunk-1".to_string(),
                        chunk_index: 0,
                        byte_offset: 0,
                        size_bytes: 4_096,
                        checksum: ArtifactChecksum {
                            algorithm: IntegrityAlgorithm::Sha256,
                            value: "sha256:chunk-1".to_string(),
                        },
                    },
                    ArtifactChunkRecord {
                        chunk_id: "chunk-2".to_string(),
                        chunk_index: 1,
                        byte_offset: 4_096,
                        size_bytes: 4_096,
                        checksum: ArtifactChecksum {
                            algorithm: IntegrityAlgorithm::Sha256,
                            value: "sha256:chunk-2".to_string(),
                        },
                    },
                ],
                tiers: Vec::new(),
                parallelism_layout: None,
                checkpoint_restore_compatibility: None,
                created_at: "2026-07-01T00:12:30Z".to_string(),
            },
            tier_locations: vec![
                ArtifactTierLocationRecord {
                    tier_location_id: "tier-hot-1".to_string(),
                    manifest_id: "manifest-1".to_string(),
                    tier: ArtifactTier::Hot,
                    storage_uri: "file:///tmp/ckpt-1".to_string(),
                    content_hash: "sha256:artifact-1".to_string(),
                    size_bytes: 16_384,
                    available: true,
                    updated_at: "2026-07-01T00:12:31Z".to_string(),
                },
                ArtifactTierLocationRecord {
                    tier_location_id: "tier-warm-1".to_string(),
                    manifest_id: "manifest-1".to_string(),
                    tier: ArtifactTier::Warm,
                    storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
                    content_hash: "sha256:artifact-1".to_string(),
                    size_bytes: 16_384,
                    available: true,
                    updated_at: "2026-07-01T00:12:32Z".to_string(),
                },
            ],
            lineage: Some(ArtifactLineageRecord {
                lineage_id: "lineage-artifact-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                artifact_kind: "model_checkpoint".to_string(),
                parent_artifact_id: Some("ckpt-0".to_string()),
                source_job_id: "job-1".to_string(),
                source_kind: "checkpoint_materialization".to_string(),
                content_hash: "sha256:artifact-1".to_string(),
                created_at: "2026-07-01T00:12:33Z".to_string(),
            }),
            retention_policies: vec![RetentionPolicyRecord {
                policy_id: "ret-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                retention_class: RetentionClass::PublishedVersion,
                keep_hot_until: Some("2026-07-02T00:00:00Z".to_string()),
                keep_warm_until: Some("2026-07-09T00:00:00Z".to_string()),
                delete_after: "2026-08-01T00:00:00Z".to_string(),
                pinned: true,
                updated_at: "2026-07-01T00:12:34Z".to_string(),
            }],
        })
        .expect("register artifact");

    control_plane
        .upsert_artifact_transfer_session(ArtifactTransferSessionRecord {
            transfer_session_id: "transfer-1".to_string(),
            artifact_id: "artifact-1".to_string(),
            checkpoint_id: Some("ckpt-1".to_string()),
            manifest_id: "manifest-1".to_string(),
            artifact_kind: ArtifactKind::ModelCheckpoint,
            direction: ArtifactTransferDirection::Download,
            status: "streaming".to_string(),
            source_tier: Some(ArtifactTier::Warm),
            target_tier: Some(ArtifactTier::Hot),
            bytes_total: 16_384,
            bytes_transferred: 8_192,
            next_chunk_index: 2,
            resumable: true,
            resume_token: Some("resume-1".to_string()),
            started_at: Some("2026-07-01T00:13:00Z".to_string()),
            updated_at: "2026-07-01T00:13:30Z".to_string(),
            last_error: None,
        })
        .expect("record transfer");

    control_plane
        .record_restore_operation(RestoreOperationRecord {
            restore_operation_id: "restore-1".to_string(),
            checkpoint_id: "ckpt-1".to_string(),
            manifest_id: "manifest-1".to_string(),
            session_id: Some("session-1".to_string()),
            target_device_id: "device-2".to_string(),
            target_role: RestoreTargetKind::Learner,
            status: "verifying".to_string(),
            source_tier: ArtifactTier::Warm,
            bytes_total: 16_384,
            bytes_restored: 12_288,
            verified_chunk_count: 3,
            require_integrity_verification: true,
            started_at: "2026-07-01T00:14:00Z".to_string(),
            completed_at: None,
            last_error: None,
        })
        .expect("record restore");

    control_plane
        .upsert_retention_policy(RetentionPolicyRecord {
            policy_id: "ret-2".to_string(),
            artifact_id: "artifact-1".to_string(),
            retention_class: RetentionClass::Audit,
            keep_hot_until: None,
            keep_warm_until: Some("2026-07-16T00:00:00Z".to_string()),
            delete_after: "2026-09-01T00:00:00Z".to_string(),
            pinned: false,
            updated_at: "2026-07-01T00:14:30Z".to_string(),
        })
        .expect("upsert retention");

    control_plane
        .record_artifact_cleanup(ArtifactCleanupRecord {
            cleanup_run_id: "cleanup-1".to_string(),
            scope: "checkpoint-tiering".to_string(),
            status: "complete".to_string(),
            candidate_count: 3,
            deleted_count: 1,
            reclaimed_bytes: 4_096,
            started_at: "2026-07-01T00:15:00Z".to_string(),
            completed_at: Some("2026-07-01T00:16:00Z".to_string()),
            last_error: None,
        })
        .expect("record cleanup");

    let inventory = control_plane
        .artifact_inventory("manifest-1")
        .expect("artifact inventory query")
        .expect("artifact inventory present");
    let transfers = control_plane
        .artifact_transfer_sessions("manifest-1")
        .expect("transfer sessions");
    let restores = control_plane
        .restore_operations("ckpt-1")
        .expect("restore operations");
    let retentions = control_plane
        .retention_policies("artifact-1")
        .expect("retentions");
    let cleanup_runs = control_plane
        .artifact_cleanup_runs("checkpoint-tiering")
        .expect("cleanup runs");

    assert_eq!(inventory.manifest.artifact_id, "artifact-1");
    assert_eq!(inventory.manifest.chunks.len(), 2);
    assert_eq!(inventory.tier_locations.len(), 2);
    assert_eq!(inventory.transfer_sessions.len(), 1);
    assert_eq!(inventory.restore_operations.len(), 1);
    assert_eq!(transfers[0].bytes_transferred, 8_192);
    assert_eq!(restores[0].verified_chunk_count, 3);
    assert_eq!(retentions.len(), 2);
    assert!(retentions.iter().any(|policy| policy.pinned));
    assert_eq!(cleanup_runs[0].deleted_count, 1);
}

#[test]
fn role_loss_generates_failover_decision_and_updates_recovery_status() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");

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
            target_modules: vec!["q_proj".to_string()],
            parameter_count: 8_388_608,
            created_at: "2026-07-01T00:05:00Z".to_string(),
        })
        .expect("publish adapter");
    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "train-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 2048,
            size_bytes: 32_768,
            content_hash: "sha256:dataset-1".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");
    control_plane
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            name: "worker-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register primary learner");
    control_plane
        .register_device(RegisterDeviceRequest {
            device_id: "device-2".to_string(),
            network_id: "net-1".to_string(),
            name: "worker-2".to_string(),
            public_key: vec![5, 6, 7, 8],
            peer_id: "peer-2".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register replacement learner");
    authorize_submitter(
        &control_plane,
        "net-1",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
    );
    control_plane
        .submit_job(SubmitWorkRequest {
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
            status: "running".to_string(),
            active_segment_id: Some("segment-1".to_string()),
            state_owner_device_id: "device-1".to_string(),
            state_transfer_policy: "checkpoint_handoff".to_string(),
            state_sequence_position: Some(128),
            last_error: None,
            updated_at: "2026-07-01T00:08:00Z".to_string(),
        })
        .expect("upsert session");
    control_plane
        .upsert_dataset_shard_lease(DatasetShardLeaseRecord {
            lease_id: "lease-1".to_string(),
            dataset_shard_id: "dataset-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Active,
            lease_epoch: 7,
            cursor_id: Some("cursor-1".to_string()),
            lease_expires_at: Some("2026-07-01T00:18:00Z".to_string()),
            last_heartbeat_at: Some("2026-07-01T00:11:30Z".to_string()),
            requeue_reason: None,
            requeue_count: 0,
            updated_at: "2026-07-01T00:11:30Z".to_string(),
        })
        .expect("upsert dataset lease");
    control_plane
        .upsert_dataset_progress_cursor(DatasetProgressCursorRecord {
            cursor_id: "cursor-1".to_string(),
            dataset_shard_id: "dataset-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            state: shared::DatasetShardState::Consuming,
            cursor_kind: DataCursorKind::SampleOffset,
            next_sample_offset: 256,
            consumed_samples: 256,
            consumed_bytes: 8_192,
            completed_epochs: 0,
            last_sample_key: Some("sample-256".to_string()),
            updated_at: "2026-07-01T00:11:31Z".to_string(),
            completed_at: None,
        })
        .expect("upsert dataset cursor");
    control_plane
        .register_checkpoint(CheckpointRegistration {
            checkpoint: PersistedCheckpointRecord {
                checkpoint_id: "ckpt-1".to_string(),
                job_id: "job-1".to_string(),
                session_id: "session-1".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                workload_kind: WorkloadKind::AdapterSft,
                role: RoleKind::Learner,
                state_sequence_position: Some(128),
                size_bytes: 16_384,
                content_hash: "sha256:ckpt-1".to_string(),
                storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
                artifact_manifest_id: Some("manifest-1".to_string()),
                storage_tier: Some("warm".to_string()),
                checksum_algorithm: Some("sha256".to_string()),
                parallelism_layout: None,
                restore_compatibility: None,
                created_at: "2026-07-01T00:11:00Z".to_string(),
            },
            custody: CheckpointCustodyRecord {
                checkpoint_id: "ckpt-1".to_string(),
                custody_device_id: "device-1".to_string(),
                retention_class: "published_version".to_string(),
                retain_until: Some("2026-08-01T00:00:00Z".to_string()),
                updated_at: "2026-07-01T00:11:00Z".to_string(),
            },
            lineage: None,
            promotion_bundle: None,
            publications: Vec::new(),
        })
        .expect("register checkpoint");

    let decision = control_plane
        .handle_role_loss(RecoveryEventRecord {
            event_id: 0,
            network_id: "net-1".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            role_state: RecoveryRoleState::DetectingFailure,
            failure_kind: RecoveryFailureKind::RuntimeRestart,
            group_id: Some("group-1".to_string()),
            device_id: Some("device-1".to_string()),
            event_kind: "role_loss_detected".to_string(),
            reason: Some("learner restarted unexpectedly".to_string()),
            segment_id: Some("segment-1".to_string()),
            checkpoint_id: None,
            stale_work_action: None,
            retry_attempt: None,
            cooldown_until: None,
            observed_at: "2026-07-01T00:12:00Z".to_string(),
        })
        .expect("plan failover");

    assert_eq!(decision.role_state, RecoveryRoleState::AwaitingCheckpoint);
    assert_eq!(
        decision.resume.mode,
        shared::ResumeMode::RequiresCheckpointTransfer
    );
    assert_eq!(
        decision.resume.next_state_owner_device_id.as_deref(),
        Some("device-2")
    );
    assert_eq!(
        decision.checkpoint_fallback.checkpoint_id.as_deref(),
        Some("ckpt-1")
    );
    assert!(matches!(
        decision.strategy,
        shared::RegroupStrategy::Replace { .. }
    ));

    let recovery = control_plane
        .recovery_status("job-1")
        .expect("recovery status after failover");
    assert_eq!(recovery.recovery_state, shared::RecoveryState::Paused);

    let scheduler = control_plane
        .scheduler_status("net-1")
        .expect("scheduler status with recovery event");
    let event = scheduler
        .recovery_events
        .last()
        .expect("recovery event present");
    assert_eq!(event.role_state, RecoveryRoleState::AwaitingCheckpoint);
    assert_eq!(event.checkpoint_id.as_deref(), Some("ckpt-1"));
    assert_eq!(event.retry_attempt, Some(1));
    let scheduler_event = scheduler
        .scheduler_events
        .iter()
        .find(|event| event.event_kind == "dataset_shards_requeued_after_role_loss")
        .expect("scheduler requeue event");
    assert_eq!(scheduler_event.job_id.as_deref(), Some("job-1"));
    assert_eq!(scheduler_event.session_id.as_deref(), Some("session-1"));

    let leases = control_plane
        .dataset_shard_leases("dataset-1")
        .expect("dataset leases after role loss");
    assert_eq!(leases.len(), 1);
    assert_eq!(leases[0].state, DataLeaseState::Requeued);
    assert_eq!(
        leases[0].requeue_reason,
        Some(DataRequeueReason::WorkerLost)
    );
    assert_eq!(leases[0].requeue_count, 1);
    assert_eq!(leases[0].updated_at, "2026-07-01T00:12:00Z");

    let cursors = control_plane
        .dataset_progress_cursors("dataset-1")
        .expect("dataset cursors after role loss");
    assert_eq!(cursors.len(), 1);
    assert_eq!(cursors[0].state, shared::DatasetShardState::Requeued);
    assert_eq!(cursors[0].updated_at, "2026-07-01T00:12:00Z");
}

#[test]
fn agent_training_status_assembles_agentic_stack_gates_from_live_state() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");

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
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            name: "agent-stack-1".to_string(),
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![
                RoleKind::Actor,
                RoleKind::Environment,
                RoleKind::Verifier,
                RoleKind::Aggregator,
            ],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");

    control_plane
        .heartbeat(
            "net-1",
            "device-1",
            HeartbeatRequest {
                connectivity_state: DeviceConnectivityState {
                    active_path: ConnectivityPath::Direct,
                    active_endpoint: Some("/ip4/127.0.0.1/tcp/4100".to_string()),
                    status: ConnectivityStatus::Connected,
                },
                listen_addrs: vec!["/ip4/127.0.0.1/tcp/4100".to_string()],
                direct_candidates: vec![sample_direct_candidate()],
            },
        )
        .expect("heartbeat");

    authorize_submitter(
        &control_plane,
        "net-1",
        "device-1",
        &[
            RoleKind::Actor,
            RoleKind::Environment,
            RoleKind::Verifier,
            RoleKind::Aggregator,
        ],
        &[WorkloadKind::RlRollout],
    );

    control_plane
        .submit_job(SubmitWorkRequest {
            request_id: "job-1".to_string(),
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::RlRollout,
            runtime_family: RuntimeFamily::Rollout,
            runtime_mode: RuntimeMode::ThroughputFirst,
            ownership_mode: RuntimeOwnershipMode::ZipmlOwnsLoop,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            model_version_id: "model-v1".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: Vec::new(),
            replay_trace_ids: Vec::new(),
            required_roles: vec![
                RoleKind::Actor,
                RoleKind::Environment,
                RoleKind::Verifier,
                RoleKind::Aggregator,
            ],
        })
        .expect("submit rl rollout job");

    control_plane
        .register_replay_trace(ReplayTrace {
            replay_trace_id: "trace-1".to_string(),
            job_id: "job-1".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            verifier_model_version_id: Some("verifier-v1".to_string()),
            rollout_engine_id: "engine-1".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: shared::RolloutParityMitigation::Reject,
            routing_provenance: shared::RolloutRoutingProvenance::default(),
            sample_count: 128,
            token_count: 16_384,
            storage_uri: "s3://zipml/replay/trace-1".to_string(),
            content_hash: "trace-hash-1".to_string(),
            created_at: "2026-07-01T00:10:00Z".to_string(),
        })
        .expect("register replay trace");

    control_plane
        .upsert_replay_trace_ingestion(ReplayTraceIngestionRecord {
            ingestion_id: "ingest-1".to_string(),
            replay_trace_id: "trace-1".to_string(),
            job_id: "job-1".to_string(),
            state: ReplayTraceState::Ready,
            integrity_status: ReplayIntegrityStatus::Verified,
            sample_count: 128,
            token_count: 16_384,
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            content_hash: "trace-hash-1".to_string(),
            storage_uri: "s3://zipml/replay/trace-1".to_string(),
            indexed_at: Some("2026-07-01T00:10:30Z".to_string()),
            created_at: "2026-07-01T00:10:15Z".to_string(),
            updated_at: "2026-07-01T00:10:30Z".to_string(),
        })
        .expect("upsert replay trace ingestion");

    control_plane
        .upsert_replay_trace_index(ReplayTraceIndexRecord {
            index_id: "index-1".to_string(),
            replay_trace_id: "trace-1".to_string(),
            job_id: "job-1".to_string(),
            state: ReplayTraceState::Ready,
            integrity_status: ReplayIntegrityStatus::Verified,
            actor_model_version_id: "model-v1".to_string(),
            reference_model_version_id: None,
            reward_model_version_id: None,
            sample_count: 128,
            token_count: 16_384,
            content_hash: "trace-hash-1".to_string(),
            dedup_key: "policy:model-v1".to_string(),
            created_at: "2026-07-01T00:10:45Z".to_string(),
        })
        .expect("upsert replay trace index");

    let status = control_plane
        .agent_training_status("job-1")
        .expect("agent training status");

    assert!(status.success);
    assert_eq!(status.workload_kind, WorkloadKind::RlRollout);
    assert_eq!(status.contract_version, 1);
    assert_eq!(status.replay_status.replay_trace_count, 1);
    assert_eq!(status.replay_status.indexed_replay_trace_count, 1);
    assert_eq!(status.replay_status.integrity_verified_replay_count, 1);
    assert_eq!(
        status.replay_status.verifier_model_version_ids,
        vec!["verifier-v1".to_string()]
    );
    assert_eq!(status.role_coverage.len(), 4);
    assert!(status
        .role_coverage
        .iter()
        .all(|coverage| coverage.online_workers == 1
            && coverage.trusted_workers == 1
            && coverage.attested_workers == 1
            && coverage.authorized_workers == 1));
    assert!(status
        .gate_results
        .iter()
        .all(|gate| gate.status == shared::GateStatus::Passing));
}

#[test]
fn training_assignment_bundle_round_trips_persisted_job_assignment_and_lease() {
    let tempdir = tempdir().expect("tempdir");
    let db_path = tempdir.path().join("control-plane.sqlite");
    let control_plane = ControlPlane::open(&db_path).expect("open control plane");

    control_plane
        .create_network(CreateNetworkRequest {
            network_id: "net-1".to_string(),
            owner_user_id: "user-1".to_string(),
            name: "Net".to_string(),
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
            base_model: "qwen/base".to_string(),
            revision: "rev-1".to_string(),
            tokenizer_revision: "tok-1".to_string(),
            parameter_count: 2_000_000_000,
            precision: "bf16".to_string(),
            sequence_length: 8192,
            tags: vec!["train".to_string()],
            created_at: "2026-07-02T00:00:00Z".to_string(),
        })
        .expect("publish model");
    control_plane
        .publish_adapter_version(AdapterVersion {
            adapter_version_id: "adapter-v1".to_string(),
            model_version_id: "model-v1".to_string(),
            adapter_kind: "lora".to_string(),
            rank: 16,
            alpha: 32,
            target_modules: vec!["q_proj".to_string()],
            parameter_count: 10_000_000,
            created_at: "2026-07-02T00:00:01Z".to_string(),
        })
        .expect("publish adapter");
    control_plane
        .register_device(RegisterDeviceRequest {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            name: "Device".to_string(),
            public_key: vec![0xab, 0xcd],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(4096),
        })
        .expect("register device");
    authorize_device(
        &control_plane,
        "net-1",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
        &["claim_role", "write_artifact"],
    );
    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 4096,
            size_bytes: 65_536,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-02T00:00:02Z".to_string(),
        })
        .expect("register dataset");
    control_plane
        .submit_job(SubmitWorkRequest {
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
            status: "running".to_string(),
            active_segment_id: Some("segment-1".to_string()),
            state_owner_device_id: "device-1".to_string(),
            state_transfer_policy: "co_located".to_string(),
            state_sequence_position: Some(1),
            last_error: None,
            updated_at: "2026-07-02T00:00:10Z".to_string(),
        })
        .expect("upsert work session");

    let active_segment = WorkSegment {
        segment_id: "segment-1".to_string(),
        session_id: "session-1".to_string(),
        role_group_id: "group-learner".to_string(),
        execution_island_id: "island-1".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        role: RoleKind::Learner,
        model_version_id: "model-v1".to_string(),
        dataset_shard_ids: vec!["dataset-1".to_string()],
        replay_trace_ids: Vec::new(),
        participant_device_ids: vec!["device-1".to_string()],
    };
    let assignment = RoleAssignment {
        assignment_id: "assignment-1".to_string(),
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        role: RoleKind::Learner,
        execution_plan: ExecutionPlan {
            plan_id: "plan-1".to_string(),
            runtime_mode: RuntimeMode::ThroughputFirst,
            role_groups: Vec::new(),
            auxiliary_groups: Vec::new(),
            segments: vec![active_segment.clone()],
            initial_segment_id: "segment-1".to_string(),
        },
        active_segment: active_segment.clone(),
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
                created_at: "2026-07-02T00:00:11Z".to_string(),
                assigned_at: "2026-07-02T00:00:12Z".to_string(),
                lease_expires_at: Some("2026-07-02T00:05:00Z".to_string()),
            },
            assignment.clone(),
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
            status: "active".to_string(),
            lease_target_worker_count: Some(1),
            lease_target_batch_size: Some(8),
            lease_expires_at: Some("2026-07-02T00:05:00Z".to_string()),
            updated_at: "2026-07-02T00:00:13Z".to_string(),
        })
        .expect("upsert work lease");

    let bundle = control_plane
        .training_assignment_bundle("assignment-1", "lease-1")
        .expect("training assignment bundle");

    assert_eq!(bundle.job.job_id, "job-1");
    assert_eq!(
        bundle.job.trainer_backend,
        ExternalTrainerBackend::PytorchWorker
    );
    assert_eq!(bundle.assignment.assignment_id, "assignment-1");
    assert_eq!(bundle.assignment.active_segment.segment_id, "segment-1");
    assert_eq!(bundle.lease.lease_id, "lease-1");
    assert_eq!(bundle.lease.device_id, "device-1");
    assert_eq!(bundle.lease.execution_plan.plan_id, "plan-1");
    assert_eq!(
        bundle.lease.session.active_segment_id.as_deref(),
        Some("segment-1")
    );
}

#[test]
fn checkpoint_publication_requires_passing_evaluation_bundle() {
    let control_plane = ControlPlane::open_in_memory().expect("open control plane");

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
            public_key: vec![1, 2, 3, 4],
            peer_id: "peer-1".to_string(),
            capabilities: sample_capabilities(),
            supported_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            contributed_memory: Some(16 * 1024 * 1024 * 1024),
        })
        .expect("register device");
    control_plane
        .register_dataset_shard(DatasetShard {
            dataset_shard_id: "dataset-1".to_string(),
            dataset_id: "sft-corpus".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 4096,
            size_bytes: 65_536,
            content_hash: "dataset-hash".to_string(),
            storage_uri: "s3://zipml/datasets/dataset-1".to_string(),
            created_at: "2026-07-01T00:07:00Z".to_string(),
        })
        .expect("register dataset");
    authorize_submitter(
        &control_plane,
        "net-1",
        "device-1",
        &[RoleKind::Learner, RoleKind::CheckpointStore],
        &[WorkloadKind::AdapterSft],
    );
    control_plane
        .submit_job(SubmitWorkRequest {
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
            state_sequence_position: Some(32),
            last_error: None,
            updated_at: "2026-07-01T00:08:00Z".to_string(),
        })
        .expect("upsert work session");

    let error = control_plane
        .register_checkpoint(CheckpointRegistration {
            checkpoint: PersistedCheckpointRecord {
                checkpoint_id: "ckpt-1".to_string(),
                job_id: "job-1".to_string(),
                session_id: "session-1".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                workload_kind: WorkloadKind::AdapterSft,
                role: RoleKind::Learner,
                state_sequence_position: Some(32),
                size_bytes: 8192,
                content_hash: "ckpt-hash".to_string(),
                storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
                artifact_manifest_id: None,
                storage_tier: Some("warm".to_string()),
                checksum_algorithm: Some("sha256".to_string()),
                parallelism_layout: None,
                restore_compatibility: None,
                created_at: "2026-07-01T00:11:00Z".to_string(),
            },
            custody: CheckpointCustodyRecord {
                checkpoint_id: "ckpt-1".to_string(),
                custody_device_id: "device-1".to_string(),
                retention_class: "warm".to_string(),
                retain_until: Some("2026-08-01T00:00:00Z".to_string()),
                updated_at: "2026-07-01T00:11:00Z".to_string(),
            },
            lineage: None,
            promotion_bundle: None,
            publications: vec![CheckpointPublicationRecord {
                publication_id: "pub-1".to_string(),
                checkpoint_id: "ckpt-1".to_string(),
                device_id: "device-1".to_string(),
                network_id: "net-1".to_string(),
                status: "published".to_string(),
                publication_uri: Some("s3://zipml/public/ckpt-1".to_string()),
                publication_tier: Some("warm".to_string()),
                created_at: "2026-07-01T00:12:00Z".to_string(),
            }],
        })
        .expect_err("publication should be blocked without evaluation bundle");

    let detail = error.as_detail();
    assert_eq!(detail.code, ErrorCode::Rejected);
    assert_eq!(detail.reason, "checkpoint_promotion_bundle_required");
}
