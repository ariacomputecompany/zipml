use std::collections::BTreeMap;

use zipml_environment::{
    EnvironmentBackend, EnvironmentRuntime, EnvironmentRuntimeConfig, EnvironmentRuntimeError,
    EnvironmentRuntimeIdentity, WorkerRestoreRequest, WorkerSession, WorkerStartRequest,
    WorkerTickResult,
};
use zipml_shared::{
    ArtifactAccessPolicyRecord, CheckpointFallbackPlan, DeviceStatusUpdate, EnvironmentFailureKind,
    EnvironmentRecoveryPolicy, EnvironmentResetReason, EnvironmentResumeMode,
    EnvironmentRoleContract, EnvironmentTransportMode, EnvironmentWorker, EnvironmentWorkerMode,
    EnvironmentWorkerState, FailoverDecision, PausePlan, PeerConnectivityPolicyRecord,
    RecoveryFailureKind, RecoveryRetryStatus, RecoveryRoleState, RecoveryState,
    RecoveryStateMachineStatus, RecoveryTelemetry, RecoveryTimelineEvent, RegroupStrategy,
    ResumeMode, ResumePlan, RoleKind, RolePermissionPolicyRecord, RuntimeSecuritySnapshot,
    StaleWorkAction, StaleWorkReclamationPlan, TraceCommitPolicy, VectorizedEnvironmentInterface,
    WorkerTrustRecord, WorkloadKind,
};

#[derive(Default)]
struct RecordingBackend {
    started_devices: Vec<String>,
    restored_devices: Vec<String>,
}

impl EnvironmentBackend for RecordingBackend {
    fn backend_name(&self) -> &'static str {
        "recording-environment"
    }

    fn start_worker(
        &mut self,
        request: &WorkerStartRequest,
    ) -> Result<WorkerSession, EnvironmentRuntimeError> {
        self.started_devices.push(request.worker.device_id.clone());
        Ok(WorkerSession {
            worker_session_id: format!("worker-session-{}", request.worker.environment_worker_id),
            environment_worker_id: request.worker.environment_worker_id.clone(),
            device_id: request.worker.device_id.clone(),
        })
    }

    fn restore_worker(
        &mut self,
        session: &WorkerSession,
        _request: &WorkerRestoreRequest,
    ) -> Result<(), EnvironmentRuntimeError> {
        self.restored_devices.push(session.device_id.clone());
        Ok(())
    }

    fn run_tick(
        &mut self,
        _session: &WorkerSession,
        worker: &EnvironmentWorker,
    ) -> Result<WorkerTickResult, EnvironmentRuntimeError> {
        Ok(WorkerTickResult {
            active_episode_count: worker.vector_slot_count.saturating_sub(1),
            completed_episode_count: 2,
            resets_started: 1,
            resets_completed: 1,
            transitions_emitted: u64::from(worker.vector_slot_count) * 2,
            observations_emitted: u64::from(worker.vector_slot_count) * 2,
            actions_applied: u64::from(worker.vector_slot_count) * 2,
            binding_count: worker.vector_slot_count,
            p95_step_latency_ms: 12,
            p95_reset_latency_ms: 18,
        })
    }
}

#[test]
fn local_vectorized_runtime_emits_bindings_and_telemetry() {
    let runtime = build_runtime(
        EnvironmentWorkerMode::LocalVectorized,
        vec![environment_worker(
            "worker-a",
            "device-a",
            EnvironmentWorkerState::Ready,
            4,
        )],
    )
    .expect("runtime should build");
    let mut runtime = runtime;

    let report = runtime.run_tick().expect("tick succeeds");

    assert_eq!(report.telemetry.online_worker_count, 1);
    assert_eq!(report.telemetry.transitions_emitted, 8);
    assert_eq!(report.telemetry.observations_emitted, 8);
    assert_eq!(report.telemetry.actions_applied, 8);
    assert_eq!(report.bindings.len(), 4);
    assert_eq!(report.workers[0].status, EnvironmentWorkerState::Active);
    assert_eq!(
        runtime.backend_mut().started_devices,
        vec!["device-a".to_string()]
    );
}

#[test]
fn remote_worker_failover_replaces_crashed_worker_and_restores() {
    let runtime = build_runtime_with_security(
        EnvironmentWorkerMode::RemoteVectorized,
        vec![environment_worker(
            "worker-a",
            "device-a",
            EnvironmentWorkerState::Ready,
            4,
        )],
        environment_security_map(&["device-a", "device-b"]),
    )
    .expect("runtime should build");
    let mut runtime = runtime;

    runtime
        .mark_worker_failed(
            "worker-a",
            EnvironmentFailureKind::WorkerCrash,
            "worker exited",
        )
        .expect("worker should fail");
    runtime
        .apply_failover_decision(&replacement_failover("device-a", "device-b"))
        .expect("replacement failover should apply");
    let report = runtime.run_tick().expect("recovered tick succeeds");

    assert_eq!(
        runtime.backend_mut().started_devices,
        vec!["device-b".to_string()]
    );
    assert_eq!(
        runtime.backend_mut().restored_devices,
        vec!["device-b".to_string()]
    );
    assert_eq!(report.workers[0].device_id, "device-b");
    assert_eq!(
        report.workers[0].last_reset_reason,
        Some(EnvironmentResetReason::FailureRecovery)
    );
    assert_eq!(report.telemetry.crash_count, 1);
}

#[test]
fn shrink_failover_keeps_remaining_environment_capacity_running() {
    let runtime = build_runtime(
        EnvironmentWorkerMode::RemoteVectorized,
        vec![
            environment_worker("worker-a", "device-a", EnvironmentWorkerState::Ready, 4),
            environment_worker("worker-b", "device-b", EnvironmentWorkerState::Ready, 4),
        ],
    )
    .expect("runtime should build");
    let mut runtime = runtime;

    runtime
        .mark_worker_failed(
            "worker-a",
            EnvironmentFailureKind::WorkerCrash,
            "worker exited",
        )
        .expect("worker should fail");
    runtime
        .apply_failover_decision(&shrink_failover("device-a"))
        .expect("shrink failover should apply");
    let report = runtime.run_tick().expect("degraded tick succeeds");

    assert_eq!(report.telemetry.online_worker_count, 1);
    assert!(report
        .workers
        .iter()
        .any(|worker| worker.status == EnvironmentWorkerState::Draining));
    assert!(report.telemetry.transitions_emitted >= 8);
}

#[test]
fn remote_vectorized_runtime_scales_large_fanout_throughput() {
    let workers = (0..8)
        .map(|idx| {
            environment_worker(
                &format!("worker-{idx}"),
                &format!("device-{idx}"),
                EnvironmentWorkerState::Ready,
                16,
            )
        })
        .collect::<Vec<_>>();
    let runtime = build_runtime(EnvironmentWorkerMode::RemoteVectorized, workers)
        .expect("runtime should build");
    let mut runtime = runtime;

    let report = runtime.run_tick().expect("fanout tick succeeds");

    assert_eq!(report.telemetry.online_worker_count, 8);
    assert_eq!(report.telemetry.vector_slot_count, 128);
    assert_eq!(report.telemetry.transitions_emitted, 256);
    assert_eq!(report.telemetry.observations_emitted, 256);
    assert_eq!(report.telemetry.actions_applied, 256);
    assert_eq!(report.bindings.len(), 32);
    assert_eq!(runtime.backend_mut().started_devices.len(), 8);
    assert!(report.telemetry.transitions_per_second >= 256.0);
}

#[test]
fn repeated_environment_crashes_recover_without_losing_fanout_capacity() {
    let runtime = build_runtime_with_security(
        EnvironmentWorkerMode::RemoteVectorized,
        vec![
            environment_worker("worker-a", "device-a", EnvironmentWorkerState::Ready, 8),
            environment_worker("worker-b", "device-b", EnvironmentWorkerState::Ready, 8),
            environment_worker("worker-c", "device-c", EnvironmentWorkerState::Ready, 8),
        ],
        environment_security_map(&["device-a", "device-b", "device-c", "device-d", "device-e"]),
    )
    .expect("runtime should build");
    let mut runtime = runtime;

    runtime
        .mark_worker_failed(
            "worker-a",
            EnvironmentFailureKind::WorkerCrash,
            "worker exited",
        )
        .expect("first worker should fail");
    runtime
        .apply_failover_decision(&replacement_failover("device-a", "device-d"))
        .expect("first replacement should apply");
    runtime
        .mark_worker_failed(
            "worker-b",
            EnvironmentFailureKind::WorkerCrash,
            "worker exited",
        )
        .expect("second worker should fail");
    runtime
        .apply_failover_decision(&replacement_failover("device-b", "device-e"))
        .expect("second replacement should apply");

    let report = runtime.run_tick().expect("recovered tick succeeds");

    assert_eq!(report.telemetry.crash_count, 2);
    assert_eq!(report.telemetry.online_worker_count, 3);
    assert_eq!(report.telemetry.vector_slot_count, 24);
    assert_eq!(
        runtime.backend_mut().started_devices,
        vec![
            "device-d".to_string(),
            "device-e".to_string(),
            "device-c".to_string()
        ]
    );
    assert_eq!(
        runtime.backend_mut().restored_devices,
        vec!["device-d".to_string(), "device-e".to_string()]
    );
    assert!(
        report
            .workers
            .iter()
            .filter(|worker| {
                worker.last_reset_reason == Some(EnvironmentResetReason::FailureRecovery)
            })
            .count()
            >= 2
    );
}

#[test]
fn runtime_rejects_replay_trace_write_without_security_grant() {
    let error = match build_runtime_with_security(
        EnvironmentWorkerMode::LocalVectorized,
        vec![environment_worker(
            "worker-a",
            "device-a",
            EnvironmentWorkerState::Ready,
            4,
        )],
        replay_denied_security(),
    ) {
        Ok(_) => panic!("environment replay trace writes should be denied without grant"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        EnvironmentRuntimeError::SecurityDenied {
            action: zipml_shared::SensitiveActionKind::WriteArtifact,
            ..
        }
    ));
}

#[test]
fn failover_rejects_blocked_peer_connectivity() {
    let runtime = build_runtime_with_security(
        EnvironmentWorkerMode::RemoteVectorized,
        vec![environment_worker(
            "worker-a",
            "device-a",
            EnvironmentWorkerState::Ready,
            4,
        )],
        peer_blocked_security(),
    )
    .expect("runtime should build");
    let mut runtime = runtime;

    runtime
        .mark_worker_failed(
            "worker-a",
            EnvironmentFailureKind::WorkerCrash,
            "worker exited",
        )
        .expect("worker should fail");
    let error = runtime
        .apply_failover_decision(&replacement_failover("device-a", "device-b"))
        .expect_err("blocked peer recovery path should be denied");

    assert!(matches!(
        error,
        EnvironmentRuntimeError::SecurityDenied {
            action: zipml_shared::SensitiveActionKind::ConnectPeer,
            ..
        }
    ));
}

fn build_runtime(
    worker_mode: EnvironmentWorkerMode,
    workers: Vec<EnvironmentWorker>,
) -> Result<EnvironmentRuntime<RecordingBackend>, EnvironmentRuntimeError> {
    let device_ids: Vec<String> = workers
        .iter()
        .map(|worker| worker.device_id.clone())
        .collect();
    let device_ids = device_ids.iter().map(String::as_str).collect::<Vec<_>>();
    build_runtime_with_security(worker_mode, workers, environment_security_map(&device_ids))
}

fn build_runtime_with_security(
    worker_mode: EnvironmentWorkerMode,
    workers: Vec<EnvironmentWorker>,
    security: BTreeMap<String, RuntimeSecuritySnapshot>,
) -> Result<EnvironmentRuntime<RecordingBackend>, EnvironmentRuntimeError> {
    EnvironmentRuntime::new(
        EnvironmentRuntimeIdentity {
            network_id: "net-1".to_string(),
            contract: contract(worker_mode),
            interface: interface(),
            recovery_policy: recovery_policy(),
            security,
        },
        EnvironmentRuntimeConfig {
            max_bindings_per_tick_per_worker: 4,
        },
        RecordingBackend::default(),
        workers,
    )
}

fn contract(worker_mode: EnvironmentWorkerMode) -> EnvironmentRoleContract {
    EnvironmentRoleContract {
        environment_contract_id: "env-contract-1".to_string(),
        job_id: "job-env-1".to_string(),
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Environment,
        environment_id: "cartpole-v1".to_string(),
        implementation: "zipml-env".to_string(),
        worker_mode,
        transport_mode: match worker_mode {
            EnvironmentWorkerMode::LocalVectorized => EnvironmentTransportMode::InProcess,
            EnvironmentWorkerMode::RemoteVectorized => EnvironmentTransportMode::PeerMesh,
        },
        vector_slot_count: 4,
        max_concurrent_episodes: 4,
        episode_horizon: 256,
        step_timeout_ms: 100,
        reset_timeout_ms: 200,
        heartbeat_timeout_ms: 1_000,
        trace_commit_policy: TraceCommitPolicy::BoundedWindow,
        supports_deterministic_replay: true,
        reward_integration_required: false,
        verifier_integration_required: false,
        created_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn interface() -> VectorizedEnvironmentInterface {
    VectorizedEnvironmentInterface {
        interface_id: "iface-1".to_string(),
        environment_contract_id: "env-contract-1".to_string(),
        observation_codec: "json".to_string(),
        action_codec: "json".to_string(),
        max_observation_bytes: 4096,
        max_action_bytes: 1024,
        vector_slot_count: 4,
        max_episode_steps: 256,
        min_reset_window_ms: 50,
        resume_mode: EnvironmentResumeMode::ReplayCommittedTransitions,
        reset_reasons: vec![
            EnvironmentResetReason::InitialAssignment,
            EnvironmentResetReason::FailureRecovery,
        ],
    }
}

fn recovery_policy() -> EnvironmentRecoveryPolicy {
    EnvironmentRecoveryPolicy {
        resume_mode: EnvironmentResumeMode::ReplayCommittedTransitions,
        max_recoverable_failures: 3,
        cooldown_ms: 1_000,
        preserve_vector_slot: true,
        requires_operator_intervention_after: 3,
    }
}

fn environment_worker(
    environment_worker_id: &str,
    device_id: &str,
    status: EnvironmentWorkerState,
    vector_slot_count: u32,
) -> EnvironmentWorker {
    EnvironmentWorker {
        environment_worker_id: environment_worker_id.to_string(),
        environment_contract_id: "env-contract-1".to_string(),
        job_id: "job-env-1".to_string(),
        device_id: device_id.to_string(),
        role: RoleKind::Environment,
        worker_mode: EnvironmentWorkerMode::RemoteVectorized,
        status,
        vector_slot_count,
        active_episode_count: vector_slot_count,
        current_policy_version_id: Some("policy-v1".to_string()),
        last_reset_reason: Some(EnvironmentResetReason::InitialAssignment),
        last_failure_kind: None,
        last_error: None,
        last_heartbeat_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn replacement_failover(lost_device_id: &str, replacement_device_id: &str) -> FailoverDecision {
    FailoverDecision {
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Environment,
        failure_kind: RecoveryFailureKind::EnvironmentUnavailable,
        recovery_state: RecoveryState::Paused,
        role_state: RecoveryRoleState::CoolingDown,
        strategy: RegroupStrategy::Replace {
            lost_device_ids: vec![lost_device_id.to_string()],
            replacement_device_ids: vec![replacement_device_id.to_string()],
        },
        recovery: RecoveryStateMachineStatus {
            role: RoleKind::Environment,
            state: RecoveryRoleState::CoolingDown,
            failure_kind: RecoveryFailureKind::EnvironmentUnavailable,
            lost_device_id: Some(lost_device_id.to_string()),
            checkpoint_id: None,
        },
        pause: PausePlan {
            required: true,
            session_status: Some("paused".to_string()),
            work_queue_status: Some("recovery_blocked".to_string()),
            clear_lease: true,
            reason: Some("environment worker crash".to_string()),
        },
        resume: ResumePlan {
            mode: ResumeMode::Immediate,
            session_status: Some("resume_ready".to_string()),
            work_queue_status: Some("resume_ready".to_string()),
            next_state_owner_device_id: Some(replacement_device_id.to_string()),
        },
        stale_work: StaleWorkReclamationPlan {
            actions: vec![
                StaleWorkAction::ReleaseLease,
                StaleWorkAction::RequeueSegment,
            ],
            lease_ids_to_clear: vec!["lease:env-session-1".to_string()],
            segment_ids_to_requeue: vec!["segment-job-env-1".to_string()],
            transfer_ids_to_abort: Vec::new(),
        },
        checkpoint_fallback: CheckpointFallbackPlan {
            required: false,
            checkpoint_id: None,
            source_device_id: None,
            target_device_id: Some(replacement_device_id.to_string()),
            reason: None,
        },
        telemetry: RecoveryTelemetry {
            degraded: true,
            operator_visible_reason: "environment replacement required".to_string(),
            retry: RecoveryRetryStatus {
                attempt: 1,
                max_attempts: 3,
                next_retry_after_seconds: 30,
                cooldown_until: Some("2026-07-01T02:10:00Z".to_string()),
            },
            timeline: vec![RecoveryTimelineEvent {
                sequence: 1,
                state: RecoveryRoleState::CoolingDown,
                observed_at: "2026-07-01T01:10:00Z".to_string(),
                detail: "environment worker reassigned".to_string(),
            }],
        },
        updated_plan: None,
        target_group_id: Some("env-group-1".to_string()),
        target_segment_id: Some("segment-job-env-1".to_string()),
        target_participant_device_ids: vec![replacement_device_id.to_string()],
        transfer_source_device_id: Some(lost_device_id.to_string()),
        replica_updates: vec![DeviceStatusUpdate {
            device_id: lost_device_id.to_string(),
            status: "failed".to_string(),
            last_error: Some("worker crash".to_string()),
        }],
        role_group_updates: vec![DeviceStatusUpdate {
            device_id: replacement_device_id.to_string(),
            status: "joining".to_string(),
            last_error: None,
        }],
        reason: "environment failover replacement".to_string(),
    }
}

fn shrink_failover(lost_device_id: &str) -> FailoverDecision {
    FailoverDecision {
        strategy: RegroupStrategy::Shrink {
            removed_device_ids: vec![lost_device_id.to_string()],
        },
        resume: ResumePlan {
            mode: ResumeMode::Immediate,
            session_status: Some("resume_ready".to_string()),
            work_queue_status: Some("resume_ready".to_string()),
            next_state_owner_device_id: None,
        },
        checkpoint_fallback: CheckpointFallbackPlan {
            required: false,
            checkpoint_id: None,
            source_device_id: None,
            target_device_id: None,
            reason: None,
        },
        target_participant_device_ids: Vec::new(),
        transfer_source_device_id: Some(lost_device_id.to_string()),
        role_group_updates: Vec::new(),
        replica_updates: vec![DeviceStatusUpdate {
            device_id: lost_device_id.to_string(),
            status: "failed".to_string(),
            last_error: Some("worker crash".to_string()),
        }],
        reason: "environment failover shrink".to_string(),
        ..replacement_failover(lost_device_id, "unused-device")
    }
}

fn runtime_security() -> RuntimeSecuritySnapshot {
    RuntimeSecuritySnapshot {
        worker_trust: Some(WorkerTrustRecord {
            device_id: "device-a".to_string(),
            network_id: "net-1".to_string(),
            pool_id: Some("pool-env".to_string()),
            trust_tier: "privileged".to_string(),
            attestation_mode: "signed_heartbeat".to_string(),
            allow_public_peering: false,
            allow_untrusted_artifact_write: false,
            allowed_roles: vec!["environment".to_string()],
            allowed_workloads: vec!["rl_rollout".to_string()],
            verified_at: "2026-07-01T00:00:00Z".to_string(),
            expires_at: None,
        }),
        role_policies: vec![RolePermissionPolicyRecord {
            rule_id: "environment-role".to_string(),
            network_id: "net-1".to_string(),
            role: "environment".to_string(),
            allowed_capabilities: vec![
                "claim_role".to_string(),
                "write_artifact".to_string(),
                "manage_peers".to_string(),
            ],
            required_trust_tier: "standard".to_string(),
            allowed_workloads: vec!["rl_rollout".to_string()],
            allow_cross_pool_claims: false,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        artifact_policies: vec![ArtifactAccessPolicyRecord {
            policy_id: "env-replay-write".to_string(),
            network_id: "net-1".to_string(),
            resource_kind: "replay_trace".to_string(),
            resource_id: "replay-job-env-1".to_string(),
            access_mode: "write".to_string(),
            allowed_roles: vec!["environment".to_string()],
            allowed_device_ids: vec!["device-a".to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        peer_policies: vec![PeerConnectivityPolicyRecord {
            policy_id: "env-device-b-to-device-a".to_string(),
            network_id: "net-1".to_string(),
            source_device_id: "device-b".to_string(),
            target_device_id: "device-a".to_string(),
            direction: "one_way".to_string(),
            disposition: "allow".to_string(),
            reason: "environment failover".to_string(),
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
    }
}

fn worker_security(device_id: &str) -> RuntimeSecuritySnapshot {
    let mut security = runtime_security();
    security.worker_trust.as_mut().expect("trust").device_id = device_id.to_string();
    if let Some(policy) = security.artifact_policies.first_mut() {
        policy.allowed_device_ids = vec![device_id.to_string()];
    }
    security
}

fn environment_security_map(device_ids: &[&str]) -> BTreeMap<String, RuntimeSecuritySnapshot> {
    device_ids
        .iter()
        .map(|device_id| {
            let mut security = worker_security(device_id);
            security.peer_policies = device_ids
                .iter()
                .filter(|target_device_id| *target_device_id != device_id)
                .map(|target_device_id| PeerConnectivityPolicyRecord {
                    policy_id: format!("{device_id}-to-{target_device_id}"),
                    network_id: "net-1".to_string(),
                    source_device_id: device_id.to_string(),
                    target_device_id: target_device_id.to_string(),
                    direction: "one_way".to_string(),
                    disposition: "allow".to_string(),
                    reason: "environment failover".to_string(),
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                })
                .collect();
            (device_id.to_string(), security)
        })
        .collect()
}

fn replay_denied_security() -> BTreeMap<String, RuntimeSecuritySnapshot> {
    let mut security = worker_security("device-a");
    security.artifact_policies.clear();
    BTreeMap::from([("device-a".to_string(), security)])
}

fn peer_blocked_security() -> BTreeMap<String, RuntimeSecuritySnapshot> {
    let mut device_a = worker_security("device-a");
    device_a.peer_policies.clear();
    let mut device_b = worker_security("device-b");
    device_b.peer_policies.clear();
    BTreeMap::from([
        ("device-a".to_string(), device_a),
        ("device-b".to_string(), device_b),
    ])
}
