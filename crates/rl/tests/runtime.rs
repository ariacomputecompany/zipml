use std::collections::BTreeMap;

use rl::{
    BackendSession, BackendStartRequest, BackendUpdateRequest, BackendUpdateResult,
    RlLearnerRuntime, RlPersistedReplaySeed, RlRuntimeConfig, RlRuntimeError, RlRuntimeSeed,
    RlTrainerBackend,
};
use shared::{
    ArtifactAccessPolicyRecord, ArtifactShard, BackendContractDescriptor, CheckpointFallbackPlan,
    CheckpointFallbackReason, DeviceStatusUpdate, ExecutionGroupMember, ExecutionIslandClass,
    ExecutionPlan, ExecutionProtocolClass, ExecutionProviderKind, ExternalTrainerBackend,
    FailoverDecision, PausePlan, ProviderCompatibilityClass, RecoveryFailureKind,
    RecoveryRetryStatus, RecoveryRoleState, RecoveryState, RecoveryStateMachineStatus,
    RecoveryTelemetry, RecoveryTimelineEvent, RegroupStrategy, ReplayIntegrityStatus, ReplayTrace,
    ReplayTraceIndexRecord, ReplayTraceIngestionRecord, ReplayTraceState, ResumeMode, ResumePlan,
    RlActorStatus, RlActorVersionState, RlLearnWorkloadContract, RlLearnerPolicyMode,
    RlPolicyPublicationRecord, RlPolicyVersion, RlProvenanceBinding, RoleAssignment, RoleGroup,
    RoleKind, RolePermissionPolicyRecord, RuntimeFamily, RuntimeMode, RuntimeOwnershipMode,
    RuntimeSecuritySnapshot, StaleWorkAction, StaleWorkReclamationPlan, TrainingJob,
    TransportCapabilityTier, WorkSegment, WorkerTrustRecord, WorkloadKind,
};

#[derive(Default)]
struct RecordingBackend {
    started: u32,
    restored: u32,
    run_calls: u32,
    publish_calls: u32,
    started_device_ids: Vec<String>,
    fail_run_once: bool,
    fail_checkpoint_once: bool,
    fail_publish_once: bool,
}

impl RlTrainerBackend for RecordingBackend {
    fn backend_name(&self) -> &'static str {
        "recording-rl"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, RlRuntimeError> {
        self.started += 1;
        self.started_device_ids
            .push(request.identity.assignment.device_id.clone());
        Ok(BackendSession {
            session_id: format!("rl-session-{}", request.identity.job.job_id),
            backend_name: self.backend_name().to_string(),
        })
    }

    fn restore_checkpoint(
        &mut self,
        _session: &BackendSession,
        _checkpoint: &rl::RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        self.restored += 1;
        Ok(())
    }

    fn run_update(
        &mut self,
        _session: &BackendSession,
        request: &BackendUpdateRequest,
    ) -> Result<BackendUpdateResult, RlRuntimeError> {
        self.run_calls += 1;
        if self.fail_run_once {
            self.fail_run_once = false;
            return Err(RlRuntimeError::Backend(format!(
                "forced run failure for {}",
                request.update_id
            )));
        }
        Ok(BackendUpdateResult {
            committed_step: 512 + u64::from(self.run_calls),
            backend_state_reference: format!("backend-state-{}", request.target_policy_sequence),
            applied_replay_trace_ids: request
                .admitted_replays
                .iter()
                .map(|trace| trace.replay_trace_id.clone())
                .collect(),
        })
    }

    fn write_checkpoint(
        &mut self,
        _session: &BackendSession,
        _checkpoint: &rl::RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        if self.fail_checkpoint_once {
            self.fail_checkpoint_once = false;
            return Err(RlRuntimeError::Backend(
                "forced checkpoint writer failure".to_string(),
            ));
        }
        Ok(())
    }

    fn publish_policy(
        &mut self,
        _session: &BackendSession,
        _publication: &RlPolicyPublicationRecord,
    ) -> Result<(), RlRuntimeError> {
        self.publish_calls += 1;
        if self.fail_publish_once {
            self.fail_publish_once = false;
            return Err(RlRuntimeError::Backend(
                "forced policy publication failure".to_string(),
            ));
        }
        Ok(())
    }
}

#[test]
fn rl_runtime_commits_checkpoint_and_publishes_policy() {
    let backend = RecordingBackend::default();
    let mut runtime = build_runtime(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Async,
        false,
    )
    .expect("runtime should build");

    let report = runtime.run_update_cycle().expect("update cycle succeeds");

    assert_eq!(report.metrics.updates_committed, 1);
    assert_eq!(report.metrics.updates_published, 1);
    assert_eq!(report.metrics.checkpoints_written, 1);
    assert_eq!(
        report.status.active_phase,
        Some(shared::RlLearnerUpdatePhase::Published)
    );
    assert_eq!(
        report
            .publication
            .as_ref()
            .expect("publication")
            .policy
            .sequence,
        12
    );
    assert_eq!(
        report
            .checkpoint
            .as_ref()
            .expect("checkpoint")
            .applied_replay_trace_ids
            .len(),
        2
    );
    assert_eq!(
        report
            .checkpoint
            .as_ref()
            .expect("checkpoint")
            .record
            .parallelism_layout,
        Some(shared::ParallelismLayout::single_process())
    );
    assert_eq!(
        report
            .checkpoint
            .as_ref()
            .expect("checkpoint")
            .record
            .restore_compatibility,
        Some(shared::CheckpointRestoreCompatibility::fixed_layout_only())
    );
}

#[test]
fn rl_runtime_blocks_sync_mode_when_replay_is_stale() {
    let backend = RecordingBackend::default();
    let mut runtime = build_runtime(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Sync,
        true,
    )
    .expect("runtime should build");

    let report = runtime
        .run_update_cycle()
        .expect("blocked update still reports");

    assert_eq!(
        report.blocked_reason,
        Some(shared::RlLearnerBlockedReason::PolicyLagExceeded)
    );
    assert!(report.commit.is_none());
    assert_eq!(report.metrics.blocked_updates, 1);
}

#[test]
fn rl_runtime_blocks_hybrid_mode_without_current_policy_anchor() {
    let backend = RecordingBackend::default();
    let mut runtime = build_runtime_with_replay_sequences(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Hybrid,
        &[10, 10],
        &[11],
    )
    .expect("runtime should build");

    let report = runtime
        .run_update_cycle()
        .expect("blocked hybrid update still reports");

    assert_eq!(
        report.blocked_reason,
        Some(shared::RlLearnerBlockedReason::PolicyLagExceeded)
    );
    assert_eq!(
        report.admitted_lagged_replay_trace_ids,
        vec!["replay-a".to_string(), "replay-b".to_string()]
    );
    assert!(report.commit.is_none());
    assert_eq!(report.metrics.blocked_updates, 1);
}

#[test]
fn rl_runtime_hybrid_mode_admits_current_policy_anchor_before_lagged_replay() {
    let backend = RecordingBackend::default();
    let mut runtime = build_runtime_with_replay_sequences(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Hybrid,
        &[11, 10],
        &[11],
    )
    .expect("runtime should build");

    let report = runtime.run_update_cycle().expect("hybrid update succeeds");

    assert_eq!(report.metrics.updates_committed, 1);
    assert_eq!(
        report.admitted_replay_trace_ids,
        vec!["replay-a".to_string(), "replay-b".to_string()]
    );
    assert_eq!(
        report.admitted_lagged_replay_trace_ids,
        vec!["replay-b".to_string()]
    );
    assert_eq!(
        report
            .checkpoint
            .as_ref()
            .expect("checkpoint")
            .applied_replay_trace_ids,
        vec!["replay-a".to_string(), "replay-b".to_string()]
    );
}

#[test]
fn rl_runtime_restart_resumes_from_checkpoint_after_publish_failure() {
    let backend = RecordingBackend {
        fail_publish_once: true,
        ..Default::default()
    };
    let mut runtime = build_runtime(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Async,
        false,
    )
    .expect("runtime should build");

    let failure = runtime
        .run_update_cycle()
        .expect_err("first publish should fail");
    assert!(failure
        .to_string()
        .contains("forced policy publication failure"));

    runtime
        .restart_from_interruption()
        .expect("restart should resume from checkpoint");
    let report = runtime.run_update_cycle().expect("publish retry succeeds");

    assert_eq!(runtime.backend_mut().run_calls, 1);
    assert_eq!(runtime.backend_mut().restored, 1);
    assert_eq!(runtime.backend_mut().publish_calls, 2);
    assert_eq!(report.metrics.restarts, 1);
    assert_eq!(report.metrics.updates_published, 1);
}

#[test]
fn rl_runtime_reports_actor_loss_and_future_policy_skew() {
    let backend = RecordingBackend::default();
    let mut runtime = build_runtime_with_actor_states(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Async,
        &[11, 10],
        vec![
            RlActorVersionState {
                device_id: "device-actor-1".to_string(),
                status: RlActorStatus::Lost,
                policy: sample_policy_version(8),
            },
            RlActorVersionState {
                device_id: "device-actor-2".to_string(),
                status: RlActorStatus::Healthy,
                policy: sample_policy_version(13),
            },
        ],
    )
    .expect("runtime should build");

    let report = runtime.run_update_cycle().expect("report should build");

    assert_eq!(report.status.lost_actor_count, 1);
    assert_eq!(
        report.status.actors_exceeding_lag_budget,
        vec!["device-actor-1".to_string()]
    );
    assert_eq!(
        report.status.future_policy_actor_device_ids,
        vec!["device-actor-2".to_string()]
    );
}

#[test]
fn rl_runtime_restart_rebuilds_from_replay_after_checkpoint_failure() {
    let backend = RecordingBackend {
        fail_checkpoint_once: true,
        ..Default::default()
    };
    let mut runtime = build_runtime(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Async,
        false,
    )
    .expect("runtime should build");

    let failure = runtime
        .run_update_cycle()
        .expect_err("checkpoint write should fail");
    assert!(failure
        .to_string()
        .contains("forced checkpoint writer failure"));

    runtime
        .restart_from_interruption()
        .expect("restart should rebuild from replay");
    let report = runtime
        .run_update_cycle()
        .expect("replayed update succeeds");

    assert_eq!(runtime.backend_mut().run_calls, 2);
    assert_eq!(runtime.backend_mut().restored, 0);
    assert_eq!(report.metrics.restarts, 1);
    assert_eq!(report.metrics.updates_committed, 1);
}

#[test]
fn rl_runtime_failover_reassigns_learner_and_restores_checkpoint() {
    let backend = RecordingBackend {
        fail_publish_once: true,
        ..Default::default()
    };
    let mut runtime = build_runtime(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Async,
        false,
    )
    .expect("runtime should build");

    let failure = runtime
        .run_update_cycle()
        .expect_err("first publish should fail and leave a checkpoint");
    assert!(failure
        .to_string()
        .contains("forced policy publication failure"));

    runtime
        .apply_failover_decision(&learner_failover_decision(
            "device-1",
            "device-2",
            "job-rl-1-rl-ckpt-000513",
        ))
        .expect("failover should reassign learner");
    let report = runtime
        .run_update_cycle()
        .expect("reassigned learner resumes");

    assert_eq!(runtime.backend_mut().started_device_ids.len(), 2);
    assert_eq!(runtime.backend_mut().started_device_ids[0], "device-1");
    assert_eq!(runtime.backend_mut().started_device_ids[1], "device-2");
    assert_eq!(runtime.backend_mut().restored, 1);
    assert_eq!(report.metrics.restarts, 1);
    assert_eq!(report.metrics.updates_published, 1);
}

#[test]
fn rl_runtime_failover_requires_checkpoint_for_transfer_resume() {
    let backend = RecordingBackend {
        fail_run_once: true,
        ..Default::default()
    };
    let mut runtime = build_runtime(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Async,
        false,
    )
    .expect("runtime should build");

    let failure = runtime
        .run_update_cycle()
        .expect_err("run failure should interrupt before checkpoint");
    assert!(failure.to_string().contains("forced run failure"));

    let error = runtime
        .apply_failover_decision(&learner_failover_decision(
            "device-1",
            "device-2",
            "job-rl-1-rl-ckpt-000513",
        ))
        .expect_err("checkpoint transfer without durable checkpoint must fail");
    assert!(matches!(error, RlRuntimeError::MissingRecoveryCheckpoint));
}

#[test]
fn rl_runtime_rejects_unsupported_cpu_provider() {
    let backend = RecordingBackend::default();
    let result = build_runtime(
        backend,
        ExecutionProviderKind::Cpu,
        RlLearnerPolicyMode::Async,
        false,
    );
    let error = match result {
        Ok(_) => panic!("cpu runtime should be rejected"),
        Err(error) => error,
    };

    assert!(matches!(error, RlRuntimeError::UnsupportedProvider { .. }));
}

#[test]
fn rl_runtime_builds_from_persisted_replay_state() {
    let backend = RecordingBackend::default();
    let runtime = build_runtime_from_persisted_state(
        backend,
        ExecutionProviderKind::Mps,
        RlLearnerPolicyMode::Async,
    )
    .expect("runtime should build from persisted replay state");
    let mut runtime = runtime;

    let report = runtime
        .run_update_cycle()
        .expect("persisted update cycle succeeds");

    assert_eq!(report.metrics.updates_committed, 1);
    assert_eq!(
        report.admitted_replay_trace_ids,
        vec!["replay-a".to_string(), "replay-b".to_string()]
    );
}

#[test]
fn rl_runtime_rejects_persisted_replay_without_actor_binding() {
    let backend = RecordingBackend::default();
    let (job, contract, assignment) =
        persisted_identity(ExecutionProviderKind::Mps, RlLearnerPolicyMode::Async);
    let replay_a = sample_replay_trace("replay-a", "actor-model-v11");
    let replay_b = sample_replay_trace("replay-b", "actor-model-v11");

    let error = match RlLearnerRuntime::from_persisted_replay_state(
        RlPersistedReplaySeed {
            job,
            assignment,
            contract,
            replay_traces: vec![replay_a.clone(), replay_b.clone()],
            replay_ingestions: vec![
                sample_replay_ingestion(&replay_a),
                sample_replay_ingestion(&replay_b),
            ],
            replay_indexes: vec![
                sample_replay_index(&replay_a),
                sample_replay_index(&replay_b),
            ],
            replay_actor_bindings: BTreeMap::from([(
                "replay-a".to_string(),
                RlActorVersionState {
                    device_id: "device-actor-1".to_string(),
                    status: RlActorStatus::Healthy,
                    policy: sample_policy_version(11),
                },
            )]),
            actor_states: vec![RlActorVersionState {
                device_id: "device-actor-1".to_string(),
                status: RlActorStatus::Healthy,
                policy: sample_policy_version(11),
            }],
            observed_at: "2026-07-01T00:04:00Z".to_string(),
            security: runtime_security(),
        },
        RlRuntimeConfig::default(),
        backend,
    ) {
        Ok(_) => panic!("missing replay actor binding should fail"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        RlRuntimeError::MissingReplayActorBinding { .. }
    ));
}

#[test]
fn rl_runtime_rejects_corrupt_persisted_replay_state() {
    let backend = RecordingBackend::default();
    let (job, contract, assignment) =
        persisted_identity(ExecutionProviderKind::Mps, RlLearnerPolicyMode::Async);
    let replay_a = sample_replay_trace("replay-a", "actor-model-v11");
    let replay_b = sample_replay_trace("replay-b", "actor-model-v11");

    let error = match RlLearnerRuntime::from_persisted_replay_state(
        RlPersistedReplaySeed {
            job,
            assignment,
            contract,
            replay_traces: vec![replay_a.clone(), replay_b.clone()],
            replay_ingestions: vec![
                sample_replay_ingestion(&replay_a),
                sample_replay_ingestion(&replay_b),
            ],
            replay_indexes: vec![
                sample_replay_index(&replay_a),
                ReplayTraceIndexRecord {
                    integrity_status: ReplayIntegrityStatus::Corrupt,
                    state: ReplayTraceState::Quarantined,
                    ..sample_replay_index(&replay_b)
                },
            ],
            replay_actor_bindings: BTreeMap::from([
                (
                    "replay-a".to_string(),
                    RlActorVersionState {
                        device_id: "device-actor-1".to_string(),
                        status: RlActorStatus::Healthy,
                        policy: sample_policy_version(11),
                    },
                ),
                (
                    "replay-b".to_string(),
                    RlActorVersionState {
                        device_id: "device-actor-2".to_string(),
                        status: RlActorStatus::Healthy,
                        policy: sample_policy_version(11),
                    },
                ),
            ]),
            actor_states: vec![
                RlActorVersionState {
                    device_id: "device-actor-1".to_string(),
                    status: RlActorStatus::Healthy,
                    policy: sample_policy_version(11),
                },
                RlActorVersionState {
                    device_id: "device-actor-2".to_string(),
                    status: RlActorStatus::Healthy,
                    policy: sample_policy_version(11),
                },
            ],
            observed_at: "2026-07-01T00:04:00Z".to_string(),
            security: runtime_security(),
        },
        RlRuntimeConfig::default(),
        backend,
    ) {
        Ok(_) => panic!("corrupt replay should fail"),
        Err(error) => error,
    };

    assert!(matches!(error, RlRuntimeError::ReplayIndexNotReady { .. }));
}

#[test]
fn rl_runtime_rejects_replay_without_security_grant() {
    let backend = RecordingBackend::default();
    let learner_policy = sample_policy_version(11);
    let replay_a = sample_replay_trace("replay-a", "actor-model-v11");
    let replay_b = sample_replay_trace("replay-b", "actor-model-v11");
    let job = TrainingJob {
        job_id: "job-rl-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        runtime_family: RuntimeFamily::Rl,
        runtime_mode: RuntimeMode::AsyncTrain,
        ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
        trainer_backend: ExternalTrainerBackend::ZipmlNative,
        status: "queued".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        dataset_shard_ids: Vec::new(),
        replay_trace_ids: vec![
            replay_a.replay_trace_id.clone(),
            replay_b.replay_trace_id.clone(),
        ],
        required_roles: vec![RoleKind::Learner],
        target_global_batch_size: 16,
        target_micro_batch_size: 4,
        gradient_accumulation_steps: 4,
        max_steps: None,
        max_samples: None,
        created_at: "2026-07-01T00:00:00Z".to_string(),
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let contract = RlLearnWorkloadContract {
        job_id: job.job_id.clone(),
        workload_kind: WorkloadKind::RlLearn,
        policy_mode: RlLearnerPolicyMode::Async,
        learner_policy,
        target_policy_sequence: 12,
        replay_filter: shared::RlReplayFilterPolicy {
            max_policy_lag: 2,
            max_trace_age_seconds: Some(300),
            reject_future_policy: true,
            require_reference_model_match: true,
            require_reward_model_match: true,
            require_verifier_model_match: true,
            reject_unhealthy_actors: true,
        },
        provenance: RlProvenanceBinding {
            expected_reference_model_version_id: Some("reference-v1".to_string()),
            expected_reward_model_version_id: Some("reward-v1".to_string()),
            expected_verifier_model_version_id: Some("verifier-v1".to_string()),
        },
        stale_replay_correction: shared::RlStaleReplayCorrectionPolicy::default(),
        publication: shared::RlPublicationPolicy::default(),
        recovery: shared::RlRecoveryPolicy::default(),
    };
    let assignment = learner_assignment(
        ExecutionProviderKind::Mps,
        job.replay_trace_ids.clone(),
        job.workload_kind,
        job.job_id.clone(),
        job.network_id.clone(),
    );
    let mut security = runtime_security();
    security.artifact_policies.clear();

    let error = match RlLearnerRuntime::new(
        RlRuntimeSeed {
            job,
            assignment,
            contract,
            replay_catalog: vec![replay_a.clone(), replay_b.clone()],
            replay_candidates: vec![
                shared::RlReplayCandidate {
                    replay_trace: replay_a,
                    actor_policy: sample_policy_version(11),
                    actor_status: RlActorStatus::Healthy,
                    trace_age_seconds: Some(30),
                },
                shared::RlReplayCandidate {
                    replay_trace: replay_b,
                    actor_policy: sample_policy_version(11),
                    actor_status: RlActorStatus::Healthy,
                    trace_age_seconds: Some(40),
                },
            ],
            actor_states: vec![RlActorVersionState {
                device_id: "device-actor-1".to_string(),
                status: RlActorStatus::Healthy,
                policy: sample_policy_version(11),
            }],
            security,
        },
        RlRuntimeConfig::default(),
        backend,
    ) {
        Ok(_) => panic!("replay access should deny without grant"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        RlRuntimeError::SecurityDenied {
            action: shared::SensitiveActionKind::ReadReplayTrace,
            ..
        }
    ));
}

fn build_runtime(
    backend: RecordingBackend,
    provider: ExecutionProviderKind,
    policy_mode: RlLearnerPolicyMode,
    stale_replay: bool,
) -> Result<RlLearnerRuntime<RecordingBackend>, RlRuntimeError> {
    let replay_sequence = if stale_replay { 10 } else { 11 };
    build_runtime_with_replay_sequences(
        backend,
        provider,
        policy_mode,
        &[replay_sequence, replay_sequence],
        &[11],
    )
}

fn build_runtime_with_replay_sequences(
    backend: RecordingBackend,
    provider: ExecutionProviderKind,
    policy_mode: RlLearnerPolicyMode,
    replay_sequences: &[u64],
    actor_sequences: &[u64],
) -> Result<RlLearnerRuntime<RecordingBackend>, RlRuntimeError> {
    let replay_a = sample_replay_trace("replay-a", "actor-model-v11");
    let replay_b = sample_replay_trace("replay-b", "actor-model-v11");
    let replay_candidates = vec![
        shared::RlReplayCandidate {
            replay_trace: replay_a.clone(),
            actor_policy: sample_policy_version(replay_sequences[0]),
            actor_status: RlActorStatus::Healthy,
            trace_age_seconds: Some(30),
        },
        shared::RlReplayCandidate {
            replay_trace: replay_b.clone(),
            actor_policy: sample_policy_version(replay_sequences[1]),
            actor_status: RlActorStatus::Healthy,
            trace_age_seconds: Some(40),
        },
    ];
    let actor_states = actor_sequences
        .iter()
        .enumerate()
        .map(|(idx, sequence)| RlActorVersionState {
            device_id: format!("device-actor-{}", idx + 1),
            status: RlActorStatus::Healthy,
            policy: sample_policy_version(*sequence),
        })
        .collect();

    build_runtime_with_actor_states_and_candidates(
        backend,
        provider,
        policy_mode,
        vec![replay_a, replay_b],
        replay_candidates,
        actor_states,
    )
}

fn build_runtime_with_actor_states(
    backend: RecordingBackend,
    provider: ExecutionProviderKind,
    policy_mode: RlLearnerPolicyMode,
    replay_sequences: &[u64],
    actor_states: Vec<RlActorVersionState>,
) -> Result<RlLearnerRuntime<RecordingBackend>, RlRuntimeError> {
    let replay_a = sample_replay_trace("replay-a", "actor-model-v11");
    let replay_b = sample_replay_trace("replay-b", "actor-model-v11");
    let replay_candidates = vec![
        shared::RlReplayCandidate {
            replay_trace: replay_a.clone(),
            actor_policy: sample_policy_version(replay_sequences[0]),
            actor_status: RlActorStatus::Healthy,
            trace_age_seconds: Some(30),
        },
        shared::RlReplayCandidate {
            replay_trace: replay_b.clone(),
            actor_policy: sample_policy_version(replay_sequences[1]),
            actor_status: RlActorStatus::Healthy,
            trace_age_seconds: Some(40),
        },
    ];

    build_runtime_with_actor_states_and_candidates(
        backend,
        provider,
        policy_mode,
        vec![replay_a, replay_b],
        replay_candidates,
        actor_states,
    )
}

fn build_runtime_with_actor_states_and_candidates(
    backend: RecordingBackend,
    provider: ExecutionProviderKind,
    policy_mode: RlLearnerPolicyMode,
    replay_catalog: Vec<ReplayTrace>,
    replay_candidates: Vec<shared::RlReplayCandidate>,
    actor_states: Vec<RlActorVersionState>,
) -> Result<RlLearnerRuntime<RecordingBackend>, RlRuntimeError> {
    let learner_policy = sample_policy_version(11);
    let replay_trace_ids = replay_catalog
        .iter()
        .map(|trace| trace.replay_trace_id.clone())
        .collect::<Vec<_>>();
    let job = TrainingJob {
        job_id: "job-rl-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        runtime_family: RuntimeFamily::Rl,
        runtime_mode: RuntimeMode::AsyncTrain,
        ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
        trainer_backend: ExternalTrainerBackend::ZipmlNative,
        status: "queued".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        dataset_shard_ids: Vec::new(),
        replay_trace_ids: replay_trace_ids.clone(),
        required_roles: vec![RoleKind::Learner],
        target_global_batch_size: 16,
        target_micro_batch_size: 4,
        gradient_accumulation_steps: 4,
        max_steps: None,
        max_samples: None,
        created_at: "2026-07-01T00:00:00Z".to_string(),
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let contract = RlLearnWorkloadContract {
        job_id: job.job_id.clone(),
        workload_kind: WorkloadKind::RlLearn,
        policy_mode,
        learner_policy,
        target_policy_sequence: 12,
        replay_filter: shared::RlReplayFilterPolicy {
            max_policy_lag: if policy_mode == RlLearnerPolicyMode::Sync {
                0
            } else {
                2
            },
            max_trace_age_seconds: Some(300),
            reject_future_policy: true,
            require_reference_model_match: true,
            require_reward_model_match: true,
            require_verifier_model_match: true,
            reject_unhealthy_actors: true,
        },
        provenance: RlProvenanceBinding {
            expected_reference_model_version_id: Some("reference-v1".to_string()),
            expected_reward_model_version_id: Some("reward-v1".to_string()),
            expected_verifier_model_version_id: Some("verifier-v1".to_string()),
        },
        stale_replay_correction: shared::RlStaleReplayCorrectionPolicy::default(),
        publication: shared::RlPublicationPolicy::default(),
        recovery: shared::RlRecoveryPolicy::default(),
    };
    let assignment = learner_assignment(
        provider,
        replay_trace_ids,
        job.workload_kind,
        job.job_id.clone(),
        job.network_id.clone(),
    );

    RlLearnerRuntime::new(
        RlRuntimeSeed {
            job,
            assignment,
            contract,
            replay_catalog,
            replay_candidates,
            actor_states,
            security: runtime_security(),
        },
        RlRuntimeConfig::default(),
        backend,
    )
}

fn build_runtime_from_persisted_state(
    backend: RecordingBackend,
    provider: ExecutionProviderKind,
    policy_mode: RlLearnerPolicyMode,
) -> Result<RlLearnerRuntime<RecordingBackend>, RlRuntimeError> {
    let (job, contract, assignment) = persisted_identity(provider, policy_mode);
    let replay_a = sample_replay_trace("replay-a", "actor-model-v11");
    let replay_b = sample_replay_trace("replay-b", "actor-model-v11");
    let binding = RlActorVersionState {
        device_id: "device-actor-1".to_string(),
        status: RlActorStatus::Healthy,
        policy: sample_policy_version(11),
    };

    RlLearnerRuntime::from_persisted_replay_state(
        RlPersistedReplaySeed {
            job,
            assignment,
            contract,
            replay_traces: vec![replay_a.clone(), replay_b.clone()],
            replay_ingestions: vec![
                sample_replay_ingestion(&replay_a),
                sample_replay_ingestion(&replay_b),
            ],
            replay_indexes: vec![
                sample_replay_index(&replay_a),
                sample_replay_index(&replay_b),
            ],
            replay_actor_bindings: BTreeMap::from([
                ("replay-a".to_string(), binding.clone()),
                ("replay-b".to_string(), binding),
            ]),
            actor_states: vec![RlActorVersionState {
                device_id: "device-actor-1".to_string(),
                status: RlActorStatus::Healthy,
                policy: sample_policy_version(11),
            }],
            observed_at: "2026-07-01T00:04:00Z".to_string(),
            security: runtime_security(),
        },
        RlRuntimeConfig::default(),
        backend,
    )
}

fn persisted_identity(
    provider: ExecutionProviderKind,
    policy_mode: RlLearnerPolicyMode,
) -> (TrainingJob, RlLearnWorkloadContract, RoleAssignment) {
    let learner_policy = sample_policy_version(11);
    let replay_trace_ids = vec!["replay-a".to_string(), "replay-b".to_string()];
    let job = TrainingJob {
        job_id: "job-rl-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        runtime_family: RuntimeFamily::Rl,
        runtime_mode: RuntimeMode::AsyncTrain,
        ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
        trainer_backend: ExternalTrainerBackend::ZipmlNative,
        status: "queued".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        dataset_shard_ids: Vec::new(),
        replay_trace_ids: replay_trace_ids.clone(),
        required_roles: vec![RoleKind::Learner],
        target_global_batch_size: 16,
        target_micro_batch_size: 4,
        gradient_accumulation_steps: 4,
        max_steps: None,
        max_samples: None,
        created_at: "2026-07-01T00:00:00Z".to_string(),
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let contract = RlLearnWorkloadContract {
        job_id: job.job_id.clone(),
        workload_kind: WorkloadKind::RlLearn,
        policy_mode,
        learner_policy,
        target_policy_sequence: 12,
        replay_filter: shared::RlReplayFilterPolicy {
            max_policy_lag: 2,
            max_trace_age_seconds: Some(300),
            reject_future_policy: true,
            require_reference_model_match: true,
            require_reward_model_match: true,
            require_verifier_model_match: true,
            reject_unhealthy_actors: true,
        },
        provenance: RlProvenanceBinding {
            expected_reference_model_version_id: Some("reference-v1".to_string()),
            expected_reward_model_version_id: Some("reward-v1".to_string()),
            expected_verifier_model_version_id: Some("verifier-v1".to_string()),
        },
        stale_replay_correction: shared::RlStaleReplayCorrectionPolicy::default(),
        publication: shared::RlPublicationPolicy::default(),
        recovery: shared::RlRecoveryPolicy::default(),
    };
    let assignment = learner_assignment(
        provider,
        replay_trace_ids,
        job.workload_kind,
        job.job_id.clone(),
        job.network_id.clone(),
    );
    (job, contract, assignment)
}

fn sample_replay_trace(replay_trace_id: &str, actor_model_version_id: &str) -> ReplayTrace {
    ReplayTrace {
        replay_trace_id: replay_trace_id.to_string(),
        job_id: "job-rl-1".to_string(),
        rollout_session_id: "rollout-1".to_string(),
        actor_model_version_id: actor_model_version_id.to_string(),
        reference_model_version_id: Some("reference-v1".to_string()),
        reward_model_version_id: Some("reward-v1".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        rollout_engine_id: "actor-engine".to_string(),
        rollout_backend: "zipml-rollout-test-fixture".to_string(),
        rollout_backend_version: "0.1.0".to_string(),
        precision_recipe: "bf16".to_string(),
        determinism_mode: shared::RolloutDeterminismMode::Deterministic,
        max_logprob_drift_micros: 0,
        parity_mitigation: shared::RolloutParityMitigation::Reject,
        routing_provenance: shared::RolloutRoutingProvenance::default(),
        sample_count: 128,
        token_count: 4096,
        storage_uri: format!("s3://zipml/replay/{replay_trace_id}.jsonl"),
        content_hash: format!("sha256:{replay_trace_id}"),
        created_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn sample_replay_ingestion(trace: &ReplayTrace) -> ReplayTraceIngestionRecord {
    ReplayTraceIngestionRecord {
        ingestion_id: format!("ingest-{}", trace.replay_trace_id),
        replay_trace_id: trace.replay_trace_id.clone(),
        job_id: trace.job_id.clone(),
        state: ReplayTraceState::Ready,
        integrity_status: ReplayIntegrityStatus::Verified,
        sample_count: trace.sample_count,
        token_count: trace.token_count,
        actor_model_version_id: trace.actor_model_version_id.clone(),
        reference_model_version_id: trace.reference_model_version_id.clone(),
        reward_model_version_id: trace.reward_model_version_id.clone(),
        content_hash: trace.content_hash.clone(),
        storage_uri: trace.storage_uri.clone(),
        indexed_at: Some("2026-07-01T00:03:00Z".to_string()),
        created_at: "2026-07-01T00:02:00Z".to_string(),
        updated_at: "2026-07-01T00:03:00Z".to_string(),
    }
}

fn sample_replay_index(trace: &ReplayTrace) -> ReplayTraceIndexRecord {
    ReplayTraceIndexRecord {
        index_id: format!("index-{}", trace.replay_trace_id),
        replay_trace_id: trace.replay_trace_id.clone(),
        job_id: trace.job_id.clone(),
        state: ReplayTraceState::Ready,
        integrity_status: ReplayIntegrityStatus::Verified,
        actor_model_version_id: trace.actor_model_version_id.clone(),
        reference_model_version_id: trace.reference_model_version_id.clone(),
        reward_model_version_id: trace.reward_model_version_id.clone(),
        sample_count: trace.sample_count,
        token_count: trace.token_count,
        content_hash: trace.content_hash.clone(),
        dedup_key: format!("{}:{}", trace.job_id, trace.content_hash),
        created_at: "2026-07-01T00:03:00Z".to_string(),
    }
}

fn sample_policy_version(sequence: u64) -> RlPolicyVersion {
    RlPolicyVersion {
        publication_id: format!("pub-{sequence}"),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        sequence,
        published_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn learner_assignment(
    provider: ExecutionProviderKind,
    replay_trace_ids: Vec<String>,
    workload_kind: WorkloadKind,
    job_id: String,
    network_id: String,
) -> RoleAssignment {
    let contract = BackendContractDescriptor::for_provider(provider);
    let group = RoleGroup {
        group_id: "group-1".to_string(),
        execution_island_id: "island-1".to_string(),
        workload_kind,
        role: RoleKind::Learner,
        model_family: "llama".to_string(),
        compatibility_class: match provider {
            ExecutionProviderKind::Cpu => ProviderCompatibilityClass::CpuPortable,
            ExecutionProviderKind::Mps => ProviderCompatibilityClass::MpsFastPath,
            ExecutionProviderKind::Cuda => ProviderCompatibilityClass::CudaFastPath,
            ExecutionProviderKind::Rocm => ProviderCompatibilityClass::RocmFastPath,
        },
        backend_contract_hash: Some(contract.contract_hash.clone()),
        fast_path_eligible: true,
        protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
        island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
        transport_tier: TransportCapabilityTier::DirectPreferred,
        total_capacity_units: 1,
        members: vec![ExecutionGroupMember {
            device_id: "device-1".to_string(),
            peer_id: "peer-1".to_string(),
            ring_position: 0,
            status: "ready".to_string(),
            contributed_memory: 64 * 1024 * 1024 * 1024,
            artifact_shard: ArtifactShard {
                artifact_family: "model".to_string(),
                shard_key: "primary".to_string(),
                estimated_memory: 24 * 1024 * 1024 * 1024,
            },
            shard_worker_position: 0,
            shard_total_workers: 1,
            left_neighbor: "peer-1".to_string(),
            right_neighbor: "peer-1".to_string(),
            connectivity_state: None,
            listen_addrs: Vec::new(),
            direct_candidates: Vec::new(),
            assigned_capacity_units: 1,
            backend_contract: contract,
            supported_roles: vec![RoleKind::Learner],
            throughput_multiplier: None,
            observed_tokens_per_second: None,
            observed_deferred_ratio: None,
            observed_fill_ratio: None,
            instability_score: None,
        }],
        peer_punch_plans: Vec::new(),
    };
    let segment = WorkSegment {
        segment_id: "segment-1".to_string(),
        session_id: "session-1".to_string(),
        role_group_id: group.group_id.clone(),
        execution_island_id: group.execution_island_id.clone(),
        workload_kind,
        role: RoleKind::Learner,
        model_version_id: "model-v1".to_string(),
        dataset_shard_ids: Vec::new(),
        replay_trace_ids,
        participant_device_ids: vec!["device-1".to_string()],
    };

    RoleAssignment {
        assignment_id: "assignment-1".to_string(),
        job_id,
        network_id,
        device_id: "device-1".to_string(),
        workload_kind,
        role: RoleKind::Learner,
        execution_plan: ExecutionPlan {
            plan_id: "plan-1".to_string(),
            runtime_mode: RuntimeMode::AsyncTrain,
            role_groups: vec![group],
            auxiliary_groups: Vec::new(),
            segments: vec![segment.clone()],
            initial_segment_id: segment.segment_id.clone(),
        },
        active_segment: segment,
    }
}

fn learner_failover_decision(
    lost_device_id: &str,
    replacement_device_id: &str,
    checkpoint_id: &str,
) -> FailoverDecision {
    FailoverDecision {
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        failure_kind: RecoveryFailureKind::RuntimeRestart,
        recovery_state: RecoveryState::Paused,
        role_state: RecoveryRoleState::AwaitingCheckpoint,
        strategy: RegroupStrategy::Replace {
            lost_device_ids: vec![lost_device_id.to_string()],
            replacement_device_ids: vec![replacement_device_id.to_string()],
        },
        recovery: RecoveryStateMachineStatus {
            role: RoleKind::Learner,
            state: RecoveryRoleState::AwaitingCheckpoint,
            failure_kind: RecoveryFailureKind::RuntimeRestart,
            lost_device_id: Some(lost_device_id.to_string()),
            checkpoint_id: Some(checkpoint_id.to_string()),
        },
        pause: PausePlan {
            required: true,
            session_status: Some("paused".to_string()),
            work_queue_status: Some("recovery_blocked".to_string()),
            clear_lease: true,
            reason: Some("learner restarted during policy publish".to_string()),
        },
        resume: ResumePlan {
            mode: ResumeMode::RequiresCheckpointTransfer,
            session_status: Some("resume_ready".to_string()),
            work_queue_status: Some("awaiting_checkpoint_restore".to_string()),
            next_state_owner_device_id: Some(replacement_device_id.to_string()),
        },
        stale_work: StaleWorkReclamationPlan {
            actions: vec![
                StaleWorkAction::ReleaseLease,
                StaleWorkAction::ResetBatchWindow,
            ],
            lease_ids_to_clear: vec!["lease:session-1".to_string()],
            segment_ids_to_requeue: vec!["segment-1".to_string()],
            transfer_ids_to_abort: vec!["transfer:session-1".to_string()],
        },
        checkpoint_fallback: CheckpointFallbackPlan {
            required: true,
            checkpoint_id: Some(checkpoint_id.to_string()),
            source_device_id: Some(lost_device_id.to_string()),
            target_device_id: Some(replacement_device_id.to_string()),
            reason: Some(CheckpointFallbackReason::LiveStateUnavailable),
        },
        telemetry: RecoveryTelemetry {
            degraded: true,
            operator_visible_reason: "learner failover to replacement owner".to_string(),
            retry: RecoveryRetryStatus {
                attempt: 1,
                max_attempts: 3,
                next_retry_after_seconds: 30,
                cooldown_until: Some("2026-07-01T02:00:00Z".to_string()),
            },
            timeline: vec![RecoveryTimelineEvent {
                sequence: 1,
                state: RecoveryRoleState::AwaitingCheckpoint,
                observed_at: "2026-07-01T01:30:00Z".to_string(),
                detail: "checkpoint transfer required for learner replacement".to_string(),
            }],
        },
        updated_plan: None,
        target_group_id: Some("group-1".to_string()),
        target_segment_id: Some("segment-1".to_string()),
        target_participant_device_ids: vec![replacement_device_id.to_string()],
        transfer_source_device_id: Some(lost_device_id.to_string()),
        replica_updates: vec![DeviceStatusUpdate {
            device_id: lost_device_id.to_string(),
            status: "failed".to_string(),
            last_error: Some("runtime restart".to_string()),
        }],
        role_group_updates: vec![DeviceStatusUpdate {
            device_id: replacement_device_id.to_string(),
            status: "joining".to_string(),
            last_error: None,
        }],
        reason: "learner runtime failover".to_string(),
    }
}

fn runtime_security() -> RuntimeSecuritySnapshot {
    RuntimeSecuritySnapshot {
        worker_trust: Some(WorkerTrustRecord {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            pool_id: Some("pool-a".to_string()),
            trust_tier: "privileged".to_string(),
            attestation_mode: "signed_heartbeat".to_string(),
            allow_public_peering: false,
            allow_untrusted_artifact_write: true,
            allowed_roles: vec!["learner".to_string()],
            allowed_workloads: vec!["rl_learn".to_string()],
            verified_at: "2026-07-01T00:00:00Z".to_string(),
            expires_at: None,
        }),
        role_policies: vec![RolePermissionPolicyRecord {
            rule_id: "rl-learner-security".to_string(),
            network_id: "net-1".to_string(),
            role: "learner".to_string(),
            allowed_capabilities: vec![
                "claim_role".to_string(),
                "read_replay".to_string(),
                "read_artifact".to_string(),
                "write_artifact".to_string(),
            ],
            required_trust_tier: "standard".to_string(),
            allowed_workloads: vec!["rl_learn".to_string()],
            allow_cross_pool_claims: false,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        artifact_policies: vec![
            ArtifactAccessPolicyRecord {
                policy_id: "replay-a-read".to_string(),
                network_id: "net-1".to_string(),
                resource_kind: "replay_trace".to_string(),
                resource_id: "replay-a".to_string(),
                access_mode: "read".to_string(),
                allowed_roles: vec!["learner".to_string()],
                allowed_device_ids: vec!["device-1".to_string()],
                allowed_job_ids: Vec::new(),
                require_same_network: true,
                require_trusted_worker: true,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            },
            ArtifactAccessPolicyRecord {
                policy_id: "replay-b-read".to_string(),
                network_id: "net-1".to_string(),
                resource_kind: "replay_trace".to_string(),
                resource_id: "replay-b".to_string(),
                access_mode: "read".to_string(),
                allowed_roles: vec!["learner".to_string()],
                allowed_device_ids: vec!["device-1".to_string()],
                allowed_job_ids: Vec::new(),
                require_same_network: true,
                require_trusted_worker: true,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            },
            ArtifactAccessPolicyRecord {
                policy_id: "rl-ckpt-513-read".to_string(),
                network_id: "net-1".to_string(),
                resource_kind: "checkpoint".to_string(),
                resource_id: "job-rl-1-rl-ckpt-000513".to_string(),
                access_mode: "read".to_string(),
                allowed_roles: vec!["learner".to_string()],
                allowed_device_ids: vec!["device-1".to_string(), "device-2".to_string()],
                allowed_job_ids: Vec::new(),
                require_same_network: true,
                require_trusted_worker: true,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            },
            ArtifactAccessPolicyRecord {
                policy_id: "rl-ckpt-514-read".to_string(),
                network_id: "net-1".to_string(),
                resource_kind: "checkpoint".to_string(),
                resource_id: "job-rl-1-rl-ckpt-000514".to_string(),
                access_mode: "read".to_string(),
                allowed_roles: vec!["learner".to_string()],
                allowed_device_ids: vec!["device-1".to_string(), "device-2".to_string()],
                allowed_job_ids: Vec::new(),
                require_same_network: true,
                require_trusted_worker: true,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            },
        ],
        peer_policies: Vec::new(),
    }
}
