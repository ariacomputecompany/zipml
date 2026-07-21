use shared::preference::{
    PreferenceOptimizationMethod, PreferenceShard, PreferenceShardSourceKind,
    PreferenceVersionBinding, PreferenceWorkloadContract,
};
use shared::{
    canonical_interface_review_policy, canonical_native_trainer_handoffs,
    canonical_native_trainer_surface_matrix, canonical_observability_manifest,
    canonical_release_readiness_policy, canonical_scenario_matrix, canonical_schema_manifest,
    canonical_state_machines, canonical_trainer_interop_policies,
    canonical_workload_support_matrix, checkpoint_layout_is_compatible, evaluate_release_readiness,
    evaluate_rl_replay_candidate, learner_parallelism_layout, recover_rl_learner_update,
    summarize_rl_actor_version_skew, validate_native_trainer_handoff,
    validate_single_production_path, ActorLifecycleState, ActorMode, AdapterVersion,
    ArtifactAccessMode, ArtifactAccessPolicy, ArtifactAccessPolicyRecord, ArtifactFormat,
    ArtifactKind, ArtifactShard, ArtifactTier, AuthorizationDecision, AuthorizationDeniedReason,
    AuthorizationRequest, AuthorizationStatus, BackendContractDescriptor, CheckpointFallbackPlan,
    CheckpointFallbackReason, CheckpointPublicationRecord, CheckpointRestoreCompatibility,
    ClaimWorkAssignmentRequest, ConnectivityPath, CreateNetworkRequest, DataLocalityKind,
    DatasetProvenance, DatasetProvenanceRecord, DatasetSourceKind, DestructiveActionPolicy,
    DestructiveActionPolicyRecord, DestructiveApprovalMode, DeviceCapabilities, DeviceStatusUpdate,
    DirectCandidateScope, DirectCandidateSource, DirectCandidateTransport, DirectPeerCandidate,
    EventCategory, EventSeverity, ExecutionGroupMember, ExecutionIslandClass, ExecutionPlan,
    ExecutionProtocolClass, ExecutionProviderInfo, ExecutionProviderKind, ExternalTrainerBackend,
    FailoverDecision, GateStatus, GovernedActionKind, IntegrityAlgorithm, InterfaceReviewStage,
    LicenseReviewStatus, LocalRuntimeBindingRequest, LocalRuntimeVariant, LowVramMode,
    LowVramPolicy, MachineState, MemoryModel, NativeTrainerHandoffKind, NativeTrainerPayload,
    NetworkConnectivity, ParallelismLayout, PausePlan, PeerConnectivityPolicy,
    PeerConnectivityPolicyRecord, PeerPolicyDirection, PeerPolicyDisposition, PeerPunchPlan,
    PersistedCheckpointRecord, PersistedStateTransferRecord, PersistedWorkSessionRecord,
    PersistenceEntityKind, PlannerIntent, PlannerWorkloadRequest, PolicyPublication,
    PolicyPublicationAuthorization, PolicyPublicationAuthorizationRecord, PolicyScope,
    PrecisionMode, ProviderCompatibilityClass, ProviderMemoryBudget, ProviderRejectionCode,
    PublicationChannelKind, PunchPathReason, PunchPathStrategy, PythonRuntimeManager,
    RecoveryEventRecord, RecoveryFailureKind, RecoveryRetryStatus, RecoveryRoleState,
    RecoveryState, RecoveryStateMachineStatus, RecoveryTelemetry, RecoveryTimelineEvent,
    RegroupStrategy, ReleaseGateReportRecord, ReleaseStage, ReplayCacheEntryRecord, ReplayTrace,
    RestoreTargetKind, ResumeMode, ResumePlan, RetentionClass, RewardAttachment, RlActorStatus,
    RlActorVersionState, RlLearnWorkloadContract, RlLearnerCommitRecord, RlLearnerPolicyMode,
    RlLearnerStatusSnapshot, RlLearnerUpdatePhase, RlLearnerUpdateState, RlPolicyPublicationRecord,
    RlPolicyVersion, RlProvenanceBinding, RlPublicationPolicy, RlRecoveryAction, RlRecoveryPolicy,
    RlReplayCandidate, RlReplayFilterPolicy, RlReplayRejectReason, RlStaleReplayCorrectionPolicy,
    RoleAssignment, RoleGroup, RoleGroupMemberRecord, RoleKind, RolePermissionPolicyRecord,
    RolePermissionRule, RolloutDeterminismMode, RolloutLongTailPolicy, RolloutParityMitigation,
    RolloutParityPolicy, RolloutPrompt, RolloutRecoveryPoint, RolloutRoutingProvenance,
    RolloutSampleTrace, RolloutShardSpec, RolloutTelemetry, RolloutTraceEnvelope,
    RolloutWeightRefitPolicy, RuntimeFamily, RuntimeMode, RuntimeOwnershipMode,
    RuntimeStateMachineKind, SandboxFilesystemMode, SandboxNetworkMode, SandboxPolicy,
    SandboxPolicyRecord, SchedulerBlockedReason, SchedulerClaimContext, SchedulerDecision,
    SchedulerEventRecord, SchedulerPolicyMode, SecretBackendKind, SecretHandlingPolicy,
    SecretHandlingPolicyRecord, SecretScopeKind, SecuredResourceKind, SecurityCapability,
    SensitiveActionAuditEvent, SensitiveActionAuditEventRecord, SensitiveActionKind,
    StaleWorkAction, StaleWorkReclamationPlan, StructuredEvent, StructuredEventField,
    TeacherModelProviderKind, TeacherModelRunProvenance, TeacherModelRunProvenanceRecord, Tier,
    TrainerWorkerAssetValidation, TrainerWorkerBootstrapRequest, TrainerWorkerCapabilities,
    TrainerWorkerExecutionSurface, TrainerWorkerFramework, TrainerWorkerHealth, TrainerWorkerKind,
    TrainerWorkerLaunchSpec, TrainerWorkerPayload, TrainerWorkerProcessModel,
    TrainerWorkerProtocol, TrainerWorkerRequestPayload, TrainerWorkerRpcMethod,
    TrainerWorkerRpcRequest, TrainerWorkerRpcResponse, TrainerWorkerStartPayload, TrainingJob,
    TrainingJobRecord, TransportAdmissionRejectionReason, TransportBandwidthDemand,
    TransportCapabilityTier, TransportClassTelemetry, TransportDataplaneStatus,
    TransportDropAccounting, TransportDropReason, TransportEnvelope, TransportPathKind,
    TransportPeerCapabilities, TransportPeerPathStatus, TransportPolicy, TransportQueueDirection,
    TransportQueueOccupancy, TransportTrafficClass, TrustTier, VerificationMetricSnapshot,
    VerificationProviderShape, VerificationRunRecord, VerificationRunnerKind, VerifierAttachment,
    WorkAssignmentRecord, WorkClaimMode, WorkJobStatusResponse, WorkLeaseRecord,
    WorkSchedulingPolicy, WorkSegment, WorkerAttestationMode, WorkerHeartbeat, WorkerLogChunk,
    WorkerProcessRecord, WorkerProcessSpec, WorkerProcessStatus, WorkerTrustProfile,
    WorkerTrustRecord, WorkloadKind,
};

#[test]
fn canonical_workload_matrix_has_single_family_per_workload() {
    let matrix = canonical_workload_support_matrix();

    assert_eq!(matrix.len(), 12);
    assert!(matrix
        .iter()
        .any(|entry| entry.workload_kind == WorkloadKind::RlRollout
            && entry.runtime_family == RuntimeFamily::Rollout));
    assert_eq!(
        RuntimeFamily::for_workload(WorkloadKind::AdapterSft),
        RuntimeFamily::Sft
    );
    assert!(matrix
        .iter()
        .any(|entry| entry.workload_kind == WorkloadKind::SyncTrain
            && entry.supported_runtime_modes == vec![RuntimeMode::SyncTrain]));
    assert!(matrix
        .iter()
        .any(|entry| entry.workload_kind == WorkloadKind::AsyncTrain
            && entry.supported_runtime_modes == vec![RuntimeMode::AsyncTrain]));
}

#[test]
fn canonical_agentic_stack_contracts_bind_roles_transport_and_verification() {
    let contracts = shared::canonical_agentic_training_stack_contracts();

    assert_eq!(contracts.len(), 2);
    assert!(contracts.iter().any(|contract| {
        contract.workload_kind == WorkloadKind::RlRollout
            && contract.required_roles.contains(&RoleKind::Environment)
            && contract
                .transport
                .required_traffic_classes
                .contains(&TransportTrafficClass::Evaluation)
            && contract.reward_verifier.require_verifier_model
    }));
    assert!(contracts.iter().any(|contract| {
        contract.workload_kind == WorkloadKind::RlLearn
            && contract.required_roles.contains(&RoleKind::Learner)
            && contract
                .transport
                .required_traffic_classes
                .contains(&TransportTrafficClass::Replay)
            && contract
                .verification
                .required_gates
                .contains(&shared::ReadinessGateKind::FailureInjectionRecovery)
    }));
}

#[test]
fn trainer_interop_is_explicit_and_scoped() {
    let policies = canonical_trainer_interop_policies();

    assert_eq!(policies.len(), 5);
    assert!(policies.iter().any(
        |policy| policy.backend == ExternalTrainerBackend::PytorchWorker
            && policy.allowed_roles == vec![RoleKind::Learner]
            && policy
                .supported_runtime_families
                .contains(&RuntimeFamily::Preference)
    ));
    assert!(policies
        .iter()
        .any(|policy| policy.backend == ExternalTrainerBackend::OpenRlhf
            && policy
                .supported_runtime_families
                .contains(&RuntimeFamily::Rl)
            && policy.allowed_roles.contains(&RoleKind::Actor)));
    assert!(policies
        .iter()
        .any(|policy| policy.backend == ExternalTrainerBackend::Unsloth
            && policy.allowed_roles == vec![RoleKind::Learner]));
}

#[test]
fn worker_runtime_contracts_round_trip_with_stable_json() {
    let spec = WorkerProcessSpec {
        worker_id: "worker-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        workload_kind: WorkloadKind::RlLearn,
        command: vec![
            "/bin/sh".to_string(),
            "-c".to_string(),
            "echo ok".to_string(),
        ],
        env: vec![("ZIPML_ENV".to_string(), "prod".to_string())],
        cwd: Some("/tmp".into()),
        trainer_launch: None,
        heartbeat_ttl_ms: 5_000,
        restart_policy: shared::RestartPolicy {
            max_restarts: 3,
            restart_backoff_ms: 500,
            restart_on_clean_exit: false,
        },
        capacity_units: 4,
    };
    let record = WorkerProcessRecord {
        worker_id: spec.worker_id.clone(),
        node_id: "node-1".to_string(),
        network_id: spec.network_id.clone(),
        device_id: spec.device_id.clone(),
        runtime_generation: "runtime-1".to_string(),
        runtime_version: "0.1.0".to_string(),
        trainer_protocol: None,
        role: spec.role,
        workload_kind: spec.workload_kind,
        status: WorkerProcessStatus::Running,
        pid: Some(77),
        restart_epoch: 1,
        restart_count: 0,
        capacity_units: 4,
        last_started_at: Some("2026-07-02T00:00:00Z".to_string()),
        last_exit_at: None,
        last_heartbeat_at: Some("2026-07-02T00:00:04Z".to_string()),
        last_error: None,
        log_path: "/tmp/worker.log".into(),
        state_path: "/tmp/worker.json".into(),
    };
    let heartbeat = WorkerHeartbeat {
        observed_at: "2026-07-02T00:00:04Z".to_string(),
        runtime_generation: "runtime-1".to_string(),
        queue_depth: 2,
        inflight_samples: 1,
        drained: false,
    };
    let chunk = WorkerLogChunk {
        worker_id: "worker-1".to_string(),
        next_offset: 10,
        chunk: "ok\n".to_string(),
    };
    let health = TrainerWorkerHealth {
        worker_id: "worker-1".to_string(),
        backend: ExternalTrainerBackend::PytorchWorker,
        runtime_family: RuntimeFamily::Rollout,
        framework: TrainerWorkerFramework::Pytorch,
        runtime_manager: PythonRuntimeManager::Uv,
        protocol: TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
        runtime_generation: "runtime-1".to_string(),
        worker_version: "0.1.0".to_string(),
        status: "ready".to_string(),
        torch_version: Some("2.6.0".to_string()),
        cuda_available: Some(true),
        capabilities: TrainerWorkerCapabilities {
            supported_runtime_families: vec![RuntimeFamily::Rollout],
            supported_worker_kinds: vec![TrainerWorkerKind::Rollout],
            supported_execution_targets: vec!["cpu".to_string(), "cuda".to_string()],
            supported_precisions: vec!["float32".to_string(), "bfloat16".to_string()],
            supported_dtypes: vec!["float32".to_string(), "bfloat16".to_string()],
            supported_model_families: vec!["decoder_only_transformer_v1".to_string()],
            supports_generation: true,
            supports_training: false,
            supports_hot_refit: true,
            supports_checkpoint_import: false,
            supports_checkpoint_export: false,
            max_tested_context_length: Some(64),
            process_model: TrainerWorkerProcessModel::SeparateSupervisedProcess,
        },
        execution: Some(TrainerWorkerExecutionSurface {
            mode: "native_torch".to_string(),
            synthetic: false,
            device_kind: Some("cuda".to_string()),
            device_id: Some("cuda".to_string()),
            precision: Some("bfloat16".to_string()),
            model_sync: Some(shared::ModelSyncStatus {
                source_kind: shared::ModelSyncSourceKind::PolicyActivation,
                publication_id: Some("pub-1".to_string()),
                refit_id: None,
                policy_sequence: 1,
                method: None,
                target_weight_version_label: Some("weights-1".to_string()),
                active_weight_version_label: Some("weights-1".to_string()),
                phase: shared::ModelSyncPhase::Active,
                requested_at: "2026-07-01T00:00:00Z".to_string(),
                started_at: Some("2026-07-01T00:00:01Z".to_string()),
                completed_at: Some("2026-07-01T00:00:02Z".to_string()),
                propagation_lag_ms: None,
                last_error: None,
            }),
            failure_mode: None,
            asset_validation: Some(TrainerWorkerAssetValidation {
                validated: true,
                manifest_identity: Some("manifest-1".to_string()),
                failure_mode: None,
            }),
        }),
        rollout_runtime: None,
    };

    let json = serde_json::to_value(&spec).expect("serialize worker spec");
    assert_eq!(json["heartbeat_ttl_ms"], 5_000);
    assert_eq!(json["restart_policy"]["max_restarts"], 3);
    assert_eq!(json["env"][0][0], "ZIPML_ENV");
    assert_eq!(
        serde_json::to_value(&record).expect("serialize worker record")["status"],
        "running"
    );
    assert_eq!(
        serde_json::to_value(&heartbeat).expect("serialize worker heartbeat")["queue_depth"],
        2
    );
    assert_eq!(
        serde_json::to_value(&chunk).expect("serialize worker log")["next_offset"],
        10
    );
    let health_json = serde_json::to_value(&health).expect("serialize worker health");
    assert_eq!(
        health_json["capabilities"]["process_model"],
        "separate_supervised_process"
    );
    assert_eq!(
        health_json["capabilities"]["supported_execution_targets"][1],
        "cuda"
    );
    assert_eq!(
        health_json["execution"]["asset_validation"]["validated"],
        true
    );

    let bootstrap_request = TrainerWorkerBootstrapRequest {
        method: TrainerWorkerRpcMethod::StartSession,
        session_id: Some("session-1".to_string()),
        payload: serde_json::json!({
            "trainer_kind": "sft",
            "request": {
                "samples_per_window": 8
            }
        }),
    };
    let bootstrap_json =
        serde_json::to_value(&bootstrap_request).expect("serialize bootstrap request");
    assert_eq!(bootstrap_json["method"], "start_session");
    assert_eq!(bootstrap_json["session_id"], "session-1");
}

#[test]
fn trainer_worker_launch_contracts_are_uv_managed_and_round_trip() {
    let launch = TrainerWorkerLaunchSpec {
        backend: ExternalTrainerBackend::PytorchWorker,
        runtime_family: RuntimeFamily::Sft,
        framework: TrainerWorkerFramework::Pytorch,
        runtime_manager: PythonRuntimeManager::Uv,
        protocol: TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
        project_root: "/tmp/zipml".into(),
        module: "torch_worker".to_string(),
        args: vec!["--worker-mode".to_string(), "learner".to_string()],
        env: vec![("ZIPML_LOG_LEVEL".to_string(), "info".to_string())],
        frozen_lockfile: true,
    };

    let spec = WorkerProcessSpec::trainer_worker(
        "worker-trainer",
        "net-zipml",
        "device-trainer",
        RoleKind::Learner,
        WorkloadKind::Sft,
        Some("/tmp/zipml".into()),
        5_000,
        shared::RestartPolicy::default(),
        4,
        launch.clone(),
    )
    .expect("trainer worker spec");

    assert_eq!(
        spec.command,
        vec![
            "uv",
            "run",
            "--project",
            "/tmp/zipml",
            "--no-sync",
            "--frozen",
            "python",
            "-m",
            "torch_worker",
            "--worker-mode",
            "learner",
        ]
    );
    assert!(spec.env.contains(&(
        "ZIPML_TRAINER_BACKEND".to_string(),
        "pytorch_worker".to_string()
    )));
    assert!(spec.trainer_launch.is_some());

    let json = serde_json::to_value(&spec).expect("serialize trainer worker spec");
    assert_eq!(json["trainer_launch"]["runtime_manager"], "uv");
    assert_eq!(
        json["trainer_launch"]["protocol"],
        "zipml_trainer_worker_v1"
    );
}

#[test]
fn trainer_worker_rpc_contracts_round_trip_with_payloads() {
    let payload = TrainerWorkerPayload::new(
        TrainerWorkerKind::Sft,
        TrainerWorkerStartPayload {
            request: serde_json::json!({
                "samples_per_window": 8
            }),
            assets: serde_json::json!({
                "model_version_id": "model-1"
            }),
            config: serde_json::json!({
                "gradient_accumulation_steps": 4
            }),
        },
    );
    let request = TrainerWorkerRpcRequest {
        request_id: "req-1".to_string(),
        protocol: TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
        runtime_generation: "runtime-1".to_string(),
        session_id: Some("session-1".to_string()),
        method: TrainerWorkerRpcMethod::RunMicroBatch,
        payload: serde_json::to_value(&payload).expect("serialize trainer worker payload"),
    };
    let response = TrainerWorkerRpcResponse {
        request_id: request.request_id.clone(),
        protocol: request.protocol,
        runtime_generation: request.runtime_generation.clone(),
        worker_version: "0.1.0".to_string(),
        success: true,
        payload: Some(serde_json::json!({
            "loss": 1.25,
            "tokens_processed": 32768
        })),
        error: None,
    };

    let request_json = serde_json::to_value(&request).expect("serialize trainer request");
    assert_eq!(request_json["method"], "run_micro_batch");
    assert_eq!(request_json["payload"]["trainer_kind"], "sft");
    assert_eq!(request_json["payload"]["request"]["samples_per_window"], 8);
    assert_eq!(
        request_json["payload"]["assets"]["model_version_id"],
        "model-1"
    );
    assert_eq!(
        request_json["payload"]["config"]["gradient_accumulation_steps"],
        4
    );

    let request_payload: TrainerWorkerPayload<
        TrainerWorkerStartPayload<serde_json::Value, serde_json::Value, serde_json::Value>,
    > = serde_json::from_value(request.payload.clone()).expect("deserialize worker payload");
    assert_eq!(request_payload.trainer_kind, TrainerWorkerKind::Sft);
    assert_eq!(request_payload.body.request["samples_per_window"], 8);

    let update_payload = TrainerWorkerPayload::new(
        TrainerWorkerKind::Rl,
        TrainerWorkerRequestPayload {
            request: serde_json::json!({
                "update_id": "update-1"
            }),
        },
    );
    let update_json = serde_json::to_value(&update_payload).expect("serialize update payload");
    assert_eq!(update_json["trainer_kind"], "rl");
    assert_eq!(update_json["request"]["update_id"], "update-1");

    let response_json = serde_json::to_value(&response).expect("serialize trainer response");
    assert_eq!(response_json["success"], true);
    assert_eq!(response_json["payload"]["tokens_processed"], 32768);
}

#[test]
fn native_trainer_surface_matrix_covers_core_families() {
    let matrix = canonical_native_trainer_surface_matrix();

    assert_eq!(matrix.len(), 4);
    assert!(matrix.iter().any(|entry| {
        entry.runtime_family == RuntimeFamily::Sft
            && entry.checkpoint_publication_required
            && entry
                .resume_payloads
                .contains(&NativeTrainerPayload::DatasetCursor)
    }));
    assert!(matrix.iter().any(|entry| {
        entry.runtime_family == RuntimeFamily::Preference
            && !entry.checkpoint_publication_required
            && entry
                .resume_payloads
                .contains(&NativeTrainerPayload::BackendStateReference)
            && entry
                .resume_payloads
                .contains(&NativeTrainerPayload::PreferenceVersionBinding)
    }));
    assert!(matrix.iter().any(|entry| {
        entry.runtime_family == RuntimeFamily::Rl
            && entry
                .resume_payloads
                .contains(&NativeTrainerPayload::ReplayTraceIds)
    }));
    assert!(matrix.iter().any(|entry| {
        entry.runtime_family == RuntimeFamily::Rollout
            && entry.activation_sources
                == vec![
                    RuntimeFamily::Sft,
                    RuntimeFamily::Preference,
                    RuntimeFamily::Rl,
                ]
    }));
}

#[test]
fn native_trainer_rollout_handoffs_are_explicit() {
    let handoffs = canonical_native_trainer_handoffs();

    assert!(handoffs.iter().any(|contract| {
        contract.producer_family == RuntimeFamily::Preference
            && contract.consumer_family == RuntimeFamily::Preference
            && contract.handoff_kind == NativeTrainerHandoffKind::ResumeCheckpoint
            && contract
                .required_payloads
                .contains(&NativeTrainerPayload::BackendStateReference)
    }));

    assert!(handoffs.iter().any(|contract| {
        contract.producer_family == RuntimeFamily::Rl
            && contract.consumer_family == RuntimeFamily::Rollout
            && contract.handoff_kind == NativeTrainerHandoffKind::PolicyActivation
            && contract
                .required_payloads
                .contains(&NativeTrainerPayload::PolicyPublication)
    }));

    let unsupported = validate_native_trainer_handoff(
        RuntimeFamily::Preference,
        RuntimeFamily::Rl,
        NativeTrainerHandoffKind::PolicyActivation,
        WorkloadKind::Dpo,
    )
    .expect_err("preference should not publish directly into rl learner activation");
    assert_eq!(unsupported.code, "unsupported_native_trainer_handoff");
}

#[test]
fn interface_review_policy_enforces_remove_not_deprecate() {
    let policy = canonical_interface_review_policy();

    assert!(policy.remove_not_deprecate);
    assert_eq!(
        policy.required_stages[0],
        InterfaceReviewStage::SharedCrateAddedFirst
    );
    assert!(policy
        .required_stages
        .contains(&InterfaceReviewStage::VersioningPlanApproved));
}

#[test]
fn state_machines_cover_job_and_checkpoint_lifecycles() {
    let machines = canonical_state_machines();

    assert_eq!(machines.len(), 4);
    assert!(machines.iter().any(|machine| {
        machine.kind == RuntimeStateMachineKind::TrainingJob
            && machine.terminal_states.contains(&MachineState::Completed)
            && machine.transitions.iter().any(|transition| {
                transition.from == MachineState::Running
                    && transition.to == MachineState::Recovering
            })
    }));
    assert!(machines.iter().any(|machine| {
        machine.kind == RuntimeStateMachineKind::CheckpointRecord
            && machine.terminal_states.contains(&MachineState::Published)
    }));
}

#[test]
fn single_production_path_validation_rejects_hidden_fallbacks() {
    validate_single_production_path(
        WorkloadKind::SyncTrain,
        RuntimeMode::SyncTrain,
        RuntimeOwnershipMode::ZipmlOwnsLoop,
        ExternalTrainerBackend::ZipmlNative,
    )
    .expect("sync train should use the direct owned path");

    let wrong_mode = validate_single_production_path(
        WorkloadKind::SyncTrain,
        RuntimeMode::ThroughputFirst,
        RuntimeOwnershipMode::ZipmlOwnsLoop,
        ExternalTrainerBackend::ZipmlNative,
    )
    .expect_err("sync train should reject non-sync runtime modes");
    assert_eq!(wrong_mode.code, "unsupported_runtime_mode");

    let hidden_backend = validate_single_production_path(
        WorkloadKind::RlRollout,
        RuntimeMode::ThroughputFirst,
        RuntimeOwnershipMode::ZipmlOwnsLoop,
        ExternalTrainerBackend::OpenRlhf,
    )
    .expect_err("rollout should reject non-native trainer backends");
    assert_eq!(hidden_backend.code, "unsupported_trainer_backend");

    validate_single_production_path(
        WorkloadKind::Sft,
        RuntimeMode::FitFirst,
        RuntimeOwnershipMode::EmbeddedTrainerBackend,
        ExternalTrainerBackend::ZipmlNative,
    )
    .expect("native embedded trainer backends should be explicit and accepted");
}

fn sample_device_capabilities() -> DeviceCapabilities {
    sample_device_capabilities_for(ExecutionProviderKind::Mps)
}

fn sample_device_capabilities_for(provider: ExecutionProviderKind) -> DeviceCapabilities {
    let contract = BackendContractDescriptor::for_provider(provider);
    let (tier, cpu_cores, ram_mb, gpu_present, gpu_vram_mb, os, arch, memory_model) = match provider
    {
        ExecutionProviderKind::Cpu => (
            Tier::Tier1,
            16,
            65536,
            false,
            None,
            "linux".to_string(),
            "x86_64".to_string(),
            MemoryModel::SystemRam,
        ),
        ExecutionProviderKind::Mps => (
            Tier::Tier3,
            10,
            32768,
            true,
            Some(24576),
            "macos".to_string(),
            "arm64".to_string(),
            MemoryModel::UnifiedMemory,
        ),
        ExecutionProviderKind::Cuda => (
            Tier::Tier4,
            24,
            131072,
            true,
            Some(49152),
            "linux".to_string(),
            "x86_64".to_string(),
            MemoryModel::DiscreteVram,
        ),
        ExecutionProviderKind::Rocm => (
            Tier::Tier4,
            24,
            131072,
            true,
            Some(65536),
            "linux".to_string(),
            "x86_64".to_string(),
            MemoryModel::DiscreteVram,
        ),
    };

    DeviceCapabilities {
        tier,
        cpu_cores,
        ram_mb,
        gpu_present,
        gpu_vram_mb,
        os,
        arch,
        execution_providers: vec![ExecutionProviderInfo {
            kind: provider,
            available: true,
            reason: None,
            contract: contract.clone(),
        }],
        default_execution_provider: provider,
        provider_contracts: vec![contract.clone()],
        default_provider_contract_hash: contract.contract_hash,
        memory_model,
    }
}

fn unavailable_cuda_device_capabilities() -> DeviceCapabilities {
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);
    DeviceCapabilities {
        tier: Tier::Tier2,
        cpu_cores: 8,
        ram_mb: 32768,
        gpu_present: false,
        gpu_vram_mb: None,
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        execution_providers: vec![ExecutionProviderInfo {
            kind: ExecutionProviderKind::Cuda,
            available: false,
            reason: Some("cuda driver missing".to_string()),
            contract: contract.clone(),
        }],
        default_execution_provider: ExecutionProviderKind::Cuda,
        provider_contracts: vec![contract.clone()],
        default_provider_contract_hash: contract.contract_hash,
        memory_model: MemoryModel::SystemRam,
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

fn sample_replay_trace() -> ReplayTrace {
    ReplayTrace {
        replay_trace_id: "replay-1".to_string(),
        job_id: "job-1".to_string(),
        rollout_session_id: "rollout-1".to_string(),
        actor_model_version_id: "model-v1".to_string(),
        reference_model_version_id: Some("reference-v1".to_string()),
        reward_model_version_id: Some("reward-v1".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        rollout_engine_id: "actor-engine".to_string(),
        rollout_backend: "zipml-rollout-test-fixture".to_string(),
        rollout_backend_version: "0.1.0".to_string(),
        precision_recipe: "bf16".to_string(),
        determinism_mode: RolloutDeterminismMode::Deterministic,
        max_logprob_drift_micros: 0,
        parity_mitigation: RolloutParityMitigation::Reject,
        routing_provenance: RolloutRoutingProvenance::default(),
        sample_count: 32,
        token_count: 8_192,
        storage_uri: "s3://zipml/replay/replay-1".to_string(),
        content_hash: "replay-hash-1".to_string(),
        created_at: "2026-07-01T00:10:00Z".to_string(),
    }
}

fn sample_direct_candidate() -> DirectPeerCandidate {
    DirectPeerCandidate {
        endpoint: "/ip4/10.0.0.4/udp/4100/quic-v1".to_string(),
        transport: DirectCandidateTransport::Quic,
        scope: DirectCandidateScope::Private,
        source: DirectCandidateSource::LocalListen,
        priority: 10,
        last_updated_ms: 1_720_000_000,
    }
}

#[test]
fn create_network_request_round_trips() {
    let request = CreateNetworkRequest {
        network_id: "net-1".to_string(),
        name: "lab".to_string(),
        owner_user_id: "user-1".to_string(),
        connectivity: NetworkConnectivity {
            preferred_path: ConnectivityPath::Direct,
            attachments: Vec::new(),
        },
        scheduling_policy: WorkSchedulingPolicy::default(),
        transport_policy: TransportPolicy::default(),
    };

    let json = serde_json::to_string_pretty(&request).expect("serialize request");
    let decoded: CreateNetworkRequest = serde_json::from_str(&json).expect("deserialize request");

    assert_eq!(decoded.network_id, "net-1");
    assert_eq!(decoded.scheduling_policy, WorkSchedulingPolicy::default());
    assert_eq!(decoded.transport_policy, TransportPolicy::default());
}

#[test]
fn role_group_preserves_mesh_topology_shape() {
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Mps);
    let group = RoleGroup {
        group_id: "group-1".to_string(),
        execution_island_id: "island-a".to_string(),
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Actor,
        model_family: "llama".to_string(),
        compatibility_class: ProviderCompatibilityClass::MpsFastPath,
        backend_contract_hash: Some(contract.contract_hash.clone()),
        fast_path_eligible: true,
        protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
        island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
        transport_tier: TransportCapabilityTier::DirectPreferred,
        total_capacity_units: 8,
        members: vec![ExecutionGroupMember {
            device_id: "device-1".to_string(),
            peer_id: "peer-1".to_string(),
            ring_position: 0,
            status: "ready".to_string(),
            contributed_memory: 24_u64 * 1024 * 1024 * 1024,
            artifact_shard: ArtifactShard {
                artifact_family: "model".to_string(),
                shard_key: "layers-0-7".to_string(),
                estimated_memory: 12_u64 * 1024 * 1024 * 1024,
            },
            shard_worker_position: 0,
            shard_total_workers: 2,
            left_neighbor: "device-2".to_string(),
            right_neighbor: "device-2".to_string(),
            connectivity_state: None,
            listen_addrs: vec!["/ip4/10.0.0.4/tcp/4100".to_string()],
            direct_candidates: vec![sample_direct_candidate()],
            assigned_capacity_units: 4,
            backend_contract: contract,
            supported_roles: vec![RoleKind::Actor, RoleKind::ReferenceModel],
            throughput_multiplier: Some(1.2),
            observed_tokens_per_second: Some(512.0),
            observed_deferred_ratio: Some(0.02),
            observed_fill_ratio: Some(0.87),
            instability_score: Some(1),
        }],
        peer_punch_plans: vec![PeerPunchPlan {
            source_device_id: "device-1".to_string(),
            target_device_id: "device-2".to_string(),
            target_peer_id: "peer-2".to_string(),
            strategy: PunchPathStrategy::SimultaneousDial,
            reason: PunchPathReason::PrivateReachabilityOnly,
            relay_rendezvous_required: true,
            attempt_window_ms: 2_500,
            issued_at_ms: 1_720_000_010,
            target_candidates: vec![sample_direct_candidate()],
        }],
    };

    let json = serde_json::to_value(&group).expect("serialize role group");

    assert_eq!(json["protocol_class"], "provider_homogeneous_fast_ring");
    assert_eq!(json["members"][0]["left_neighbor"], "device-2");
    assert_eq!(json["peer_punch_plans"][0]["strategy"], "simultaneous_dial");
}

#[test]
fn learner_parallelism_layout_tracks_active_learner_group_width() {
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);
    let learner_group = RoleGroup {
        group_id: "group-learn".to_string(),
        execution_island_id: "island-a".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        model_family: "llama".to_string(),
        compatibility_class: ProviderCompatibilityClass::CudaFastPath,
        backend_contract_hash: Some(contract.contract_hash.clone()),
        fast_path_eligible: true,
        protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
        island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
        transport_tier: TransportCapabilityTier::DirectPreferred,
        total_capacity_units: 12,
        members: (0..3)
            .map(|index| ExecutionGroupMember {
                device_id: format!("device-{}", index + 1),
                peer_id: format!("peer-{}", index + 1),
                ring_position: index,
                status: "ready".to_string(),
                contributed_memory: 24_u64 * 1024 * 1024 * 1024,
                artifact_shard: ArtifactShard {
                    artifact_family: "model".to_string(),
                    shard_key: format!("replica-{index}"),
                    estimated_memory: 12_u64 * 1024 * 1024 * 1024,
                },
                shard_worker_position: index,
                shard_total_workers: 3,
                left_neighbor: format!("device-{}", ((index + 2) % 3) + 1),
                right_neighbor: format!("device-{}", (index % 3) + 1),
                connectivity_state: None,
                listen_addrs: Vec::new(),
                direct_candidates: Vec::new(),
                assigned_capacity_units: 4,
                backend_contract: contract.clone(),
                supported_roles: vec![RoleKind::Learner],
                throughput_multiplier: None,
                observed_tokens_per_second: None,
                observed_deferred_ratio: None,
                observed_fill_ratio: None,
                instability_score: None,
            })
            .collect(),
        peer_punch_plans: Vec::new(),
    };
    let segment = WorkSegment {
        segment_id: "segment-1".to_string(),
        session_id: "session-1".to_string(),
        role_group_id: learner_group.group_id.clone(),
        execution_island_id: learner_group.execution_island_id.clone(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        model_version_id: "model-v1".to_string(),
        dataset_shard_ids: Vec::new(),
        replay_trace_ids: vec!["replay-1".to_string()],
        participant_device_ids: vec![
            "device-1".to_string(),
            "device-2".to_string(),
            "device-3".to_string(),
        ],
    };
    let assignment = RoleAssignment {
        assignment_id: "assign-1".to_string(),
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        execution_plan: ExecutionPlan {
            plan_id: "plan-1".to_string(),
            runtime_mode: RuntimeMode::AsyncTrain,
            role_groups: vec![learner_group],
            auxiliary_groups: Vec::new(),
            segments: vec![segment.clone()],
            initial_segment_id: segment.segment_id.clone(),
        },
        active_segment: segment,
    };

    assert_eq!(
        learner_parallelism_layout(&assignment),
        Some(ParallelismLayout {
            data_parallel_degree: 3,
            tensor_parallel_degree: 1,
            pipeline_parallel_degree: 1,
            context_parallel_degree: 1,
            expert_parallel_degree: 1,
        })
    );
}

fn learner_assignment_with_width(width: usize) -> RoleAssignment {
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);
    let width_u32 = width as u32;
    let learner_group = RoleGroup {
        group_id: "group-learn".to_string(),
        execution_island_id: "island-a".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        model_family: "llama".to_string(),
        compatibility_class: ProviderCompatibilityClass::CudaFastPath,
        backend_contract_hash: Some(contract.contract_hash.clone()),
        fast_path_eligible: true,
        protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
        island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
        transport_tier: TransportCapabilityTier::DirectPreferred,
        total_capacity_units: 12,
        members: (0..width)
            .map(|index| ExecutionGroupMember {
                device_id: format!("device-{}", index + 1),
                peer_id: format!("peer-{}", index + 1),
                ring_position: index as u32,
                status: "ready".to_string(),
                contributed_memory: 24_u64 * 1024 * 1024 * 1024,
                artifact_shard: ArtifactShard {
                    artifact_family: "model".to_string(),
                    shard_key: format!("replica-{index}"),
                    estimated_memory: 12_u64 * 1024 * 1024 * 1024,
                },
                shard_worker_position: index as u32,
                shard_total_workers: width_u32,
                left_neighbor: format!("device-{}", ((index + width - 1) % width) + 1),
                right_neighbor: format!("device-{}", ((index + 1) % width) + 1),
                connectivity_state: None,
                listen_addrs: Vec::new(),
                direct_candidates: Vec::new(),
                assigned_capacity_units: (12 / width.max(1)) as u32,
                backend_contract: contract.clone(),
                supported_roles: vec![RoleKind::Learner],
                throughput_multiplier: None,
                observed_tokens_per_second: None,
                observed_deferred_ratio: None,
                observed_fill_ratio: None,
                instability_score: None,
            })
            .collect(),
        peer_punch_plans: Vec::new(),
    };
    let segment = WorkSegment {
        segment_id: "segment-1".to_string(),
        session_id: "session-1".to_string(),
        role_group_id: learner_group.group_id.clone(),
        execution_island_id: learner_group.execution_island_id.clone(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        model_version_id: "model-v1".to_string(),
        dataset_shard_ids: Vec::new(),
        replay_trace_ids: vec!["replay-1".to_string()],
        participant_device_ids: (0..width)
            .map(|index| format!("device-{}", index + 1))
            .collect(),
    };

    RoleAssignment {
        assignment_id: "assign-1".to_string(),
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        execution_plan: ExecutionPlan {
            plan_id: "plan-1".to_string(),
            runtime_mode: RuntimeMode::AsyncTrain,
            role_groups: vec![learner_group],
            auxiliary_groups: Vec::new(),
            segments: vec![segment.clone()],
            initial_segment_id: segment.segment_id.clone(),
        },
        active_segment: segment,
    }
}

#[test]
fn fixed_layout_checkpoint_rejects_changed_parallelism() {
    let assignment = learner_assignment_with_width(2);

    assert!(!checkpoint_layout_is_compatible(
        Some(&ParallelismLayout::single_process()),
        Some(&CheckpointRestoreCompatibility::fixed_layout_only()),
        &assignment,
    ));
}

#[test]
fn reshape_capability_allows_supported_parallelism_resize() {
    let assignment = learner_assignment_with_width(2);

    assert!(checkpoint_layout_is_compatible(
        Some(&ParallelismLayout {
            data_parallel_degree: 2,
            tensor_parallel_degree: 2,
            pipeline_parallel_degree: 1,
            context_parallel_degree: 1,
            expert_parallel_degree: 1,
        }),
        Some(&CheckpointRestoreCompatibility {
            reshape_allowed: true,
            supports_tensor_parallel_resize: true,
            supports_pipeline_parallel_resize: false,
            supports_context_parallel_resize: false,
            supports_expert_parallel_resize: false,
        }),
        &assignment,
    ));
}

#[test]
fn training_job_and_adapter_version_round_trip() {
    let job = TrainingJob {
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        runtime_family: RuntimeFamily::Sft,
        runtime_mode: RuntimeMode::FitFirst,
        ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
        trainer_backend: ExternalTrainerBackend::ZipmlNative,
        status: "queued".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        dataset_shard_ids: vec!["dataset-1".to_string()],
        replay_trace_ids: Vec::new(),
        required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        target_global_batch_size: 128,
        target_micro_batch_size: 4,
        gradient_accumulation_steps: 32,
        max_steps: Some(2_000),
        max_samples: None,
        created_at: "2026-07-01T00:00:00Z".to_string(),
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let adapter = AdapterVersion {
        adapter_version_id: "adapter-v1".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_kind: "lora".to_string(),
        rank: 16,
        alpha: 32,
        target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
        parameter_count: 8_388_608,
        created_at: "2026-07-01T00:00:00Z".to_string(),
    };

    let encoded_job = serde_json::to_string(&job).expect("serialize training job");
    let encoded_adapter = serde_json::to_string(&adapter).expect("serialize adapter");

    let decoded_job: TrainingJob =
        serde_json::from_str(&encoded_job).expect("deserialize training job");
    let decoded_adapter: AdapterVersion =
        serde_json::from_str(&encoded_adapter).expect("deserialize adapter");

    assert_eq!(decoded_job.workload_kind, WorkloadKind::AdapterSft);
    assert_eq!(decoded_job.required_roles.len(), 2);
    assert_eq!(decoded_adapter.target_modules[0], "q_proj");
}

#[test]
fn preference_contract_round_trip_and_validation() {
    let contract = PreferenceWorkloadContract {
        job_id: "job-pref-1".to_string(),
        workload_kind: WorkloadKind::Kto,
        method: PreferenceOptimizationMethod::Kto,
        version_binding: PreferenceVersionBinding {
            binding_id: "binding-1".to_string(),
            policy_model_version_id: "model-v2".to_string(),
            policy_adapter_version_id: Some("adapter-v2".to_string()),
            policy_publication_id: "pub-policy-7".to_string(),
            policy_generation: 7,
            reference_model_version_id: "model-v1".to_string(),
            reference_adapter_version_id: None,
            reference_publication_id: "pub-ref-5".to_string(),
            reference_generation: 5,
            bound_at: "2026-07-01T00:00:00Z".to_string(),
        },
        preference_shards: vec![PreferenceShard {
            preference_shard_id: "pref-1".to_string(),
            source_kind: PreferenceShardSourceKind::OfflineDataset,
            dataset_shard_id: Some("dataset-1".to_string()),
            replay_trace_id: None,
            pair_count: 48,
            sequence_number: 0,
            content_hash: "sha256:abc".to_string(),
            storage_uri: "s3://bucket/pref-1.jsonl".to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        target_pairs_per_window: 8,
        gradient_accumulation_steps: 4,
        checkpoint_interval_windows: 2,
        evaluation_interval_windows: 2,
        max_online_pair_skew: None,
    };

    contract.validate().expect("valid contract");
    let encoded = serde_json::to_string(&contract).expect("serialize preference contract");
    let decoded: PreferenceWorkloadContract =
        serde_json::from_str(&encoded).expect("deserialize preference contract");

    assert_eq!(decoded.workload_kind, WorkloadKind::Kto);
    assert_eq!(decoded.method.workload_kind(), WorkloadKind::Kto);
    assert_eq!(decoded.preference_shards[0].pair_count, 48);
}

#[test]
fn device_capabilities_preserve_provider_contract_hash() {
    let capabilities = sample_device_capabilities();
    let encoded = serde_json::to_string(&capabilities).expect("serialize capabilities");
    let decoded: DeviceCapabilities =
        serde_json::from_str(&encoded).expect("deserialize capabilities");

    assert_eq!(
        decoded.default_provider_contract_hash,
        capabilities.default_provider_contract_hash
    );
    assert_eq!(RuntimeMode::default(), RuntimeMode::ThroughputFirst);
}

#[test]
fn provider_capability_matrix_distinguishes_cpu_and_cuda_workloads() {
    let cpu = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cpu);
    let cuda = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);

    assert!(!cpu.supports_workload(WorkloadKind::RlLearn));
    assert!(cpu.supports_workload(WorkloadKind::AdapterSft));
    assert!(cuda.supports_workload(WorkloadKind::SyncTrain));
    assert!(cuda
        .supported_roles_for_workload(WorkloadKind::RlRollout)
        .contains(&RoleKind::Actor));
}

#[test]
fn local_runtime_binding_rejects_contract_hash_mismatch() {
    let capabilities = sample_device_capabilities_for(ExecutionProviderKind::Mps);
    let request = LocalRuntimeBindingRequest {
        device_id: "device-mps-1".to_string(),
        provider: ExecutionProviderKind::Mps,
        required_contract_hash: "wrong-hash".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        role: RoleKind::Learner,
        precision: PrecisionMode::Bf16,
        low_vram_policy: LowVramPolicy::default(),
        runtime_variant: LocalRuntimeVariant::NativeLearner,
        memory_budget: ProviderMemoryBudget {
            weights_bytes: 8 * 1024 * 1024 * 1024,
            activations_bytes: 2 * 1024 * 1024 * 1024,
            optimizer_bytes: 2 * 1024 * 1024 * 1024,
            rollout_buffer_bytes: 0,
            kv_cache_bytes: 0,
            checkpoint_staging_bytes: 512 * 1024 * 1024,
            runtime_reserve_bytes: 512 * 1024 * 1024,
        },
    };

    let admission = capabilities.admit_local_runtime(&request);

    assert!(!admission.admitted);
    assert!(admission
        .rejection_reasons
        .iter()
        .any(|reason| reason.code == ProviderRejectionCode::ContractHashMismatch));
}

#[test]
fn local_runtime_binding_rejects_cpu_rl_learner() {
    let capabilities = sample_device_capabilities_for(ExecutionProviderKind::Cpu);
    let contract = capabilities.default_backend_contract();
    let request = LocalRuntimeBindingRequest {
        device_id: "device-cpu-1".to_string(),
        provider: ExecutionProviderKind::Cpu,
        required_contract_hash: contract.contract_hash.clone(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        precision: PrecisionMode::Fp32,
        low_vram_policy: LowVramPolicy::default(),
        runtime_variant: LocalRuntimeVariant::TrainerBackend,
        memory_budget: ProviderMemoryBudget {
            weights_bytes: 4 * 1024 * 1024 * 1024,
            activations_bytes: 2 * 1024 * 1024 * 1024,
            optimizer_bytes: 4 * 1024 * 1024 * 1024,
            rollout_buffer_bytes: 0,
            kv_cache_bytes: 0,
            checkpoint_staging_bytes: 512 * 1024 * 1024,
            runtime_reserve_bytes: 512 * 1024 * 1024,
        },
    };

    let admission = capabilities.admit_local_runtime(&request);

    assert!(!admission.admitted);
    assert!(admission
        .rejection_reasons
        .iter()
        .any(|reason| reason.code == ProviderRejectionCode::WorkloadUnsupported));
}

#[test]
fn local_runtime_binding_accepts_quantized_low_vram_adapter_on_metal() {
    let capabilities = sample_device_capabilities_for(ExecutionProviderKind::Mps);
    let contract = capabilities.default_backend_contract();
    let request = LocalRuntimeBindingRequest {
        device_id: "device-mps-2".to_string(),
        provider: ExecutionProviderKind::Mps,
        required_contract_hash: contract.contract_hash.clone(),
        workload_kind: WorkloadKind::AdapterSft,
        role: RoleKind::Learner,
        precision: PrecisionMode::Nf4,
        low_vram_policy: LowVramPolicy {
            mode: LowVramMode::RequireQuantizedAdapter,
            max_provider_memory_utilization_bps: 7_500,
            max_host_offload_bytes: 0,
        },
        runtime_variant: LocalRuntimeVariant::TrainerBackend,
        memory_budget: ProviderMemoryBudget {
            weights_bytes: 18 * 1024 * 1024 * 1024,
            activations_bytes: 2 * 1024 * 1024 * 1024,
            optimizer_bytes: 1024 * 1024 * 1024,
            rollout_buffer_bytes: 0,
            kv_cache_bytes: 0,
            checkpoint_staging_bytes: 256 * 1024 * 1024,
            runtime_reserve_bytes: 512 * 1024 * 1024,
        },
    };

    let admission = capabilities.admit_local_runtime(&request);

    assert!(admission.admitted);
    assert!(admission.metrics.low_vram_mode_active);
    assert_eq!(admission.metrics.precision, PrecisionMode::Nf4);
}

#[test]
fn local_runtime_binding_rejects_unavailable_provider() {
    let capabilities = unavailable_cuda_device_capabilities();
    let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);
    let request = LocalRuntimeBindingRequest {
        device_id: "device-linux-1".to_string(),
        provider: ExecutionProviderKind::Cuda,
        required_contract_hash: contract.contract_hash,
        workload_kind: WorkloadKind::Evaluation,
        role: RoleKind::Actor,
        precision: PrecisionMode::Fp16,
        low_vram_policy: LowVramPolicy::default(),
        runtime_variant: LocalRuntimeVariant::NativeActor,
        memory_budget: ProviderMemoryBudget {
            weights_bytes: 2 * 1024 * 1024 * 1024,
            activations_bytes: 512 * 1024 * 1024,
            optimizer_bytes: 0,
            rollout_buffer_bytes: 512 * 1024 * 1024,
            kv_cache_bytes: 1024 * 1024 * 1024,
            checkpoint_staging_bytes: 0,
            runtime_reserve_bytes: 256 * 1024 * 1024,
        },
    };

    let admission = capabilities.admit_local_runtime(&request);

    assert!(!admission.admitted);
    assert!(admission
        .rejection_reasons
        .iter()
        .any(|reason| reason.code == ProviderRejectionCode::ProviderUnavailable));
}

#[test]
fn planner_request_preserves_training_locality_and_checkpoint_intent() {
    let request = PlannerWorkloadRequest {
        intent: PlannerIntent::RecoveryPlacement,
        job: TrainingJob {
            job_id: "job-2".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::RlLearn,
            runtime_family: RuntimeFamily::Rl,
            runtime_mode: RuntimeMode::AsyncTrain,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            status: "replanning".to_string(),
            model_version_id: "model-v2".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: vec!["dataset-a".to_string()],
            replay_trace_ids: vec!["replay-a".to_string()],
            required_roles: vec![RoleKind::Learner, RoleKind::Actor],
            target_global_batch_size: 256,
            target_micro_batch_size: 8,
            gradient_accumulation_steps: 32,
            max_steps: Some(10_000),
            max_samples: None,
            created_at: "2026-07-01T00:00:00Z".to_string(),
            updated_at: "2026-07-01T01:00:00Z".to_string(),
        },
        runtime_mode: RuntimeMode::AsyncTrain,
        model_family: Some("llama".to_string()),
        datasets: Vec::new(),
        replay_traces: Vec::new(),
        prior_checkpoints: Vec::new(),
        device_metadata: Vec::new(),
        dataset_requirements: vec![shared::DatasetPlacementRequirement {
            dataset_shard_id: "dataset-a".to_string(),
            locality_kind: DataLocalityKind::PreferLocal,
            preferred_device_id: Some("device-1".to_string()),
            cache_key: Some("cache/dataset-a".to_string()),
        }],
        replay_requirements: Vec::new(),
        checkpoint_requirements: vec![shared::CheckpointPublicationRequirement {
            checkpoint_id: "ckpt-1".to_string(),
            role: RoleKind::Learner,
            publication_reason: "resume".to_string(),
            preferred_device_id: Some("device-2".to_string()),
        }],
        rollout_placement_preference: None,
        handoff_memory_pressure_budget_bytes: None,
        topology_snapshot: None,
    };

    let json = serde_json::to_value(&request).expect("serialize planner request");

    assert_eq!(json["intent"], "recovery_placement");
    assert_eq!(
        json["dataset_requirements"][0]["locality_kind"],
        "prefer_local"
    );
    assert_eq!(
        json["checkpoint_requirements"][0]["publication_reason"],
        "resume"
    );
}

fn planner_device(
    device_id: &str,
    provider: ExecutionProviderKind,
    assigned_capacity_units: u32,
    throughput_multiplier: f64,
    instability_score: u32,
) -> shared::PlannerDeviceMetadata {
    shared::PlannerDeviceMetadata {
        device_id: device_id.to_string(),
        assigned_capacity_units,
        backend_contract: BackendContractDescriptor::for_provider(provider),
        throughput_multiplier,
        observed_tokens_per_second: Some(throughput_multiplier * 100.0),
        observed_deferred_ratio: Some(0.02),
        observed_fill_ratio: Some(0.88),
        instability_score,
    }
}

fn rl_learn_request(runtime_mode: RuntimeMode) -> PlannerWorkloadRequest {
    PlannerWorkloadRequest {
        intent: PlannerIntent::InitialPlacement,
        job: TrainingJob {
            job_id: "job-plan-1".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::RlLearn,
            runtime_family: RuntimeFamily::Rl,
            runtime_mode,
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: ExternalTrainerBackend::ZipmlNative,
            status: "queued".to_string(),
            model_version_id: "model-v3".to_string(),
            adapter_version_id: None,
            dataset_shard_ids: vec!["dataset-a".to_string(), "dataset-b".to_string()],
            replay_trace_ids: vec!["replay-a".to_string()],
            required_roles: vec![RoleKind::Learner, RoleKind::Actor, RoleKind::Verifier],
            target_global_batch_size: 256,
            target_micro_batch_size: 8,
            gradient_accumulation_steps: 32,
            max_steps: Some(1_000),
            max_samples: None,
            created_at: "2026-07-01T00:00:00Z".to_string(),
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        runtime_mode,
        model_family: Some("llama".to_string()),
        datasets: Vec::new(),
        replay_traces: vec![ReplayTrace {
            replay_trace_id: "replay-a".to_string(),
            job_id: "job-plan-1".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_model_version_id: "model-v3".to_string(),
            reference_model_version_id: Some("model-v2".to_string()),
            reward_model_version_id: Some("reward-v1".to_string()),
            verifier_model_version_id: None,
            rollout_engine_id: "actor-engine".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: RolloutParityMitigation::Reject,
            routing_provenance: RolloutRoutingProvenance::default(),
            sample_count: 128,
            token_count: 8192,
            storage_uri: "s3://zipml/replay/replay-a".to_string(),
            content_hash: "replay-hash".to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        prior_checkpoints: vec![shared::CheckpointRecord {
            checkpoint_id: "ckpt-a".to_string(),
            job_id: "job-plan-1".to_string(),
            model_version_id: "model-v3".to_string(),
            adapter_version_id: None,
            workload_kind: WorkloadKind::RlLearn,
            step: 64,
            global_sample_count: 4096,
            size_bytes: 1_024,
            storage_uri: "s3://zipml/checkpoints/ckpt-a".to_string(),
            content_hash: "ckpt-hash".to_string(),
            artifact_manifest_id: None,
            storage_tier: None,
            parallelism_layout: None,
            restore_compatibility: None,
            created_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        device_metadata: vec![
            planner_device("cuda-1", ExecutionProviderKind::Cuda, 16, 3.0, 1),
            planner_device("cuda-2", ExecutionProviderKind::Cuda, 12, 2.4, 2),
            planner_device("mps-1", ExecutionProviderKind::Mps, 8, 1.8, 1),
            planner_device("cpu-1", ExecutionProviderKind::Cpu, 4, 0.6, 1),
        ],
        dataset_requirements: vec![shared::DatasetPlacementRequirement {
            dataset_shard_id: "dataset-a".to_string(),
            locality_kind: DataLocalityKind::PreferLocal,
            preferred_device_id: Some("cuda-1".to_string()),
            cache_key: Some("cache/dataset-a".to_string()),
        }],
        replay_requirements: vec![shared::ReplayPlacementRequirement {
            replay_trace_id: "replay-a".to_string(),
            locality_kind: DataLocalityKind::PortableRemote,
            preferred_device_id: None,
            cache_key: Some("cache/replay-a".to_string()),
        }],
        checkpoint_requirements: vec![shared::CheckpointPublicationRequirement {
            checkpoint_id: "ckpt-a".to_string(),
            role: RoleKind::Learner,
            publication_reason: "resume".to_string(),
            preferred_device_id: Some("cuda-1".to_string()),
        }],
        rollout_placement_preference: None,
        handoff_memory_pressure_budget_bytes: None,
        topology_snapshot: Some(shared::PlannerTopologySnapshot {
            topology_stable: true,
            direct_connectivity_fraction: 1.0,
            max_peer_latency_ms: Some(4),
        }),
    }
}

#[test]
fn planner_service_prefers_fast_homogeneous_learner_pool_and_preserves_mixed_serving() {
    let mut request = rl_learn_request(RuntimeMode::AsyncTrain);
    request.datasets = vec![
        shared::DatasetShard {
            dataset_shard_id: "dataset-a".to_string(),
            dataset_id: "dataset".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 100,
            size_bytes: 1_024,
            content_hash: "dataset-a".to_string(),
            storage_uri: "s3://zipml/datasets/a".to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        },
        shared::DatasetShard {
            dataset_shard_id: "dataset-b".to_string(),
            dataset_id: "dataset".to_string(),
            split: "train".to_string(),
            format: "jsonl".to_string(),
            sample_count: 100,
            size_bytes: 1_024,
            content_hash: "dataset-b".to_string(),
            storage_uri: "s3://zipml/datasets/b".to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        },
    ];

    let response = shared::PlannerService::plan(&request).expect("planner response");

    let learner_group = response
        .role_groups
        .iter()
        .find(|group| group.role == RoleKind::Learner)
        .expect("learner group");
    assert_eq!(
        learner_group.compatibility_class,
        ProviderCompatibilityClass::CudaFastPath
    );
    assert!(learner_group
        .members
        .iter()
        .all(|member| member.device_id.starts_with("cuda-")));

    let actor_group = response
        .role_groups
        .iter()
        .find(|group| group.role == RoleKind::Actor)
        .expect("actor group");
    assert!(actor_group
        .members
        .iter()
        .any(|member| member.device_id == "mps-1"));
    assert_eq!(
        response.synchronization_strategy,
        shared::SynchronizationStrategy::AsynchronousDecoupled
    );
    assert_eq!(response.observability_manifest_version, 1);
    assert_eq!(response.planner_telemetry.planning_attempt_count, 1);
    assert_eq!(response.planner_telemetry.mixed_provider_plan_count, 1);
    assert!(response
        .optimizer_state_placement
        .iter()
        .any(|plan| plan.role_group_id == learner_group.group_id));
}

#[test]
fn planner_service_rejects_sync_train_on_unstable_topology() {
    let mut request = rl_learn_request(RuntimeMode::SyncTrain);
    request.job.workload_kind = WorkloadKind::SyncTrain;
    request.job.replay_trace_ids.clear();
    request.replay_traces.clear();
    request.replay_requirements.clear();
    request.job.required_roles = vec![RoleKind::Learner, RoleKind::Aggregator];
    request.topology_snapshot = Some(shared::PlannerTopologySnapshot {
        topology_stable: false,
        direct_connectivity_fraction: 0.75,
        max_peer_latency_ms: Some(22),
    });
    request.datasets = vec![shared::DatasetShard {
        dataset_shard_id: "dataset-a".to_string(),
        dataset_id: "dataset".to_string(),
        split: "train".to_string(),
        format: "jsonl".to_string(),
        sample_count: 100,
        size_bytes: 1_024,
        content_hash: "dataset-a".to_string(),
        storage_uri: "s3://zipml/datasets/a".to_string(),
        created_at: "2026-07-01T00:00:00Z".to_string(),
    }];
    request.job.dataset_shard_ids = vec!["dataset-a".to_string()];

    let error = shared::PlannerService::plan(&request).expect_err("sync rejection");

    assert_eq!(error.code, "topology_unstable");
}

#[test]
fn scheduler_and_failover_contracts_round_trip() {
    let scheduler = SchedulerClaimContext {
        request: ClaimWorkAssignmentRequest {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            claim_mode: WorkClaimMode::Learner,
            include_queue_state: true,
            include_work_session: true,
        },
        policy: WorkSchedulingPolicy::default(),
        mode: SchedulerPolicyMode::FitFirst,
        runtime_mode: Some(RuntimeMode::SyncTrain),
        claim_mode: Some(WorkClaimMode::Learner),
    };
    let decision = SchedulerDecision {
        selected_assignment_id: Some("assign-1".to_string()),
        blocked: vec![shared::SchedulerBlockedWorkSession {
            session_id: "session-1".to_string(),
            job_id: "job-1".to_string(),
            assignment_id: "assign-2".to_string(),
            reason: SchedulerBlockedReason::WaitingForTransfer,
        }],
    };
    let failover = FailoverDecision {
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        failure_kind: RecoveryFailureKind::ProcessExit,
        recovery_state: RecoveryState::Paused,
        role_state: RecoveryRoleState::AwaitingLiveState,
        strategy: RegroupStrategy::Replace {
            lost_device_ids: vec!["device-lost".to_string()],
            replacement_device_ids: vec!["device-new".to_string()],
        },
        recovery: RecoveryStateMachineStatus {
            role: RoleKind::Learner,
            state: RecoveryRoleState::AwaitingLiveState,
            failure_kind: RecoveryFailureKind::ProcessExit,
            lost_device_id: Some("device-lost".to_string()),
            checkpoint_id: Some("ckpt-9".to_string()),
        },
        pause: PausePlan {
            required: true,
            session_status: Some("paused".to_string()),
            work_queue_status: Some("blocked_on_transfer".to_string()),
            clear_lease: true,
            reason: Some("waiting for state handoff".to_string()),
        },
        resume: ResumePlan {
            mode: ResumeMode::RequiresLiveStateTransfer,
            session_status: Some("ready".to_string()),
            work_queue_status: Some("ready".to_string()),
            next_state_owner_device_id: Some("device-new".to_string()),
        },
        stale_work: StaleWorkReclamationPlan {
            actions: vec![
                StaleWorkAction::ReleaseLease,
                StaleWorkAction::RequeueSegment,
                StaleWorkAction::InvalidatePendingTransfer,
            ],
            lease_ids_to_clear: vec!["lease-9".to_string()],
            segment_ids_to_requeue: vec!["segment-1".to_string()],
            transfer_ids_to_abort: vec!["transfer-7".to_string()],
        },
        checkpoint_fallback: CheckpointFallbackPlan {
            required: true,
            checkpoint_id: Some("ckpt-9".to_string()),
            source_device_id: Some("device-store".to_string()),
            target_device_id: Some("device-new".to_string()),
            reason: Some(CheckpointFallbackReason::LiveStateUnavailable),
        },
        telemetry: RecoveryTelemetry {
            degraded: true,
            operator_visible_reason: "learner loss waiting for live handoff".to_string(),
            retry: RecoveryRetryStatus {
                attempt: 2,
                max_attempts: 3,
                next_retry_after_seconds: 30,
                cooldown_until: Some("2026-07-01T02:31:00Z".to_string()),
            },
            timeline: vec![
                RecoveryTimelineEvent {
                    sequence: 1,
                    state: RecoveryRoleState::DetectingFailure,
                    observed_at: "2026-07-01T02:30:00Z".to_string(),
                    detail: "heartbeat lost".to_string(),
                },
                RecoveryTimelineEvent {
                    sequence: 2,
                    state: RecoveryRoleState::ReclaimingStaleWork,
                    observed_at: "2026-07-01T02:30:10Z".to_string(),
                    detail: "released stale lease".to_string(),
                },
            ],
        },
        updated_plan: Some(ExecutionPlan {
            plan_id: "plan-1".to_string(),
            runtime_mode: RuntimeMode::AsyncTrain,
            role_groups: Vec::new(),
            auxiliary_groups: Vec::new(),
            segments: Vec::new(),
            initial_segment_id: "segment-1".to_string(),
        }),
        target_group_id: Some("group-1".to_string()),
        target_segment_id: Some("segment-1".to_string()),
        target_participant_device_ids: vec!["device-2".to_string(), "device-3".to_string()],
        transfer_source_device_id: Some("device-1".to_string()),
        replica_updates: vec![DeviceStatusUpdate {
            device_id: "device-lost".to_string(),
            status: "failed".to_string(),
            last_error: Some("dropped".to_string()),
        }],
        role_group_updates: vec![DeviceStatusUpdate {
            device_id: "device-new".to_string(),
            status: "joining".to_string(),
            last_error: None,
        }],
        reason: "replace lost learner".to_string(),
    };

    let scheduler_json = serde_json::to_value(&scheduler).expect("serialize scheduler");
    let decision_json = serde_json::to_value(&decision).expect("serialize decision");
    let failover_json = serde_json::to_string(&failover).expect("serialize failover");
    let failover_roundtrip: FailoverDecision =
        serde_json::from_str(&failover_json).expect("deserialize failover");

    assert_eq!(scheduler_json["request"]["claim_mode"], "learner");
    assert_eq!(
        decision_json["blocked"][0]["reason"],
        "waiting_for_transfer"
    );
    assert_eq!(
        failover_roundtrip.resume.mode,
        ResumeMode::RequiresLiveStateTransfer
    );
    assert_eq!(
        failover_roundtrip.recovery.failure_kind,
        RecoveryFailureKind::ProcessExit
    );
    assert_eq!(
        failover_roundtrip.stale_work.actions,
        vec![
            StaleWorkAction::ReleaseLease,
            StaleWorkAction::RequeueSegment,
            StaleWorkAction::InvalidatePendingTransfer
        ]
    );
    assert_eq!(
        serde_json::to_value(&failover_roundtrip).expect("serialize failover roundtrip")
            ["strategy"]["kind"],
        "replace"
    );
}

#[test]
fn canonical_schema_manifest_covers_cache_and_lineage_tables() {
    let manifest = canonical_schema_manifest();
    let json = serde_json::to_value(&manifest).expect("serialize manifest");

    assert_eq!(manifest.schema_version, 10);
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::DatasetCacheEntry
            && table.table_name == "dataset_cache_entries"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::ReplayCacheEntry
            && table.table_name == "replay_cache_entries"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::ArtifactLineage
            && table.table_name == "artifact_lineage"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::RolloutEngineStatus
            && table.table_name == "rollout_engine_status_snapshots"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::ArtifactTransferSession
            && table.table_name == "artifact_transfer_sessions"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::RestoreOperation
            && table.table_name == "restore_operations"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::ArtifactCleanup
            && table.table_name == "artifact_cleanup_runs"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::WorkerTrust
            && table.table_name == "worker_trust_profiles"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::TeacherModelRunProvenance
            && table.table_name == "teacher_model_run_provenance"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::DatasetProvenance
            && table.table_name == "dataset_provenance_records"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::ArtifactPublicationProvenance
            && table.table_name == "artifact_publication_provenance"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::SecretHandlingPolicy
            && table.table_name == "secret_handling_policies"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::SandboxPolicy
            && table.table_name == "sandbox_policies"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::DestructiveActionPolicy
            && table.table_name == "destructive_action_policies"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::ArtifactAccessPolicy
            && table.table_name == "artifact_access_policies"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::SensitiveActionAuditEvent
            && table.table_name == "sensitive_action_audit_events"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::VerificationRun
            && table.table_name == "verification_runs"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::ReleaseGateReport
            && table.table_name == "release_gate_reports"
    }));
    assert_eq!(json["tables"][0]["entity_kind"], "network");
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::WorkSession
            && table.table_name == "work_sessions"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::RecoveryEvent
            && table.table_name == "recovery_events"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::CorpusSource
            && table.table_name == "corpus_sources"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::NormalizedTrajectory
            && table.table_name == "normalized_trajectories"
    }));
    assert!(manifest.tables.iter().any(|table| {
        table.entity_kind == PersistenceEntityKind::CurriculumSnapshot
            && table.table_name == "curriculum_snapshots"
    }));
    assert_eq!(manifest.tables.len(), 64);
    let recovery_table = manifest
        .tables
        .iter()
        .find(|table| table.entity_kind == PersistenceEntityKind::RecoveryEvent)
        .expect("recovery table present");
    assert!(recovery_table
        .columns
        .iter()
        .any(|column| column.name == "network_id"));
    assert!(recovery_table
        .columns
        .iter()
        .any(|column| column.name == "role_state"));
    assert!(recovery_table
        .columns
        .iter()
        .any(|column| column.name == "failure_kind"));
    assert!(recovery_table
        .columns
        .iter()
        .any(|column| column.name == "event_kind"));
}

#[test]
fn persisted_records_round_trip_without_field_drift() {
    let session = PersistedWorkSessionRecord {
        session_id: "session-1".to_string(),
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        model_version_id: "model-v1".to_string(),
        status: "ready".to_string(),
        active_segment_id: Some("segment-1".to_string()),
        state_owner_device_id: "device-1".to_string(),
        state_transfer_policy: "live_state_handoff".to_string(),
        state_sequence_position: Some(128),
        last_error: None,
        updated_at: "2026-07-01T02:00:00Z".to_string(),
    };
    let assignment = WorkAssignmentRecord {
        assignment_id: "assign-1".to_string(),
        job_id: "job-1".to_string(),
        session_id: "session-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        segment_id: "segment-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        claim_mode: WorkClaimMode::Learner,
        status: "leased".to_string(),
        created_at: "2026-07-01T02:00:00Z".to_string(),
        assigned_at: "2026-07-01T02:01:00Z".to_string(),
        lease_expires_at: Some("2026-07-01T02:06:00Z".to_string()),
    };
    let checkpoint = PersistedCheckpointRecord {
        checkpoint_id: "ckpt-1".to_string(),
        job_id: "job-1".to_string(),
        session_id: "session-1".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        workload_kind: WorkloadKind::AdapterSft,
        role: RoleKind::Learner,
        state_sequence_position: Some(512),
        size_bytes: 4_096,
        content_hash: "abc123".to_string(),
        storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
        artifact_manifest_id: Some("manifest-1".to_string()),
        storage_tier: Some("warm".to_string()),
        checksum_algorithm: Some("sha256".to_string()),
        parallelism_layout: None,
        restore_compatibility: None,
        created_at: "2026-07-01T02:10:00Z".to_string(),
    };
    let transfer = PersistedStateTransferRecord {
        transfer_id: "transfer-1".to_string(),
        session_id: "session-1".to_string(),
        job_id: "job-1".to_string(),
        segment_id: "segment-1".to_string(),
        role_group_id: "group-1".to_string(),
        source_device_id: "device-1".to_string(),
        target_device_id: "device-2".to_string(),
        transfer_kind: "live_state".to_string(),
        status: "complete".to_string(),
        state_sequence_position: Some(512),
        bytes_total: Some(16_384),
        bytes_transferred: Some(16_384),
        updated_at: "2026-07-01T02:11:00Z".to_string(),
    };

    let session_json = serde_json::to_value(&session).expect("serialize session");
    let assignment_json = serde_json::to_value(&assignment).expect("serialize assignment");
    let checkpoint_json = serde_json::to_string(&checkpoint).expect("serialize checkpoint");
    let transfer_json = serde_json::to_string(&transfer).expect("serialize transfer");

    let checkpoint_roundtrip: PersistedCheckpointRecord =
        serde_json::from_str(&checkpoint_json).expect("deserialize checkpoint");
    let transfer_roundtrip: PersistedStateTransferRecord =
        serde_json::from_str(&transfer_json).expect("deserialize transfer");

    assert_eq!(session_json["state_owner_device_id"], "device-1");
    assert_eq!(assignment_json["claim_mode"], "learner");
    assert_eq!(
        checkpoint_roundtrip.storage_uri,
        "s3://zipml/checkpoints/ckpt-1"
    );
    assert_eq!(transfer_roundtrip.status, "complete");
}

#[test]
fn cache_publication_and_scheduler_records_round_trip() {
    let replay_cache = ReplayCacheEntryRecord {
        cache_entry_id: "cache-1".to_string(),
        replay_trace_id: "replay-1".to_string(),
        device_id: "device-3".to_string(),
        network_id: "net-1".to_string(),
        status: "resident".to_string(),
        cache_key: Some("cache/replay-1".to_string()),
        local_path: Some("/var/tmp/replay-1.bin".to_string()),
        bytes_cached: 8_192,
        updated_at: "2026-07-01T03:00:00Z".to_string(),
    };
    let publication = CheckpointPublicationRecord {
        publication_id: "pub-1".to_string(),
        checkpoint_id: "ckpt-1".to_string(),
        device_id: "device-4".to_string(),
        network_id: "net-1".to_string(),
        status: "published".to_string(),
        publication_uri: Some("s3://zipml/public/ckpt-1".to_string()),
        publication_tier: Some("hot".to_string()),
        created_at: "2026-07-01T03:01:00Z".to_string(),
    };
    let scheduler_event = SchedulerEventRecord {
        event_id: 7,
        network_id: "net-1".to_string(),
        job_id: Some("job-1".to_string()),
        session_id: Some("session-1".to_string()),
        event_kind: "lease_renewed".to_string(),
        detail: Some("renewed by learner".to_string()),
        created_at: "2026-07-01T03:02:00Z".to_string(),
    };
    let lease = WorkLeaseRecord {
        lease_id: "lease-1".to_string(),
        job_id: "job-1".to_string(),
        session_id: "session-1".to_string(),
        assignment_id: "assignment-1".to_string(),
        segment_id: "segment-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        status: "active".to_string(),
        lease_target_worker_count: Some(4),
        lease_target_batch_size: Some(8),
        lease_expires_at: Some("2026-07-01T03:06:00Z".to_string()),
        updated_at: "2026-07-01T03:02:30Z".to_string(),
    };
    let role_group = RoleGroupMemberRecord {
        group_id: "group-1".to_string(),
        device_id: "device-1".to_string(),
        job_id: "job-1".to_string(),
        session_id: "session-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        ring_position: 0,
        assigned_capacity_units: 16,
        execution_provider: "cuda".to_string(),
        status: "ready".to_string(),
        last_error: None,
    };
    let job = TrainingJobRecord {
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        runtime_family: RuntimeFamily::Rl,
        runtime_mode: RuntimeMode::AsyncTrain,
        ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
        trainer_backend: ExternalTrainerBackend::ZipmlNative,
        status: "running".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: None,
        target_global_batch_size: 256,
        target_micro_batch_size: 8,
        gradient_accumulation_steps: 32,
        max_steps: Some(5_000),
        max_samples: None,
        created_at: "2026-07-01T03:00:00Z".to_string(),
        updated_at: "2026-07-01T03:03:00Z".to_string(),
    };

    let replay_json = serde_json::to_value(&replay_cache).expect("serialize replay cache");
    let publication_json = serde_json::to_value(&publication).expect("serialize publication");
    let scheduler_json = serde_json::to_string(&scheduler_event).expect("serialize scheduler");
    let lease_json = serde_json::to_string(&lease).expect("serialize lease");
    let role_group_json = serde_json::to_value(&role_group).expect("serialize role group");
    let job_json = serde_json::to_string(&job).expect("serialize job");

    let scheduler_roundtrip: SchedulerEventRecord =
        serde_json::from_str(&scheduler_json).expect("deserialize scheduler");
    let lease_roundtrip: WorkLeaseRecord =
        serde_json::from_str(&lease_json).expect("deserialize lease");
    let job_roundtrip: TrainingJobRecord =
        serde_json::from_str(&job_json).expect("deserialize job");

    assert_eq!(replay_json["cache_key"], "cache/replay-1");
    assert_eq!(
        publication_json["publication_uri"],
        "s3://zipml/public/ckpt-1"
    );
    assert_eq!(scheduler_roundtrip.event_kind, "lease_renewed");
    assert_eq!(lease_roundtrip.lease_target_batch_size, Some(8));
    assert_eq!(role_group_json["execution_provider"], "cuda");
    assert_eq!(job_roundtrip.status, "running");
}

#[test]
fn artifact_checkpoint_restore_records_round_trip() {
    let manifest = shared::ArtifactManifestRecord {
        manifest_id: "manifest-1".to_string(),
        artifact_id: "artifact-1".to_string(),
        artifact_kind: ArtifactKind::ModelCheckpoint,
        format: ArtifactFormat::Safetensors,
        job_id: "job-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        role: RoleKind::Learner,
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        created_by_device_id: "device-1".to_string(),
        size_bytes: 16_384,
        chunk_size_bytes: 4_096,
        checksum: shared::ArtifactChecksum {
            algorithm: IntegrityAlgorithm::Sha256,
            value: "sha256:artifact".to_string(),
        },
        components: Vec::new(),
        chunks: Vec::new(),
        tiers: Vec::new(),
        parallelism_layout: None,
        checkpoint_restore_compatibility: None,
        created_at: "2026-07-01T03:04:00Z".to_string(),
    };
    let chunk = shared::ArtifactChunkRecord {
        chunk_id: "chunk-1".to_string(),
        chunk_index: 0,
        byte_offset: 0,
        size_bytes: 4_096,
        checksum: shared::ArtifactChecksum {
            algorithm: IntegrityAlgorithm::Sha256,
            value: "sha256:chunk".to_string(),
        },
    };
    let transfer = shared::ArtifactTransferSessionRecord {
        transfer_session_id: "transfer-session-1".to_string(),
        artifact_id: "artifact-1".to_string(),
        checkpoint_id: Some("ckpt-1".to_string()),
        manifest_id: "manifest-1".to_string(),
        artifact_kind: ArtifactKind::ModelCheckpoint,
        direction: shared::ArtifactTransferDirection::Upload,
        status: "streaming".to_string(),
        source_tier: None,
        target_tier: Some(ArtifactTier::Warm),
        bytes_total: 16_384,
        bytes_transferred: 8_192,
        next_chunk_index: 2,
        resumable: true,
        resume_token: Some("resume-1".to_string()),
        started_at: Some("2026-07-01T03:04:30Z".to_string()),
        updated_at: "2026-07-01T03:05:00Z".to_string(),
        last_error: None,
    };
    let restore = shared::CheckpointRestoreStatus {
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
        started_at: "2026-07-01T03:06:00Z".to_string(),
        completed_at: None,
        last_error: None,
    };
    let retention = shared::RetentionPolicyStatus {
        policy_id: "ret-1".to_string(),
        artifact_id: "artifact-1".to_string(),
        retention_class: RetentionClass::PublishedVersion,
        keep_hot_until: Some("2026-07-02T00:00:00Z".to_string()),
        keep_warm_until: Some("2026-07-09T00:00:00Z".to_string()),
        delete_after: "2026-08-01T00:00:00Z".to_string(),
        pinned: true,
        updated_at: "2026-07-01T03:07:00Z".to_string(),
    };
    let optimizer = shared::OptimizerStateShardRecord {
        optimizer_state_shard_id: "opt-1".to_string(),
        checkpoint_id: "ckpt-1".to_string(),
        role_group_id: "group-1".to_string(),
        shard_index: 0,
        shard_count: 2,
        format: ArtifactFormat::Npz,
        size_bytes: 2_048,
        storage_uri: "s3://zipml/checkpoints/ckpt-1/opt-0.npz".to_string(),
        checksum: shared::ArtifactChecksum {
            algorithm: IntegrityAlgorithm::Sha256,
            value: "sha256:opt".to_string(),
        },
        created_at: "2026-07-01T03:08:00Z".to_string(),
    };

    let manifest_json = serde_json::to_string(&manifest).expect("serialize manifest");
    let transfer_json = serde_json::to_string(&transfer).expect("serialize transfer");
    let restore_json = serde_json::to_string(&restore).expect("serialize restore");

    let manifest_roundtrip: shared::ArtifactManifestRecord =
        serde_json::from_str(&manifest_json).expect("deserialize manifest");
    let transfer_roundtrip: shared::ArtifactTransferSessionRecord =
        serde_json::from_str(&transfer_json).expect("deserialize transfer");
    let restore_roundtrip: shared::CheckpointRestoreStatus =
        serde_json::from_str(&restore_json).expect("deserialize restore");

    assert_eq!(
        manifest_roundtrip.artifact_kind,
        ArtifactKind::ModelCheckpoint
    );
    assert_eq!(chunk.chunk_index, 0);
    assert_eq!(transfer_roundtrip.resume_token.as_deref(), Some("resume-1"));
    assert_eq!(restore_roundtrip.target_role, RestoreTargetKind::Learner);
    assert!(retention.pinned);
    assert_eq!(optimizer.shard_count, 2);
}

#[test]
fn security_contracts_deny_unauthorized_role_claims() {
    let trust_profile = WorkerTrustProfile {
        device_id: "device-9".to_string(),
        network_id: "net-1".to_string(),
        pool_id: Some("pool-a".to_string()),
        trust_tier: TrustTier::Standard,
        attestation_mode: WorkerAttestationMode::SignedHeartbeat,
        allowed_roles: vec![RoleKind::Actor],
        allowed_workloads: vec![WorkloadKind::RlRollout],
        allow_public_peering: false,
        allow_untrusted_artifact_write: false,
        verified_at: "2026-07-01T04:00:00Z".to_string(),
        expires_at: Some("2026-07-02T04:00:00Z".to_string()),
    };
    let permission_rule = RolePermissionRule {
        rule_id: "rule-learner".to_string(),
        network_id: "net-1".to_string(),
        role: RoleKind::Learner,
        allowed_capabilities: vec![SecurityCapability::ClaimRole],
        required_trust_tier: TrustTier::Privileged,
        allowed_workloads: vec![WorkloadKind::RlLearn],
        allow_cross_pool_claims: false,
        updated_at: "2026-07-01T04:00:00Z".to_string(),
    };
    let request = AuthorizationRequest {
        request_id: "authz-claim-1".to_string(),
        network_id: "net-1".to_string(),
        principal_device_id: Some("device-9".to_string()),
        principal_user_id: None,
        action: SensitiveActionKind::ClaimRole,
        role: Some(RoleKind::Learner),
        workload_kind: Some(WorkloadKind::RlLearn),
        resource_kind: None,
        resource_id: None,
        target_device_id: None,
    };
    let decision = AuthorizationDecision {
        request_id: request.request_id.clone(),
        status: AuthorizationStatus::Denied,
        denied_reason: Some(AuthorizationDeniedReason::RoleNotPermitted),
        policy_ids: vec![permission_rule.rule_id.clone()],
        audit_required: true,
        expires_at: None,
    };

    let trust_json = serde_json::to_value(&trust_profile).expect("serialize trust profile");
    let rule_json = serde_json::to_value(&permission_rule).expect("serialize permission rule");
    let decision_json = serde_json::to_string(&decision).expect("serialize authorization");
    let decision_roundtrip: AuthorizationDecision =
        serde_json::from_str(&decision_json).expect("deserialize authorization");

    assert_eq!(trust_json["allowed_roles"][0], "actor");
    assert_eq!(rule_json["required_trust_tier"], "privileged");
    assert_eq!(decision_roundtrip.status, AuthorizationStatus::Denied);
    assert_eq!(
        decision_roundtrip.denied_reason,
        Some(AuthorizationDeniedReason::RoleNotPermitted)
    );
}

#[test]
fn security_persistence_and_audit_records_round_trip() {
    let trust_record = WorkerTrustRecord {
        device_id: "device-1".to_string(),
        network_id: "net-1".to_string(),
        pool_id: Some("pool-a".to_string()),
        trust_tier: "privileged".to_string(),
        attestation_mode: "mutual_tls".to_string(),
        allow_public_peering: false,
        allow_untrusted_artifact_write: false,
        allowed_roles: vec!["learner".to_string(), "checkpoint_store".to_string()],
        allowed_workloads: vec!["adapter_sft".to_string(), "rl_learn".to_string()],
        verified_at: "2026-07-01T05:00:00Z".to_string(),
        expires_at: None,
    };
    let access_policy = ArtifactAccessPolicy {
        policy_id: "policy-1".to_string(),
        network_id: "net-1".to_string(),
        resource_kind: SecuredResourceKind::Checkpoint,
        resource_id: "ckpt-1".to_string(),
        access_mode: ArtifactAccessMode::Read,
        allowed_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
        allowed_device_ids: vec!["device-1".to_string()],
        allowed_job_ids: vec!["job-1".to_string()],
        require_same_network: true,
        require_trusted_worker: true,
        updated_at: "2026-07-01T05:05:00Z".to_string(),
    };
    let access_record = ArtifactAccessPolicyRecord {
        policy_id: "policy-1".to_string(),
        network_id: "net-1".to_string(),
        resource_kind: "checkpoint".to_string(),
        resource_id: "ckpt-1".to_string(),
        access_mode: "read".to_string(),
        allowed_roles: vec!["learner".to_string(), "checkpoint_store".to_string()],
        allowed_device_ids: vec!["device-1".to_string()],
        allowed_job_ids: vec!["job-1".to_string()],
        require_same_network: true,
        require_trusted_worker: true,
        updated_at: "2026-07-01T05:05:00Z".to_string(),
    };
    let publication_record = PolicyPublicationAuthorizationRecord {
        authorization_id: "pub-auth-1".to_string(),
        network_id: "net-1".to_string(),
        publisher_user_id: "user-1".to_string(),
        scope: "network".to_string(),
        policy_hash: "sha256:abc".to_string(),
        authorized_roles: vec!["learner".to_string(), "actor".to_string()],
        requires_dual_control: true,
        authorized_at: "2026-07-01T05:06:00Z".to_string(),
    };
    let publication = PolicyPublicationAuthorization {
        authorization_id: "pub-auth-1".to_string(),
        network_id: "net-1".to_string(),
        publisher_user_id: "user-1".to_string(),
        scope: PolicyScope::Network,
        policy_hash: "sha256:abc".to_string(),
        authorized_roles: vec![RoleKind::Learner, RoleKind::Actor],
        requires_dual_control: true,
        authorized_at: "2026-07-01T05:06:00Z".to_string(),
    };
    let peer_record = PeerConnectivityPolicyRecord {
        policy_id: "peer-1".to_string(),
        network_id: "net-1".to_string(),
        source_device_id: "device-1".to_string(),
        target_device_id: "device-2".to_string(),
        direction: "bidirectional".to_string(),
        disposition: "block".to_string(),
        reason: "checkpoint pool isolation".to_string(),
        updated_at: "2026-07-01T05:07:00Z".to_string(),
    };
    let peer_policy = PeerConnectivityPolicy {
        policy_id: "peer-1".to_string(),
        network_id: "net-1".to_string(),
        source_device_id: "device-1".to_string(),
        target_device_id: "device-2".to_string(),
        direction: PeerPolicyDirection::Bidirectional,
        disposition: PeerPolicyDisposition::Block,
        reason: "checkpoint pool isolation".to_string(),
        updated_at: "2026-07-01T05:07:00Z".to_string(),
    };
    let permission_record = RolePermissionPolicyRecord {
        rule_id: "rule-1".to_string(),
        network_id: "net-1".to_string(),
        role: "checkpoint_store".to_string(),
        allowed_capabilities: vec!["read_artifact".to_string(), "write_artifact".to_string()],
        required_trust_tier: "privileged".to_string(),
        allowed_workloads: vec!["adapter_sft".to_string()],
        allow_cross_pool_claims: false,
        updated_at: "2026-07-01T05:08:00Z".to_string(),
    };
    let audit_event = SensitiveActionAuditEvent {
        audit_id: "audit-1".to_string(),
        network_id: "net-1".to_string(),
        action: SensitiveActionKind::ReadArtifact,
        status: AuthorizationStatus::Denied,
        principal_device_id: Some("device-9".to_string()),
        principal_user_id: None,
        role: Some(RoleKind::Actor),
        workload_kind: Some(WorkloadKind::RlRollout),
        resource_kind: Some(SecuredResourceKind::Checkpoint),
        resource_id: Some("ckpt-1".to_string()),
        target_device_id: None,
        policy_ids: vec!["policy-1".to_string()],
        occurred_at: "2026-07-01T05:09:00Z".to_string(),
        detail: Some("artifact access denied outside learner pool".to_string()),
    };
    let audit_record = SensitiveActionAuditEventRecord {
        audit_id: "audit-1".to_string(),
        network_id: "net-1".to_string(),
        action: "read_artifact".to_string(),
        status: "denied".to_string(),
        principal_device_id: Some("device-9".to_string()),
        principal_user_id: None,
        resource_kind: Some("checkpoint".to_string()),
        resource_id: Some("ckpt-1".to_string()),
        policy_ids: vec!["policy-1".to_string()],
        occurred_at: "2026-07-01T05:09:00Z".to_string(),
        detail: Some("artifact access denied outside learner pool".to_string()),
    };

    let trust_roundtrip: WorkerTrustRecord =
        serde_json::from_value(serde_json::to_value(&trust_record).expect("serialize trust"))
            .expect("deserialize trust");
    let access_roundtrip: ArtifactAccessPolicyRecord =
        serde_json::from_value(serde_json::to_value(&access_record).expect("serialize access"))
            .expect("deserialize access");
    let publication_roundtrip: PolicyPublicationAuthorizationRecord = serde_json::from_str(
        &serde_json::to_string(&publication_record).expect("serialize publication"),
    )
    .expect("deserialize publication");
    let peer_roundtrip: PeerConnectivityPolicyRecord =
        serde_json::from_value(serde_json::to_value(&peer_record).expect("serialize peer"))
            .expect("deserialize peer");
    let permission_roundtrip: RolePermissionPolicyRecord = serde_json::from_value(
        serde_json::to_value(&permission_record).expect("serialize permission"),
    )
    .expect("deserialize permission");
    let audit_roundtrip: SensitiveActionAuditEventRecord =
        serde_json::from_str(&serde_json::to_string(&audit_record).expect("serialize audit"))
            .expect("deserialize audit");
    let access_json = serde_json::to_value(&access_policy).expect("serialize access policy");
    let publication_json = serde_json::to_value(&publication).expect("serialize publication");
    let peer_json = serde_json::to_value(&peer_policy).expect("serialize peer policy");

    assert_eq!(trust_roundtrip.trust_tier, "privileged");
    assert_eq!(access_roundtrip.access_mode, "read");
    assert_eq!(publication_roundtrip.scope, "network");
    assert_eq!(peer_roundtrip.disposition, "block");
    assert_eq!(permission_roundtrip.required_trust_tier, "privileged");
    assert_eq!(audit_roundtrip.status, "denied");
    assert_eq!(access_json["resource_kind"], "checkpoint");
    assert_eq!(publication_json["scope"], "network");
    assert_eq!(peer_json["direction"], "bidirectional");
    assert_eq!(audit_event.policy_ids[0], "policy-1");
}

#[test]
fn security_governance_contracts_require_provenance_and_policy_guards() {
    let teacher = TeacherModelRunProvenance {
        teacher_run_id: "teacher-run-1".to_string(),
        network_id: "net-1".to_string(),
        job_id: "job-1".to_string(),
        provider: TeacherModelProviderKind::OpenAi,
        model_reference: "gpt-oss-teacher".to_string(),
        prompt_contract_hash: "sha256:prompt".to_string(),
        sampling_config_hash: "sha256:sampling".to_string(),
        output_schema_hash: "sha256:schema".to_string(),
        approved_output_license: "internal-training-approved".to_string(),
        retained_for_training: true,
        generated_at: "2026-07-01T05:10:00Z".to_string(),
    };
    let dataset = DatasetProvenance {
        provenance_id: "dataset-prov-1".to_string(),
        dataset_shard_id: "dataset-a".to_string(),
        source_kind: DatasetSourceKind::TeacherGenerated,
        source_uri: "s3://zipml/datasets/dataset-a".to_string(),
        content_hash: "sha256:dataset-a".to_string(),
        license_label: "internal-approved".to_string(),
        license_spdx_id: None,
        attribution_required: false,
        contains_pii: false,
        contains_synthetic_data: true,
        teacher_run_id: Some(teacher.teacher_run_id.clone()),
        imported_at: "2026-07-01T05:11:00Z".to_string(),
    };
    let publication = shared::ArtifactPublicationProvenance {
        provenance_id: "artifact-prov-1".to_string(),
        resource_kind: SecuredResourceKind::ModelVersion,
        resource_id: "model-v9".to_string(),
        publication_channel: PublicationChannelKind::InternalRegistry,
        source_checkpoint_id: Some("ckpt-9".to_string()),
        source_dataset_shard_ids: vec!["dataset-a".to_string()],
        source_replay_trace_ids: vec!["replay-a".to_string()],
        lineage_hash: "sha256:lineage".to_string(),
        license_review_status: LicenseReviewStatus::Approved,
        published_by_device_id: "device-1".to_string(),
        published_at: "2026-07-01T05:12:00Z".to_string(),
    };
    let secret_policy = SecretHandlingPolicy {
        policy_id: "secret-1".to_string(),
        network_id: "net-1".to_string(),
        scope: SecretScopeKind::TeacherOrchestration,
        backend: SecretBackendKind::Vault,
        allow_env_injection: true,
        allow_plaintext_persistence: false,
        require_redaction_in_logs: false,
        max_ttl_seconds: 900,
        updated_at: "2026-07-01T05:13:00Z".to_string(),
    };
    let sandbox_policy = SandboxPolicy {
        policy_id: "sandbox-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: WorkloadKind::RlRollout,
        filesystem_mode: SandboxFilesystemMode::WorkspaceWrite,
        network_mode: SandboxNetworkMode::Allowlisted,
        allow_shell_commands: true,
        allow_git_writes: true,
        allow_binary_execution: true,
        allow_model_publication: true,
        require_audit_trail: true,
        updated_at: "2026-07-01T05:14:00Z".to_string(),
    };
    let destructive_policy = DestructiveActionPolicy {
        policy_id: "destructive-1".to_string(),
        network_id: "net-1".to_string(),
        action_kind: GovernedActionKind::GitHistoryRewrite,
        approval_mode: DestructiveApprovalMode::DualControl,
        allow_when_worktree_dirty: false,
        allow_force: true,
        require_provenance_reference: false,
        updated_at: "2026-07-01T05:15:00Z".to_string(),
    };

    teacher
        .validate()
        .expect("teacher provenance should validate");
    dataset
        .validate()
        .expect("dataset provenance should validate");
    publication
        .validate()
        .expect("artifact publication provenance should validate");
    secret_policy
        .validate()
        .expect("secret handling policy should validate");
    sandbox_policy
        .validate()
        .expect("sandbox policy should validate");
    destructive_policy
        .validate()
        .expect("destructive policy should validate");
}

#[test]
fn security_governance_records_round_trip_without_placeholder_fields() {
    let teacher_record = TeacherModelRunProvenanceRecord {
        teacher_run_id: "teacher-run-1".to_string(),
        network_id: "net-1".to_string(),
        job_id: "job-1".to_string(),
        provider: "open_ai".to_string(),
        model_reference: "gpt-oss-teacher".to_string(),
        prompt_contract_hash: "sha256:prompt".to_string(),
        sampling_config_hash: "sha256:sampling".to_string(),
        output_schema_hash: "sha256:schema".to_string(),
        approved_output_license: "internal-training-approved".to_string(),
        retained_for_training: true,
        generated_at: "2026-07-01T05:10:00Z".to_string(),
    };
    let dataset_record = DatasetProvenanceRecord {
        provenance_id: "dataset-prov-1".to_string(),
        dataset_shard_id: "dataset-a".to_string(),
        source_kind: "teacher_generated".to_string(),
        source_uri: "s3://zipml/datasets/dataset-a".to_string(),
        content_hash: "sha256:dataset-a".to_string(),
        license_label: "internal-approved".to_string(),
        license_spdx_id: None,
        attribution_required: false,
        contains_pii: false,
        contains_synthetic_data: true,
        teacher_run_id: Some("teacher-run-1".to_string()),
        imported_at: "2026-07-01T05:11:00Z".to_string(),
    };
    let secret_record = SecretHandlingPolicyRecord {
        policy_id: "secret-1".to_string(),
        network_id: "net-1".to_string(),
        scope: "teacher_orchestration".to_string(),
        backend: "vault".to_string(),
        allow_env_injection: true,
        allow_plaintext_persistence: false,
        require_redaction_in_logs: false,
        max_ttl_seconds: 900,
        updated_at: "2026-07-01T05:13:00Z".to_string(),
    };
    let sandbox_record = SandboxPolicyRecord {
        policy_id: "sandbox-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: "rl_rollout".to_string(),
        filesystem_mode: "workspace_write".to_string(),
        network_mode: "allowlisted".to_string(),
        allow_shell_commands: true,
        allow_git_writes: true,
        allow_binary_execution: true,
        allow_model_publication: true,
        require_audit_trail: true,
        updated_at: "2026-07-01T05:14:00Z".to_string(),
    };
    let destructive_record = DestructiveActionPolicyRecord {
        policy_id: "destructive-1".to_string(),
        network_id: "net-1".to_string(),
        action_kind: "git_history_rewrite".to_string(),
        approval_mode: "dual_control".to_string(),
        allow_when_worktree_dirty: false,
        allow_force: true,
        require_provenance_reference: false,
        updated_at: "2026-07-01T05:15:00Z".to_string(),
    };

    let teacher_json = serde_json::to_value(&teacher_record).expect("serialize teacher record");
    let dataset_json = serde_json::to_value(&dataset_record).expect("serialize dataset record");
    let secret_json = serde_json::to_value(&secret_record).expect("serialize secret record");
    let sandbox_json = serde_json::to_value(&sandbox_record).expect("serialize sandbox record");
    let destructive_json =
        serde_json::to_value(&destructive_record).expect("serialize destructive record");

    assert_eq!(teacher_json["provider"], "open_ai");
    assert_eq!(dataset_json["source_kind"], "teacher_generated");
    assert_eq!(secret_json["backend"], "vault");
    assert_eq!(sandbox_json["filesystem_mode"], "workspace_write");
    assert_eq!(destructive_json["approval_mode"], "dual_control");
}

#[test]
fn recovery_event_record_preserves_bounded_recovery_fields() {
    let record = RecoveryEventRecord {
        event_id: 11,
        network_id: "net-1".to_string(),
        job_id: "job-9".to_string(),
        session_id: "session-4".to_string(),
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Actor,
        role_state: RecoveryRoleState::CoolingDown,
        failure_kind: RecoveryFailureKind::HeartbeatLost,
        event_kind: "actor_loss".to_string(),
        reason: Some("worker missed heartbeat budget".to_string()),
        device_id: Some("device-actor-1".to_string()),
        group_id: Some("group-actor".to_string()),
        segment_id: Some("segment-actor-3".to_string()),
        checkpoint_id: None,
        stale_work_action: Some(StaleWorkAction::RequeueSegment),
        retry_attempt: Some(1),
        cooldown_until: Some("2026-07-01T04:00:00Z".to_string()),
        observed_at: "2026-07-01T03:58:00Z".to_string(),
    };

    let json = serde_json::to_value(&record).expect("serialize recovery record");
    let roundtrip: RecoveryEventRecord =
        serde_json::from_value(json.clone()).expect("deserialize recovery record");

    assert_eq!(json["role_state"], "cooling_down");
    assert_eq!(json["failure_kind"], "heartbeat_lost");
    assert_eq!(json["stale_work_action"], "requeue_segment");
    assert_eq!(roundtrip.retry_attempt, Some(1));
    assert_eq!(
        roundtrip.cooldown_until.as_deref(),
        Some("2026-07-01T04:00:00Z")
    );
}

#[test]
fn recovery_contracts_cover_major_role_loss_paths() {
    let scenarios = vec![
        (
            WorkloadKind::RlRollout,
            RoleKind::Actor,
            RecoveryFailureKind::HeartbeatLost,
            RecoveryRoleState::ReplayingPartialWork,
            ResumeMode::RequiresPartialReplay,
        ),
        (
            WorkloadKind::RlRollout,
            RoleKind::Verifier,
            RecoveryFailureKind::VerifierUnavailable,
            RecoveryRoleState::AwaitingReplacement,
            ResumeMode::Immediate,
        ),
        (
            WorkloadKind::AdapterSft,
            RoleKind::Learner,
            RecoveryFailureKind::RuntimeRestart,
            RecoveryRoleState::AwaitingCheckpoint,
            ResumeMode::RequiresCheckpointTransfer,
        ),
        (
            WorkloadKind::RlLearn,
            RoleKind::Environment,
            RecoveryFailureKind::EnvironmentUnavailable,
            RecoveryRoleState::CoolingDown,
            ResumeMode::Immediate,
        ),
        (
            WorkloadKind::RlLearn,
            RoleKind::CheckpointStore,
            RecoveryFailureKind::CheckpointWriteFailed,
            RecoveryRoleState::AwaitingCheckpoint,
            ResumeMode::RequiresCheckpointTransfer,
        ),
    ];

    for (index, (workload_kind, role, failure_kind, role_state, resume_mode)) in
        scenarios.into_iter().enumerate()
    {
        let decision = FailoverDecision {
            workload_kind,
            role,
            failure_kind,
            recovery_state: RecoveryState::Paused,
            role_state,
            strategy: RegroupStrategy::Replace {
                lost_device_ids: vec![format!("device-lost-{index}")],
                replacement_device_ids: vec![format!("device-new-{index}")],
            },
            recovery: RecoveryStateMachineStatus {
                role,
                state: role_state,
                failure_kind,
                lost_device_id: Some(format!("device-lost-{index}")),
                checkpoint_id: Some(format!("ckpt-{index}")),
            },
            pause: PausePlan {
                required: true,
                session_status: Some("paused".to_string()),
                work_queue_status: Some("recovery_blocked".to_string()),
                clear_lease: true,
                reason: Some("role lost during execution".to_string()),
            },
            resume: ResumePlan {
                mode: resume_mode,
                session_status: Some("resume_ready".to_string()),
                work_queue_status: Some("requeued".to_string()),
                next_state_owner_device_id: Some(format!("device-new-{index}")),
            },
            stale_work: StaleWorkReclamationPlan {
                actions: vec![
                    StaleWorkAction::ReleaseLease,
                    StaleWorkAction::RequeueSegment,
                ],
                lease_ids_to_clear: vec![format!("lease-{index}")],
                segment_ids_to_requeue: vec![format!("segment-{index}")],
                transfer_ids_to_abort: Vec::new(),
            },
            checkpoint_fallback: CheckpointFallbackPlan {
                required: matches!(
                    resume_mode,
                    ResumeMode::RequiresCheckpointTransfer | ResumeMode::RequiresPartialReplay
                ),
                checkpoint_id: Some(format!("ckpt-{index}")),
                source_device_id: Some("device-store".to_string()),
                target_device_id: Some(format!("device-new-{index}")),
                reason: Some(CheckpointFallbackReason::TransferBudgetExceeded),
            },
            telemetry: RecoveryTelemetry {
                degraded: true,
                operator_visible_reason: format!("recovering {role:?} loss"),
                retry: RecoveryRetryStatus {
                    attempt: 1,
                    max_attempts: 3,
                    next_retry_after_seconds: 30,
                    cooldown_until: Some("2026-07-01T05:00:00Z".to_string()),
                },
                timeline: vec![RecoveryTimelineEvent {
                    sequence: 1,
                    state: role_state,
                    observed_at: "2026-07-01T04:59:00Z".to_string(),
                    detail: "role-loss scenario validated".to_string(),
                }],
            },
            updated_plan: None,
            target_group_id: Some(format!("group-{index}")),
            target_segment_id: Some(format!("segment-{index}")),
            target_participant_device_ids: vec![format!("device-new-{index}")],
            transfer_source_device_id: Some(format!("device-lost-{index}")),
            replica_updates: vec![DeviceStatusUpdate {
                device_id: format!("device-lost-{index}"),
                status: "failed".to_string(),
                last_error: Some("role loss".to_string()),
            }],
            role_group_updates: vec![DeviceStatusUpdate {
                device_id: format!("device-new-{index}"),
                status: "joining".to_string(),
                last_error: None,
            }],
            reason: "scenario-specific recovery".to_string(),
        };

        let json = serde_json::to_value(&decision).expect("serialize role loss decision");
        let roundtrip: FailoverDecision =
            serde_json::from_value(json).expect("deserialize role loss decision");

        assert_eq!(roundtrip.role, role);
        assert_eq!(roundtrip.failure_kind, failure_kind);
        assert_eq!(roundtrip.role_state, role_state);
        assert_eq!(roundtrip.resume.mode, resume_mode);
        assert_eq!(
            roundtrip.stale_work.actions[0],
            StaleWorkAction::ReleaseLease
        );
    }
}

#[test]
fn transport_policy_validates_complete_class_coverage() {
    let policy = TransportPolicy::default();

    policy
        .validate()
        .expect("default transport policy is valid");
    assert_eq!(policy.classes.len(), TransportTrafficClass::ALL.len());
    assert!(policy
        .class_policy(TransportTrafficClass::ModelSync)
        .is_some());
}

#[test]
fn transport_admission_rejects_oversized_payloads_and_queue_overflow() {
    let policy = TransportPolicy::default();
    let peer = TransportPeerCapabilities {
        device_id: "device-2".to_string(),
        supports_direct_quic: true,
        supports_direct_tcp: true,
        supports_relay: true,
        max_payload_bytes: 8 * 1024 * 1024,
    };
    let occupancy = TransportQueueOccupancy { items: 0, bytes: 0 };
    let oversized = TransportEnvelope {
        traffic_class: TransportTrafficClass::Rollout,
        payload_bytes: 9 * 1024 * 1024,
        source_device_id: "device-1".to_string(),
        target_device_id: "device-2".to_string(),
    };
    let full_queue = TransportQueueOccupancy {
        items: 2_048,
        bytes: 0,
    };
    let regular = TransportEnvelope {
        traffic_class: TransportTrafficClass::Rollout,
        payload_bytes: 1024,
        source_device_id: "device-1".to_string(),
        target_device_id: "device-2".to_string(),
    };

    let oversized_decision = policy.admit(
        TransportQueueDirection::Egress,
        &occupancy,
        &oversized,
        &peer,
    );
    let queue_decision = policy.admit(
        TransportQueueDirection::Ingress,
        &full_queue,
        &regular,
        &peer,
    );

    assert!(!oversized_decision.admitted);
    assert_eq!(
        oversized_decision.rejection_reason,
        Some(TransportAdmissionRejectionReason::PayloadTooLarge)
    );
    assert!(!queue_decision.admitted);
    assert_eq!(
        queue_decision.rejection_reason,
        Some(TransportAdmissionRejectionReason::QueueItemBudgetExceeded)
    );
}

#[test]
fn transport_path_selection_and_bandwidth_allocation_avoid_starvation() {
    let policy = TransportPolicy::default();
    let relay_only_peer = TransportPeerCapabilities {
        device_id: "device-3".to_string(),
        supports_direct_quic: false,
        supports_direct_tcp: false,
        supports_relay: true,
        max_payload_bytes: 256 * 1024 * 1024,
    };
    let control_path = policy
        .select_path(TransportTrafficClass::Control, &relay_only_peer)
        .expect("control traffic can relay");
    let replay_path = policy
        .select_path(TransportTrafficClass::Replay, &relay_only_peer)
        .expect("replay traffic can relay");
    let allocations = policy.allocate_bandwidth(
        160 * 1024 * 1024,
        &[
            TransportBandwidthDemand {
                traffic_class: TransportTrafficClass::Control,
                requested_bytes_per_sec: 8 * 1024 * 1024,
            },
            TransportBandwidthDemand {
                traffic_class: TransportTrafficClass::ModelSync,
                requested_bytes_per_sec: 256 * 1024 * 1024,
            },
            TransportBandwidthDemand {
                traffic_class: TransportTrafficClass::Replay,
                requested_bytes_per_sec: 128 * 1024 * 1024,
            },
        ],
    );

    assert_eq!(control_path.path, TransportPathKind::Relay);
    assert_eq!(replay_path.path, TransportPathKind::Relay);
    assert_eq!(allocations[0].granted_bytes_per_sec, 8 * 1024 * 1024);
    assert!(allocations[1].granted_bytes_per_sec >= 96 * 1024 * 1024);
    assert!(allocations[2].granted_bytes_per_sec >= 24 * 1024 * 1024);
}

#[test]
fn transport_status_round_trips_with_drop_accounting() {
    let status = TransportDataplaneStatus {
        network_id: "net-1".to_string(),
        observed_at: "2026-07-01T04:00:00Z".to_string(),
        classes: vec![TransportClassTelemetry {
            traffic_class: TransportTrafficClass::Checkpoint,
            ingress_depth_items: 12,
            ingress_depth_bytes: 64 * 1024 * 1024,
            egress_depth_items: 8,
            egress_depth_bytes: 32 * 1024 * 1024,
            admitted_items: 128,
            admitted_bytes: 512 * 1024 * 1024,
            dropped_items: 2,
            dropped_bytes: 128 * 1024 * 1024,
            active_peers: 3,
            current_bandwidth_bytes_per_sec: Some(48 * 1024 * 1024),
        }],
        drops: vec![TransportDropAccounting {
            traffic_class: TransportTrafficClass::Checkpoint,
            direction: TransportQueueDirection::Egress,
            reason: TransportDropReason::QueueOverflow,
            dropped_items: 2,
            dropped_bytes: 128 * 1024 * 1024,
        }],
        peer_paths: vec![TransportPeerPathStatus {
            source_device_id: "device-1".to_string(),
            target_device_id: "device-4".to_string(),
            traffic_class: TransportTrafficClass::Checkpoint,
            selected_path: TransportPathKind::DirectTcp,
            tier: TransportCapabilityTier::DirectTcp,
            healthy: true,
            last_error: None,
        }],
    };

    let json = serde_json::to_string(&status).expect("serialize transport status");
    let decoded: TransportDataplaneStatus =
        serde_json::from_str(&json).expect("deserialize transport status");

    assert_eq!(
        decoded.classes[0].traffic_class,
        TransportTrafficClass::Checkpoint
    );
    assert_eq!(decoded.drops[0].reason, TransportDropReason::QueueOverflow);
    assert_eq!(
        decoded.peer_paths[0].selected_path,
        TransportPathKind::DirectTcp
    );
}

#[test]
fn observability_manifest_covers_metrics_runbooks_and_blocked_reasons() {
    let manifest = canonical_observability_manifest();
    let json = serde_json::to_value(&manifest).expect("serialize observability manifest");

    assert_eq!(manifest.schema_version, 1);
    assert!(manifest.metrics.len() >= 20);
    assert!(manifest.metrics.iter().any(|metric| {
        metric.name == "job_version_skew_total"
            && metric.labels.contains(&"model_version_id".to_string())
    }));
    assert!(manifest.metrics.iter().any(|metric| {
        metric.name == "transport_dropped_payloads_total"
            && metric.labels.contains(&"traffic_class".to_string())
    }));
    assert!(manifest
        .blocked_reason_labels
        .contains(&"waiting_for_transfer".to_string()));
    assert!(manifest
        .blocked_reason_labels
        .contains(&"waiting_for_checkpoint".to_string()));
    assert!(manifest
        .blocked_reason_labels
        .contains(&"fairness_workload_cap".to_string()));
    assert!(manifest
        .blocked_reason_labels
        .contains(&"stale_policy".to_string()));
    assert!(manifest
        .blocked_reason_labels
        .contains(&"restart_required".to_string()));
    assert!(manifest
        .required_event_names
        .contains(&"recovery.session_resumed".to_string()));
    assert!(manifest.runbooks.iter().any(|runbook| {
        runbook.path == "docs/runbooks/provider-rejection.md"
            && runbook.slug == "provider-rejection"
    }));
    assert!(manifest.coverage_requirements.iter().any(|surface| {
        surface.surface == "scheduler"
            && surface
                .required_metrics
                .contains(&"scheduler_blocked_work_items".to_string())
    }));
    assert_eq!(
        json["runbooks"][0]["path"],
        "docs/runbooks/scheduler-stalls.md"
    );
}

#[test]
fn structured_event_preserves_observability_context() {
    let event = StructuredEvent {
        event_name: "scheduler.work_blocked".to_string(),
        severity: EventSeverity::Warn,
        category: EventCategory::BlockedReason,
        observed_at: "2026-07-01T04:00:00Z".to_string(),
        network_id: "net-1".to_string(),
        job_id: Some("job-1".to_string()),
        session_id: Some("session-1".to_string()),
        workload_kind: Some(WorkloadKind::RlLearn),
        role: Some(RoleKind::Learner),
        device_id: Some("device-1".to_string()),
        provider: Some("cuda".to_string()),
        blocked_reason: Some(SchedulerBlockedReason::WaitingForTransfer),
        checkpoint_id: Some("ckpt-1".to_string()),
        replay_trace_id: Some("replay-1".to_string()),
        fields: vec![StructuredEventField {
            key: "detail".to_string(),
            value: "checkpoint handoff waiting on transfer".to_string(),
        }],
    };

    let json = serde_json::to_value(&event).expect("serialize structured event");
    let roundtrip: StructuredEvent =
        serde_json::from_value(json.clone()).expect("deserialize structured event");

    assert_eq!(json["category"], "blocked_reason");
    assert_eq!(json["blocked_reason"], "waiting_for_transfer");
    assert_eq!(roundtrip.provider.as_deref(), Some("cuda"));
    assert_eq!(roundtrip.fields[0].key, "detail");
}

#[test]
fn work_job_status_response_carries_observability_snapshots() {
    let response = WorkJobStatusResponse {
        success: true,
        observability_manifest_version: 1,
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        model_version_id: "model-v1".to_string(),
        status: "running".to_string(),
        output: None,
        processed_items: 42,
        execution_time_ms: 1200,
        time_to_first_result_ms: Some(150),
        active_segment_id: Some("segment-1".to_string()),
        error: None,
        assignments: Vec::new(),
        execution_plan: None,
        session: None,
        job_telemetry: Some(shared::JobTelemetrySnapshot {
            job_id: "job-1".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::RlLearn,
            version_skew_count: 1,
            replay_lag_items: 8,
            checkpoint_backlog_count: 2,
            recovery_inflight_count: 0,
            scheduler_blocked_count: 3,
            planner_replan_count: 1,
            tokens_per_second: Some(512.0),
            updated_at: "2026-07-01T06:00:00Z".to_string(),
        }),
        provider_telemetry: vec![shared::ProviderTelemetrySnapshot {
            network_id: "net-1".to_string(),
            provider: "cuda".to_string(),
            compatibility_class: "cuda_fast_path".to_string(),
            rejection_count: 0,
            low_vram_rejection_count: 0,
            runtime_bind_failure_count: 0,
            updated_at: "2026-07-01T06:00:00Z".to_string(),
        }],
        transport_telemetry: Some(shared::TransportTelemetrySnapshot {
            network_id: "net-1".to_string(),
            queue_depth: 4,
            dropped_payload_count: 0,
            throttled_payload_count: 1,
            bytes_in_flight: 4096,
            updated_at: "2026-07-01T06:00:00Z".to_string(),
        }),
        checkpoint_telemetry: Some(shared::CheckpointTelemetrySnapshot {
            network_id: "net-1".to_string(),
            published_checkpoint_count: 5,
            failed_checkpoint_count: 1,
            fallback_transfer_count: 1,
            restore_failure_count: 0,
            updated_at: "2026-07-01T06:00:00Z".to_string(),
        }),
        recovery_telemetry: Some(shared::RecoveryTelemetrySnapshot {
            network_id: "net-1".to_string(),
            inflight_recoveries: 0,
            failed_recoveries: 1,
            cooldown_count: 1,
            recent_role_loss_count: 2,
            updated_at: "2026-07-01T06:00:00Z".to_string(),
        }),
        observability_events: vec![StructuredEvent {
            event_name: "version.skew_detected".to_string(),
            severity: EventSeverity::Warn,
            category: EventCategory::Versioning,
            observed_at: "2026-07-01T06:00:00Z".to_string(),
            network_id: "net-1".to_string(),
            job_id: Some("job-1".to_string()),
            session_id: Some("session-1".to_string()),
            workload_kind: Some(WorkloadKind::RlLearn),
            role: Some(RoleKind::Learner),
            device_id: Some("cuda-1".to_string()),
            provider: Some("cuda".to_string()),
            blocked_reason: None,
            checkpoint_id: None,
            replay_trace_id: Some("trace-1".to_string()),
            fields: vec![StructuredEventField {
                key: "delta".to_string(),
                value: "1".to_string(),
            }],
        }],
    };

    let json = serde_json::to_value(&response).expect("serialize work job status response");
    let roundtrip: WorkJobStatusResponse =
        serde_json::from_value(json.clone()).expect("deserialize work job status response");

    assert_eq!(json["observability_manifest_version"], 1);
    assert_eq!(json["job_telemetry"]["scheduler_blocked_count"], 3);
    assert_eq!(json["provider_telemetry"][0]["provider"], "cuda");
    assert_eq!(
        roundtrip.observability_events[0].event_name,
        "version.skew_detected"
    );
}

#[test]
fn verification_contracts_cover_workload_families() {
    let matrix = canonical_scenario_matrix();
    let workloads: Vec<_> = matrix
        .scenarios
        .iter()
        .map(|scenario| scenario.workload_kind)
        .collect();

    assert_eq!(matrix.schema_version, 1);
    assert!(workloads.contains(&WorkloadKind::RlRollout));
    assert!(workloads.contains(&WorkloadKind::AdapterSft));
    assert!(workloads.contains(&WorkloadKind::Dpo));
    assert!(workloads.contains(&WorkloadKind::RlLearn));
    assert!(matrix
        .scenarios
        .iter()
        .any(|scenario| scenario.scenario_id == "data-corpus-versioning"));
    assert!(matrix
        .scenarios
        .iter()
        .any(|scenario| scenario.scenario_id == "artifact-checkpoint-promotion"));
    assert!(matrix
        .scenarios
        .iter()
        .any(|scenario| scenario.scenario_id == "worker-supervisor-runtime"));
    assert!(matrix.scenarios.iter().all(|scenario| {
        scenario.deterministic.seed > 0
            && scenario.deterministic.required_runs == 5
            && scenario.deterministic.strict_mode
            && scenario.trace.require_trace_verify
            && scenario.trace.require_trace_replay
    }));
}

#[test]
fn scenario_matrix_marks_failure_and_performance_paths() {
    let matrix = canonical_scenario_matrix();
    let environment = matrix
        .scenarios
        .iter()
        .find(|scenario| scenario.scenario_id == "environment-vector-fanout")
        .expect("environment scenario");
    let rollout = matrix
        .scenarios
        .iter()
        .find(|scenario| scenario.scenario_id == "rollout-throughput")
        .expect("rollout scenario");
    let rl = matrix
        .scenarios
        .iter()
        .find(|scenario| scenario.scenario_id == "rl-learner-restart")
        .expect("rl scenario");
    let artifact = matrix
        .scenarios
        .iter()
        .find(|scenario| scenario.scenario_id == "artifact-checkpoint-promotion")
        .expect("artifact scenario");
    let worker = matrix
        .scenarios
        .iter()
        .find(|scenario| scenario.scenario_id == "worker-supervisor-runtime")
        .expect("worker scenario");
    let data = matrix
        .scenarios
        .iter()
        .find(|scenario| scenario.scenario_id == "data-corpus-versioning")
        .expect("data scenario");

    assert_eq!(environment.failure_injections.len(), 1);
    assert!(environment.required_roles.contains(&RoleKind::Environment));
    assert!(environment.performance_budget.is_some());
    assert!(rollout.performance_budget.is_some());
    assert!(rollout.soak_budget.is_some());
    assert_eq!(rollout.failure_injections.len(), 1);
    assert_eq!(rl.failure_injections.len(), 2);
    assert_eq!(artifact.failure_injections.len(), 1);
    assert!(artifact.performance_budget.is_some());
    assert!(artifact.soak_budget.is_some());
    assert_eq!(worker.failure_injections.len(), 1);
    assert!(worker.performance_budget.is_some());
    assert!(worker.soak_budget.is_some());
    assert!(data.failure_injections.is_empty());
    assert!(data.performance_budget.is_none());
    assert!(rl
        .required_gates
        .iter()
        .any(|gate| { matches!(gate, shared::ReadinessGateKind::FailureInjectionRecovery) }));
    assert!(artifact
        .required_gates
        .iter()
        .any(|gate| matches!(gate, shared::ReadinessGateKind::SoakReadiness)));
    assert!(worker
        .required_gates
        .iter()
        .any(|gate| matches!(gate, shared::ReadinessGateKind::PerformanceReadiness)));
}

#[test]
fn release_policy_requires_trace_and_host_backed_gates() {
    let policy = canonical_release_readiness_policy();

    assert_eq!(policy.policy_version, 1);
    assert_eq!(policy.release_stage, ReleaseStage::PreMerge);
    assert!(policy.requirements.iter().any(|requirement| {
        matches!(
            requirement.gate,
            shared::ReadinessGateKind::TraceCaptureAndReplay
        )
    }));
    assert!(policy.requirements.iter().any(|requirement| {
        matches!(
            requirement.gate,
            shared::ReadinessGateKind::HostBackedEndToEnd
        )
    }));
    assert!(policy.requirements.iter().any(|requirement| {
        requirement.gate == shared::ReadinessGateKind::SoakReadiness
            && requirement.applies_to.contains(&WorkloadKind::AdapterSft)
            && requirement.enforcement == shared::GateEnforcement::Required
    }));
}

#[test]
fn verification_records_round_trip_without_field_drift() {
    let run = VerificationRunRecord {
        run_id: "run-1".to_string(),
        scenario_id: "adapter-sft-resume".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        runner_kind: VerificationRunnerKind::FozzyRun,
        status: GateStatus::Passing,
        deterministic_seed: 18,
        provider_shape: VerificationProviderShape::MixedCapacity,
        host_backed: true,
        trace_record_path: Some("artifacts/fozzy/adapter-sft-resume.trace.fozzy".to_string()),
        metrics: VerificationMetricSnapshot {
            learner_steps_per_hour: Some(4_096),
            recovery_time_ms: Some(45_000),
            recovery_success_count: Some(1),
            recovery_attempt_count: Some(1),
            ..VerificationMetricSnapshot::default()
        },
        started_at: "2026-07-01T04:00:00Z".to_string(),
        completed_at: Some("2026-07-01T04:01:00Z".to_string()),
    };
    let report = ReleaseGateReportRecord {
        report_id: "report-1".to_string(),
        release_stage: ReleaseStage::PreMerge,
        workload_kind: Some(WorkloadKind::AdapterSft),
        status: GateStatus::Passing,
        blocking_gate: None,
        trace_run_id: Some("run-1".to_string()),
        created_at: "2026-07-01T04:02:00Z".to_string(),
    };

    let run_json = serde_json::to_value(&run).expect("serialize verification run");
    let report_json = serde_json::to_string(&report).expect("serialize release report");
    let report_roundtrip: ReleaseGateReportRecord =
        serde_json::from_str(&report_json).expect("deserialize release report");

    assert_eq!(run_json["runner_kind"], "fozzy_run");
    assert_eq!(run_json["status"], "passing");
    assert_eq!(run_json["provider_shape"], "mixed_capacity");
    assert_eq!(report_roundtrip.trace_run_id.as_deref(), Some("run-1"));
}

#[test]
fn release_readiness_evaluation_requires_real_gate_evidence() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/release_gate_runs.json"
    ))
    .expect("deserialize verification runs fixture");
    let runs: Vec<VerificationRunRecord> =
        serde_json::from_value(fixture["items"].clone()).expect("verification run records");

    let report = evaluate_release_readiness(
        &canonical_release_readiness_policy(),
        &canonical_scenario_matrix(),
        &runs,
        Some(WorkloadKind::AdapterSft),
        "report-1",
        "2026-07-01T01:12:00Z",
    );

    assert_eq!(report.status, GateStatus::Passing);
    assert!(report.gate_results.iter().any(|gate| {
        gate.gate == shared::ReadinessGateKind::TraceCaptureAndReplay
            && gate.status == GateStatus::Passing
    }));
    assert!(report.gate_results.iter().any(|gate| {
        gate.gate == shared::ReadinessGateKind::PerformanceReadiness
            && gate.status == GateStatus::Passing
    }));
    assert!(report.gate_results.iter().any(|gate| {
        gate.gate == shared::ReadinessGateKind::SoakReadiness && gate.status == GateStatus::Passing
    }));
}

#[test]
fn release_readiness_blocks_when_worker_supervisor_evidence_is_missing() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/release_gate_runs.json"
    ))
    .expect("deserialize verification runs fixture");
    let runs: Vec<VerificationRunRecord> =
        serde_json::from_value(fixture["items"].clone()).expect("verification run records");
    let filtered_runs: Vec<_> = runs
        .into_iter()
        .filter(|run| run.scenario_id != "worker-supervisor-runtime")
        .collect();

    let report = evaluate_release_readiness(
        &canonical_release_readiness_policy(),
        &canonical_scenario_matrix(),
        &filtered_runs,
        Some(WorkloadKind::AdapterSft),
        "report-missing-worker",
        "2026-07-01T01:12:00Z",
    );

    assert_eq!(report.status, GateStatus::Blocked);
    assert!(report.gate_results.iter().any(|gate| {
        gate.gate == shared::ReadinessGateKind::TraceCaptureAndReplay
            && gate.status == GateStatus::Blocked
            && gate.detail.contains("worker-supervisor-runtime")
    }));
}

#[test]
fn environment_contracts_round_trip_for_local_and_remote_modes() {
    let contract = shared::EnvironmentRoleContract {
        environment_contract_id: "env-contract-1".to_string(),
        job_id: "job-rl-1".to_string(),
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Environment,
        environment_id: "cartpole-v2".to_string(),
        implementation: "zipml.sim.cartpole".to_string(),
        worker_mode: shared::EnvironmentWorkerMode::RemoteVectorized,
        transport_mode: shared::EnvironmentTransportMode::PeerMesh,
        vector_slot_count: 64,
        max_concurrent_episodes: 64,
        episode_horizon: 512,
        step_timeout_ms: 150,
        reset_timeout_ms: 500,
        heartbeat_timeout_ms: 5_000,
        trace_commit_policy: shared::TraceCommitPolicy::BoundedWindow,
        supports_deterministic_replay: true,
        reward_integration_required: true,
        verifier_integration_required: false,
        created_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let interface = shared::VectorizedEnvironmentInterface {
        interface_id: "env-iface-1".to_string(),
        environment_contract_id: contract.environment_contract_id.clone(),
        observation_codec: "arrow_ipc".to_string(),
        action_codec: "json".to_string(),
        max_observation_bytes: 65_536,
        max_action_bytes: 4_096,
        vector_slot_count: 64,
        max_episode_steps: 512,
        min_reset_window_ms: 25,
        resume_mode: shared::EnvironmentResumeMode::ReplayCommittedTransitions,
        reset_reasons: vec![
            shared::EnvironmentResetReason::EpisodeCompleted,
            shared::EnvironmentResetReason::FailureRecovery,
        ],
    };

    let encoded = serde_json::to_string(&(contract.clone(), interface.clone()))
        .expect("serialize environment contract bundle");
    let decoded: (
        shared::EnvironmentRoleContract,
        shared::VectorizedEnvironmentInterface,
    ) = serde_json::from_str(&encoded).expect("deserialize environment contract bundle");

    assert_eq!(
        decoded.0.worker_mode,
        shared::EnvironmentWorkerMode::RemoteVectorized
    );
    assert_eq!(
        decoded.0.trace_commit_policy,
        shared::TraceCommitPolicy::BoundedWindow
    );
    assert_eq!(
        decoded.1.resume_mode,
        shared::EnvironmentResumeMode::ReplayCommittedTransitions
    );
    assert_eq!(decoded.1.vector_slot_count, 64);
}

#[test]
fn environment_trace_binding_and_recovery_policy_preserve_resume_rules() {
    let binding = shared::ObservationActionTraceBinding {
        binding_id: "bind-1".to_string(),
        replay_trace_id: "replay-1".to_string(),
        session_id: "session-1".to_string(),
        segment_id: "segment-1".to_string(),
        environment_contract_id: "env-contract-1".to_string(),
        environment_worker_id: "env-worker-17".to_string(),
        vector_slot: 31,
        episode_id: "episode-9".to_string(),
        transition_index: 4_096,
        policy_version_id: "policy-v7".to_string(),
        observation_ref: "artifact://obs/4096".to_string(),
        action_ref: "artifact://action/4096".to_string(),
        next_observation_ref: "artifact://obs/4097".to_string(),
        reward_micros: Some(125_000),
        done: false,
        truncated: false,
        binding_state: shared::TraceBindingState::Committed,
        observed_at: "2026-07-01T00:10:00Z".to_string(),
    };
    let recovery_policy = shared::EnvironmentRecoveryPolicy {
        resume_mode: shared::EnvironmentResumeMode::RestoreSnapshot,
        max_recoverable_failures: 3,
        cooldown_ms: 2_500,
        preserve_vector_slot: true,
        requires_operator_intervention_after: 5,
    };

    let encoded =
        serde_json::to_string(&(binding.clone(), recovery_policy.clone())).expect("serialize");
    let decoded: (
        shared::ObservationActionTraceBinding,
        shared::EnvironmentRecoveryPolicy,
    ) = serde_json::from_str(&encoded).expect("deserialize");

    assert_eq!(
        decoded.0.binding_state,
        shared::TraceBindingState::Committed
    );
    assert_eq!(decoded.0.transition_index, 4_096);
    assert_eq!(
        decoded.1.resume_mode,
        shared::EnvironmentResumeMode::RestoreSnapshot
    );
    assert!(decoded.1.preserve_vector_slot);
}

#[test]
fn environment_persistence_records_and_schema_cover_fanout_and_telemetry() {
    let contract = shared::PersistedEnvironmentContractRecord {
        environment_contract_id: "env-contract-1".to_string(),
        job_id: "job-rl-1".to_string(),
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Environment,
        environment_id: "zipline-arena".to_string(),
        implementation: "zipml.sim.zipline".to_string(),
        worker_mode: "remote_vectorized".to_string(),
        transport_mode: "peer_mesh".to_string(),
        vector_slot_count: 512,
        max_concurrent_episodes: 512,
        episode_horizon: 1_024,
        step_timeout_ms: 200,
        reset_timeout_ms: 1_000,
        heartbeat_timeout_ms: 5_000,
        trace_commit_policy: "bounded_window".to_string(),
        supports_deterministic_replay: true,
        reward_integration_required: true,
        verifier_integration_required: true,
        created_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let worker = shared::PersistedEnvironmentWorkerRecord {
        environment_worker_id: "env-worker-1".to_string(),
        environment_contract_id: contract.environment_contract_id.clone(),
        job_id: contract.job_id.clone(),
        device_id: "device-44".to_string(),
        role: RoleKind::Environment,
        worker_mode: "remote_vectorized".to_string(),
        status: "active".to_string(),
        vector_slot_count: 128,
        active_episode_count: 120,
        current_policy_version_id: Some("policy-v7".to_string()),
        last_reset_reason: Some("failure_recovery".to_string()),
        last_failure_kind: Some("worker_crash".to_string()),
        last_error: None,
        last_heartbeat_at: "2026-07-01T00:11:00Z".to_string(),
    };
    let binding = shared::PersistedObservationActionTraceRecord {
        binding_id: "bind-1".to_string(),
        replay_trace_id: "replay-1".to_string(),
        session_id: "session-1".to_string(),
        segment_id: "segment-1".to_string(),
        environment_contract_id: contract.environment_contract_id.clone(),
        environment_worker_id: worker.environment_worker_id.clone(),
        vector_slot: 12,
        episode_id: "episode-99".to_string(),
        transition_index: 9_001,
        policy_version_id: "policy-v7".to_string(),
        observation_ref: "artifact://obs/9001".to_string(),
        action_ref: "artifact://action/9001".to_string(),
        next_observation_ref: "artifact://obs/9002".to_string(),
        reward_micros: Some(90_000),
        done: false,
        truncated: false,
        binding_state: "committed".to_string(),
        observed_at: "2026-07-01T00:11:01Z".to_string(),
    };
    let telemetry = shared::PersistedSimulationTelemetryRecord {
        telemetry_id: "telemetry-1".to_string(),
        environment_contract_id: contract.environment_contract_id.clone(),
        job_id: contract.job_id.clone(),
        session_id: "session-1".to_string(),
        worker_mode: "remote_vectorized".to_string(),
        online_worker_count: 4,
        vector_slot_count: 512,
        active_episode_count: 488,
        completed_episode_count: 2_048,
        resets_started: 2_060,
        resets_completed: 2_048,
        transitions_emitted: 1_500_000,
        observations_emitted: 1_500_512,
        actions_applied: 1_500_000,
        transitions_per_second: 48_000.0,
        observations_per_second: 48_256.0,
        actions_per_second: 48_000.0,
        p95_step_latency_ms: 18,
        p95_reset_latency_ms: 61,
        crash_count: 2,
        resumed_episode_count: 2,
        backpressure_ratio: 0.08,
        captured_at: "2026-07-01T00:11:05Z".to_string(),
    };

    let manifest = canonical_schema_manifest();
    let manifest_json = serde_json::to_value(&manifest).expect("serialize schema manifest");

    assert_eq!(manifest.schema_version, 10);
    assert!(serde_json::to_string(&contract).is_ok());
    assert!(serde_json::to_string(&worker).is_ok());
    assert!(serde_json::to_string(&binding).is_ok());
    assert!(serde_json::to_string(&telemetry).is_ok());
    assert!(manifest_json["tables"]
        .as_array()
        .expect("schema tables")
        .iter()
        .any(|table| table["entity_kind"] == "environment_contract"));
    assert!(manifest_json["tables"]
        .as_array()
        .expect("schema tables")
        .iter()
        .any(|table| table["entity_kind"] == "simulation_telemetry"));
}

#[test]
fn environment_status_surfaces_crash_recovery_without_placeholder_logic() {
    let worker = shared::EnvironmentWorker {
        environment_worker_id: "env-worker-9".to_string(),
        environment_contract_id: "env-contract-9".to_string(),
        job_id: "job-rl-9".to_string(),
        device_id: "device-9".to_string(),
        role: RoleKind::Environment,
        worker_mode: shared::EnvironmentWorkerMode::LocalVectorized,
        status: shared::EnvironmentWorkerState::Recovering,
        vector_slot_count: 32,
        active_episode_count: 0,
        current_policy_version_id: Some("policy-v9".to_string()),
        last_reset_reason: Some(shared::EnvironmentResetReason::FailureRecovery),
        last_failure_kind: Some(shared::EnvironmentFailureKind::WorkerCrash),
        last_error: Some("environment worker exited during step".to_string()),
        last_heartbeat_at: "2026-07-01T00:20:00Z".to_string(),
    };
    let telemetry = shared::SimulationThroughputTelemetry {
        telemetry_id: "telemetry-9".to_string(),
        environment_contract_id: worker.environment_contract_id.clone(),
        job_id: worker.job_id.clone(),
        session_id: "session-9".to_string(),
        worker_mode: worker.worker_mode,
        online_worker_count: 1,
        vector_slot_count: 32,
        active_episode_count: 0,
        completed_episode_count: 900,
        resets_started: 910,
        resets_completed: 900,
        transitions_emitted: 240_000,
        observations_emitted: 240_032,
        actions_applied: 240_000,
        transitions_per_second: 7_500.0,
        observations_per_second: 7_501.0,
        actions_per_second: 7_500.0,
        p95_step_latency_ms: 22,
        p95_reset_latency_ms: 105,
        crash_count: 1,
        resumed_episode_count: 1,
        backpressure_ratio: 0.15,
        captured_at: "2026-07-01T00:20:05Z".to_string(),
    };
    let response = shared::JobEnvironmentStatusResponse {
        success: true,
        job_id: worker.job_id.clone(),
        network_id: "net-1".to_string(),
        contract: shared::EnvironmentContractStatus {
            environment_contract_id: worker.environment_contract_id.clone(),
            job_id: worker.job_id.clone(),
            workload_kind: WorkloadKind::RlRollout,
            environment_id: "maze-runner-v1".to_string(),
            implementation: "zipml.sim.maze".to_string(),
            worker_mode: worker.worker_mode,
            vector_slot_count: 32,
            max_concurrent_episodes: 32,
            episode_horizon: 256,
            supports_deterministic_replay: true,
            reward_integration_required: true,
            verifier_integration_required: false,
            created_at: "2026-07-01T00:00:00Z".to_string(),
        },
        workers: vec![shared::EnvironmentWorkerStatus {
            environment_worker_id: worker.environment_worker_id.clone(),
            environment_contract_id: worker.environment_contract_id.clone(),
            job_id: worker.job_id.clone(),
            device_id: worker.device_id.clone(),
            worker_mode: worker.worker_mode,
            status: "recovering".to_string(),
            vector_slot_count: worker.vector_slot_count,
            active_episode_count: worker.active_episode_count,
            current_policy_version_id: worker.current_policy_version_id.clone(),
            last_reset_reason: worker.last_reset_reason,
            last_failure_kind: worker.last_failure_kind,
            last_error: worker.last_error.clone(),
            last_heartbeat_at: worker.last_heartbeat_at.clone(),
        }],
        recent_bindings: vec![shared::ObservationActionTraceStatus {
            binding_id: "bind-crash-1".to_string(),
            replay_trace_id: "replay-9".to_string(),
            session_id: "session-9".to_string(),
            segment_id: "segment-9".to_string(),
            environment_worker_id: worker.environment_worker_id.clone(),
            vector_slot: 4,
            episode_id: "episode-77".to_string(),
            transition_index: 6_144,
            policy_version_id: "policy-v9".to_string(),
            done: false,
            truncated: true,
            observed_at: "2026-07-01T00:19:59Z".to_string(),
        }],
        telemetry: shared::SimulationTelemetryStatus {
            telemetry_id: telemetry.telemetry_id.clone(),
            environment_contract_id: telemetry.environment_contract_id.clone(),
            worker_mode: telemetry.worker_mode,
            online_worker_count: telemetry.online_worker_count,
            vector_slot_count: telemetry.vector_slot_count,
            active_episode_count: telemetry.active_episode_count,
            completed_episode_count: telemetry.completed_episode_count,
            transitions_emitted: telemetry.transitions_emitted,
            transitions_per_second: telemetry.transitions_per_second,
            observations_per_second: telemetry.observations_per_second,
            actions_per_second: telemetry.actions_per_second,
            p95_step_latency_ms: telemetry.p95_step_latency_ms,
            p95_reset_latency_ms: telemetry.p95_reset_latency_ms,
            crash_count: telemetry.crash_count,
            resumed_episode_count: telemetry.resumed_episode_count,
            backpressure_ratio: telemetry.backpressure_ratio,
            captured_at: telemetry.captured_at.clone(),
        },
        recovery: shared::EnvironmentRecoveryStatus {
            environment_contract_id: worker.environment_contract_id.clone(),
            resume_mode: shared::EnvironmentResumeMode::ReplayCommittedTransitions,
            ready: true,
            recent_failure_count: 1,
            recent_reset_count: 1,
            last_failure_kind: Some(shared::EnvironmentFailureKind::WorkerCrash),
            blocked_reason: None,
            blocked_since: None,
        },
    };

    let encoded = serde_json::to_string(&response).expect("serialize environment status");
    let decoded: shared::JobEnvironmentStatusResponse =
        serde_json::from_str(&encoded).expect("deserialize environment status");

    assert!(decoded.success);
    assert_eq!(decoded.workers[0].status, "recovering");
    assert_eq!(decoded.telemetry.crash_count, 1);
    assert_eq!(
        decoded.recovery.resume_mode,
        shared::EnvironmentResumeMode::ReplayCommittedTransitions
    );
}

#[test]
fn rl_replay_contract_rejects_sync_policy_lag() {
    let contract = RlLearnWorkloadContract {
        job_id: "job-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        policy_mode: RlLearnerPolicyMode::Sync,
        learner_policy: sample_policy_version(12),
        target_policy_sequence: 13,
        replay_filter: RlReplayFilterPolicy {
            max_policy_lag: 0,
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
        stale_replay_correction: RlStaleReplayCorrectionPolicy::default(),
        publication: RlPublicationPolicy::default(),
        recovery: RlRecoveryPolicy::default(),
    };
    let candidate = RlReplayCandidate {
        replay_trace: sample_replay_trace(),
        actor_policy: sample_policy_version(11),
        actor_status: RlActorStatus::Healthy,
        trace_age_seconds: Some(42),
    };

    let decision = evaluate_rl_replay_candidate(&contract, &candidate);

    assert!(!decision.accepted);
    assert_eq!(
        decision.reject_reason,
        Some(RlReplayRejectReason::PolicyLagExceeded)
    );
    assert_eq!(decision.observed_policy_lag, 1);
}

#[test]
fn rl_replay_contract_allows_bounded_async_lag_and_checks_verifier_provenance() {
    let contract = RlLearnWorkloadContract {
        job_id: "job-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        policy_mode: RlLearnerPolicyMode::Async,
        learner_policy: sample_policy_version(12),
        target_policy_sequence: 13,
        replay_filter: RlReplayFilterPolicy {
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
        stale_replay_correction: RlStaleReplayCorrectionPolicy::default(),
        publication: RlPublicationPolicy::default(),
        recovery: RlRecoveryPolicy::default(),
    };

    let accepted = evaluate_rl_replay_candidate(
        &contract,
        &RlReplayCandidate {
            replay_trace: sample_replay_trace(),
            actor_policy: sample_policy_version(10),
            actor_status: RlActorStatus::Healthy,
            trace_age_seconds: Some(60),
        },
    );
    let rejected = evaluate_rl_replay_candidate(
        &contract,
        &RlReplayCandidate {
            replay_trace: ReplayTrace {
                verifier_model_version_id: None,
                ..sample_replay_trace()
            },
            actor_policy: sample_policy_version(10),
            actor_status: RlActorStatus::Healthy,
            trace_age_seconds: Some(60),
        },
    );

    assert!(accepted.accepted);
    assert_eq!(accepted.observed_policy_lag, 2);
    assert_eq!(
        rejected.reject_reason,
        Some(RlReplayRejectReason::MissingVerifierModelVersion)
    );
}

#[test]
fn rl_actor_version_skew_summary_accounts_for_lost_actors() {
    let contract = RlLearnWorkloadContract {
        job_id: "job-1".to_string(),
        workload_kind: WorkloadKind::RlLearn,
        policy_mode: RlLearnerPolicyMode::Hybrid,
        learner_policy: sample_policy_version(9),
        target_policy_sequence: 10,
        replay_filter: RlReplayFilterPolicy {
            max_policy_lag: 2,
            ..RlReplayFilterPolicy::default()
        },
        provenance: RlProvenanceBinding {
            expected_reference_model_version_id: None,
            expected_reward_model_version_id: None,
            expected_verifier_model_version_id: None,
        },
        stale_replay_correction: RlStaleReplayCorrectionPolicy::default(),
        publication: RlPublicationPolicy::default(),
        recovery: RlRecoveryPolicy::default(),
    };
    let summary = summarize_rl_actor_version_skew(
        &contract,
        &[
            RlActorVersionState {
                device_id: "actor-1".to_string(),
                status: RlActorStatus::Healthy,
                policy: sample_policy_version(8),
            },
            RlActorVersionState {
                device_id: "actor-2".to_string(),
                status: RlActorStatus::Lost,
                policy: sample_policy_version(6),
            },
        ],
    );
    let status = RlLearnerStatusSnapshot {
        job_id: "job-1".to_string(),
        policy_mode: contract.policy_mode,
        learner_policy_sequence: contract.learner_policy.sequence,
        target_policy_sequence: contract.target_policy_sequence,
        max_actor_policy_lag: summary.max_policy_lag,
        healthy_actor_count: summary.healthy_actor_count,
        draining_actor_count: summary.draining_actor_count,
        lost_actor_count: summary.lost_actor_count,
        corrected_replay_count: 0,
        actors_exceeding_lag_budget: summary.actors_exceeding_budget.clone(),
        future_policy_actor_device_ids: summary.future_policy_actors.clone(),
        active_update_id: Some("update-1".to_string()),
        active_phase: Some(RlLearnerUpdatePhase::Running),
        blocked_reason: None,
    };

    assert_eq!(summary.max_policy_lag, 3);
    assert_eq!(summary.lost_actor_count, 1);
    assert!(summary
        .actors_exceeding_budget
        .contains(&"actor-2".to_string()));
    assert_eq!(status.max_actor_policy_lag, 3);
    assert_eq!(
        status.actors_exceeding_lag_budget,
        vec!["actor-2".to_string()]
    );
    assert!(status.future_policy_actor_device_ids.is_empty());
}

#[test]
fn rl_recovery_prefers_checkpoint_resume_and_falls_back_to_replay_rebuild() {
    let with_checkpoint = recover_rl_learner_update(
        &RlRecoveryPolicy::default(),
        &RlPublicationPolicy::default(),
        &RlLearnerUpdateState {
            update_id: "update-1".to_string(),
            job_id: "job-1".to_string(),
            phase: RlLearnerUpdatePhase::Interrupted,
            base_policy: sample_policy_version(7),
            target_policy_sequence: 8,
            admitted_replay_trace_ids: vec!["replay-1".to_string()],
            applied_replay_trace_ids: vec!["replay-1".to_string()],
            durable_checkpoint_id: Some("ckpt-1".to_string()),
            committed_step: Some(128),
            interruption_reason: Some("worker restart".to_string()),
        },
    );
    let without_checkpoint = recover_rl_learner_update(
        &RlRecoveryPolicy::default(),
        &RlPublicationPolicy::default(),
        &RlLearnerUpdateState {
            update_id: "update-2".to_string(),
            job_id: "job-1".to_string(),
            phase: RlLearnerUpdatePhase::CommitPending,
            base_policy: sample_policy_version(7),
            target_policy_sequence: 8,
            admitted_replay_trace_ids: vec!["replay-1".to_string()],
            applied_replay_trace_ids: vec!["replay-1".to_string()],
            durable_checkpoint_id: None,
            committed_step: Some(128),
            interruption_reason: Some("checkpoint writer lost".to_string()),
        },
    );

    assert_eq!(
        with_checkpoint.action,
        RlRecoveryAction::ResumeFromCheckpoint
    );
    assert_eq!(
        with_checkpoint.next_phase,
        RlLearnerUpdatePhase::PublishPending
    );
    assert_eq!(
        without_checkpoint.action,
        RlRecoveryAction::RebuildFromReplay
    );
    assert_eq!(
        without_checkpoint.next_phase,
        RlLearnerUpdatePhase::PendingReplay
    );
}

#[test]
fn rl_commit_and_publication_round_trip() {
    let commit = RlLearnerCommitRecord {
        commit_id: "commit-1".to_string(),
        update_id: "update-1".to_string(),
        job_id: "job-1".to_string(),
        checkpoint_id: "ckpt-1".to_string(),
        base_policy_publication_id: "pub-7".to_string(),
        target_policy_sequence: 8,
        committed_step: 512,
        replay_trace_ids: vec!["replay-1".to_string()],
        committed_at: "2026-07-01T04:00:00Z".to_string(),
    };
    let publication = RlPolicyPublicationRecord {
        publication_id: "pub-8".to_string(),
        commit_id: "commit-1".to_string(),
        job_id: "job-1".to_string(),
        checkpoint_id: "ckpt-1".to_string(),
        policy: sample_policy_version(8),
        replay_trace_ids: vec!["replay-1".to_string()],
        published_at: "2026-07-01T04:01:00Z".to_string(),
    };

    let commit_json = serde_json::to_string(&commit).expect("serialize rl commit");
    let publication_json = serde_json::to_string(&publication).expect("serialize rl publication");
    let commit_roundtrip: RlLearnerCommitRecord =
        serde_json::from_str(&commit_json).expect("deserialize rl commit");
    let publication_roundtrip: RlPolicyPublicationRecord =
        serde_json::from_str(&publication_json).expect("deserialize rl publication");

    assert_eq!(commit_roundtrip.target_policy_sequence, 8);
    assert_eq!(publication_roundtrip.policy.sequence, 8);
    assert_eq!(publication_roundtrip.checkpoint_id, "ckpt-1");
}

#[test]
fn rollout_contracts_round_trip() {
    let shard = RolloutShardSpec {
        rollout_shard_id: "rollout-1".to_string(),
        job_id: "job-1".to_string(),
        rollout_session_id: "session-1".to_string(),
        segment_id: "segment-1".to_string(),
        actor_device_id: "actor-1".to_string(),
        policy: PolicyPublication {
            publication_id: "pub-7".to_string(),
            job_id: "job-1".to_string(),
            model_version_id: "model-v2".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            policy_sequence: 7,
            created_at: "2026-07-01T00:00:00Z".to_string(),
            activated_at: Some("2026-07-01T00:00:05Z".to_string()),
            evaluation_only: false,
            weight_version_label: Some("weights-7".to_string()),
            parity_policy: RolloutParityPolicy::default(),
        },
        reference_model_version_id: Some("model-ref-v1".to_string()),
        reward_model_version_id: Some("reward-v1".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        actor_mode: ActorMode::Training,
        engine_control: Default::default(),
        weight_refit: RolloutWeightRefitPolicy::default(),
        parity_policy: RolloutParityPolicy::default(),
        routing_provenance: RolloutRoutingProvenance::default(),
        long_tail: RolloutLongTailPolicy::default(),
        prompts: vec![RolloutPrompt {
            prompt_id: "prompt-1".to_string(),
            prompt_text: "solve".to_string(),
            input_token_count: 16,
            max_output_tokens: 32,
        }],
    };
    let sample = RolloutSampleTrace {
        prompt_id: "prompt-1".to_string(),
        prompt_text: "solve this".to_string(),
        input_token_count: 16,
        completion_token_ids: vec![4, 9, 2],
        output_token_count: 32,
        total_token_count: 48,
        completion_text: "answer".to_string(),
        actor_model_version_id: "model-v2".to_string(),
        policy_sequence: 7,
        reference_model_version_id: Some("model-ref-v1".to_string()),
        policy_logprob_micros: Some(-1_240),
        reference_logprob_micros: Some(-1_263),
        reward: Some(RewardAttachment {
            reward_model_version_id: "reward-v1".to_string(),
            score_micros: 420_000,
            latency_ms: 14,
        }),
        verifier: Some(VerifierAttachment {
            verifier_model_version_id: "verifier-v1".to_string(),
            verdict: "pass".to_string(),
            latency_ms: 20,
        }),
        observed_logprob_drift_micros: Some(0),
    };
    let trace = RolloutTraceEnvelope {
        replay_trace_id: "trace-1".to_string(),
        rollout_shard_id: "rollout-1".to_string(),
        job_id: "job-1".to_string(),
        rollout_session_id: "session-1".to_string(),
        actor_device_id: "actor-1".to_string(),
        actor_mode: ActorMode::Training,
        actor_model_version_id: "model-v2".to_string(),
        policy_sequence: 7,
        reference_model_version_id: Some("model-ref-v1".to_string()),
        reward_model_version_id: Some("reward-v1".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        rollout_engine_id: "actor-1".to_string(),
        rollout_backend: "zipml-rollout-test-fixture".to_string(),
        rollout_backend_version: "0.1.0".to_string(),
        precision_recipe: "bf16".to_string(),
        determinism_mode: RolloutDeterminismMode::Deterministic,
        max_logprob_drift_micros: 0,
        parity_mitigation: RolloutParityMitigation::Reject,
        routing_provenance: RolloutRoutingProvenance::default(),
        sample_count: 1,
        token_count: 48,
        started_at: "2026-07-01T00:00:00Z".to_string(),
        completed_at: "2026-07-01T00:00:05Z".to_string(),
        samples: vec![sample.clone()],
    };
    let recovery = RolloutRecoveryPoint {
        rollout_shard_id: "rollout-1".to_string(),
        policy_sequence: 7,
        completed_prompt_ids: vec!["prompt-1".to_string()],
        pending_prompt_ids: Vec::new(),
        completed_samples: vec![sample],
        emitted_sample_count: 1,
        paused_sample_count: 0,
        recycled_sample_count: 0,
        resume_token: None,
        updated_at: "2026-07-01T00:00:05Z".to_string(),
    };
    let telemetry = RolloutTelemetry {
        actor_device_id: "actor-1".to_string(),
        rollout_shard_id: "rollout-1".to_string(),
        batch_count: 1,
        sample_count: 1,
        token_count: 48,
        actor_compute_ms: 40,
        reward_latency_ms: 14,
        verifier_latency_ms: 20,
        wall_time_ms: 74,
        samples_per_second_micros: 13_513,
        tokens_per_second_micros: 648_648,
        stale_policy_events: 0,
        version_skew_events: 0,
        slow_verifier_batches: 0,
        parity_drift_rejections: 0,
        paused_requests: 0,
        resumed_requests: 0,
        recycled_trajectories: 0,
        route_instability_events: 0,
        refit_propagation_lag_ms: 0,
        max_observed_logprob_drift_micros: 0,
    };

    let encoded = serde_json::to_value((
        &shard,
        ActorLifecycleState::Ready,
        trace,
        recovery,
        telemetry,
    ))
    .expect("serialize rollout contracts");

    assert_eq!(encoded[1], "ready");
    assert_eq!(encoded[0]["actor_mode"], "training");
    assert_eq!(encoded[2]["samples"][0]["verifier"]["verdict"], "pass");
    assert_eq!(encoded[2]["samples"][0]["prompt_text"], "solve this");
    assert_eq!(encoded[2]["samples"][0]["completion_token_ids"][1], 9);
    assert_eq!(
        encoded[3]["completed_samples"][0]["reward"]["score_micros"],
        420_000
    );
}
