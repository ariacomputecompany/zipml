use sft::{
    BackendMicroBatchResult, BackendSession, BackendStartRequest, BackendUpdateResult,
    CheckpointCadence, DatasetShardAssignment, ExportArtifact, ExportPolicy, LearnerCheckpoint,
    LocalTrainerBackend, MicroBatchSlice, SftLearnerRuntime, SftRuntimeConfig, SftRuntimeError,
    SftRuntimeSecurity,
};
use shared::{
    AdapterVersion, ArtifactAccessPolicyRecord, ArtifactShard, BackendContractDescriptor,
    DataCursorKind, DataLeaseState, DataRequeueReason, DatasetProgressCursorRecord, DatasetShard,
    DatasetShardLeaseRecord, DatasetShardState, ExecutionGroupMember, ExecutionIslandClass,
    ExecutionPlan, ExecutionProtocolClass, ExecutionProviderKind, ExternalTrainerBackend,
    ProviderCompatibilityClass, RoleAssignment, RoleGroup, RoleKind, RolePermissionPolicyRecord,
    RuntimeFamily, RuntimeMode, RuntimeOwnershipMode, RuntimeSecuritySnapshot, TrainingJob,
    TransportCapabilityTier, WorkSegment, WorkerTrustRecord, WorkloadKind,
};

#[derive(Default)]
struct RecordingBackend {
    started: u32,
    restored: u32,
    processed: Vec<MicroBatchSlice>,
    checkpoints: Vec<String>,
    exports: Vec<String>,
    fail_on_micro_batch: Option<(u64, u32)>,
}

impl LocalTrainerBackend for RecordingBackend {
    fn backend_name(&self) -> &'static str {
        "recording"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, SftRuntimeError> {
        self.started += 1;
        Ok(BackendSession {
            session_id: format!("session-{}", request.identity.job.job_id),
            backend_name: self.backend_name().to_string(),
            update_mode: request.identity.update_mode,
        })
    }

    fn restore_checkpoint(
        &mut self,
        _session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        self.restored += 1;
        self.checkpoints
            .push(format!("restore:{}", checkpoint.record.checkpoint_id));
        Ok(())
    }

    fn run_micro_batch(
        &mut self,
        _session: &BackendSession,
        slice: &MicroBatchSlice,
    ) -> Result<BackendMicroBatchResult, SftRuntimeError> {
        if self.fail_on_micro_batch == Some((slice.optimizer_step, slice.micro_batch_index)) {
            return Err(SftRuntimeError::Backend(format!(
                "forced failure at step {} micro-batch {}",
                slice.optimizer_step, slice.micro_batch_index
            )));
        }
        self.processed.push(slice.clone());
        Ok(BackendMicroBatchResult {
            samples_processed: slice.sample_count,
        })
    }

    fn finish_optimizer_step(
        &mut self,
        _session: &BackendSession,
        window_id: &str,
        optimizer_step: u64,
    ) -> Result<BackendUpdateResult, SftRuntimeError> {
        self.checkpoints
            .push(format!("update:{window_id}:{optimizer_step}"));
        Ok(BackendUpdateResult {
            optimizer_step_completed: optimizer_step,
            backend_state_reference: format!("backend-state-{optimizer_step}"),
            durable_state_size_bytes: 4_096,
        })
    }

    fn write_checkpoint(
        &mut self,
        _session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        self.checkpoints
            .push(checkpoint.record.checkpoint_id.clone());
        Ok(())
    }

    fn publish_export(
        &mut self,
        _session: &BackendSession,
        export: &ExportArtifact,
    ) -> Result<(), SftRuntimeError> {
        self.exports.push(export.artifact_kind.clone());
        Ok(())
    }
}

#[test]
fn adapter_runtime_emits_checkpoints_and_merged_export() {
    let backend = RecordingBackend::default();
    let mut runtime = build_runtime(backend, WorkloadKind::AdapterSft, 12, None, None).unwrap();

    let report = runtime.run_to_completion().expect("run completes");

    assert_eq!(report.metrics.optimizer_steps_completed, 3);
    assert_eq!(report.metrics.micro_batches_completed, 6);
    assert_eq!(report.metrics.samples_consumed, 12);
    assert_eq!(report.metrics.checkpoints_emitted, 3);
    assert_eq!(report.metrics.exports_published, 1);
    assert_eq!(report.exports[0].artifact_kind, "merged_model");
    assert_eq!(
        report.checkpoints[0].record.parallelism_layout,
        Some(shared::ParallelismLayout::single_process())
    );
    assert_eq!(
        report.checkpoints[0].record.restore_compatibility,
        Some(shared::CheckpointRestoreCompatibility::fixed_layout_only())
    );
}

#[test]
fn restart_restores_from_last_checkpoint_without_skipping_samples() {
    let backend = RecordingBackend {
        fail_on_micro_batch: Some((2, 1)),
        ..Default::default()
    };
    let mut runtime = build_runtime(backend, WorkloadKind::AdapterSft, 12, None, None).unwrap();

    let failure = runtime.run_to_completion().expect_err("run should fail");
    assert!(failure
        .to_string()
        .contains("forced failure at step 2 micro-batch 1"));

    runtime.backend_mut().fail_on_micro_batch = None;
    runtime
        .restart_from_last_checkpoint()
        .expect("restart should restore checkpoint cursor");

    let report = runtime.run_to_completion().expect("restart completes");

    assert_eq!(report.metrics.optimizer_steps_completed, 3);
    assert_eq!(report.metrics.restarts, 1);
    assert_eq!(runtime.backend_mut().restored, 1);
}

#[test]
fn dataset_requeue_restores_pre_checkpoint_cursor() {
    let backend = RecordingBackend {
        fail_on_micro_batch: Some((1, 0)),
        ..Default::default()
    };
    let mut runtime = build_runtime(backend, WorkloadKind::AdapterSft, 8, None, None).unwrap();

    runtime.run_to_completion().expect_err("first run fails");
    runtime.backend_mut().fail_on_micro_batch = None;
    runtime
        .restart_from_last_checkpoint()
        .expect("restart should rewind to the beginning");

    let report = runtime.run_to_completion().expect("second run succeeds");
    assert_eq!(report.metrics.samples_consumed, 8);
    assert_eq!(report.metrics.optimizer_steps_completed, 2);
}

#[test]
fn full_weight_runtime_requires_supported_provider() {
    let backend = RecordingBackend::default();
    let result = build_runtime(
        backend,
        WorkloadKind::Sft,
        8,
        Some(ExecutionProviderKind::Cpu),
        None,
    );
    let error = match result {
        Ok(_) => panic!("cpu should not support full-weight SFT"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        SftRuntimeError::FullWeightNotSupported { .. }
    ));
}

#[test]
fn max_samples_truncates_final_window_but_keeps_accumulation_explicit() {
    let backend = RecordingBackend::default();
    let mut runtime = build_runtime(backend, WorkloadKind::AdapterSft, 12, None, Some(10)).unwrap();

    let report = runtime.run_to_completion().expect("run completes");

    assert_eq!(report.metrics.samples_consumed, 10);
    assert_eq!(report.metrics.optimizer_steps_completed, 3);
    assert_eq!(report.final_cursor.positions[0].next_sample, 10);
}

#[test]
fn persisted_bindings_resume_from_cursor_offset() {
    let backend = RecordingBackend::default();
    let (job, assignment, config) = runtime_identity(WorkloadKind::AdapterSft, None, None);

    let mut runtime = SftLearnerRuntime::from_persisted_state(
        job,
        assignment,
        config,
        backend,
        vec![dataset_shard("dataset-a", 12)],
        vec![DatasetShardLeaseRecord {
            lease_id: "lease-1".to_string(),
            dataset_shard_id: "dataset-a".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Active,
            lease_epoch: 1,
            cursor_id: Some("cursor-1".to_string()),
            lease_expires_at: Some("2026-07-01T00:20:00Z".to_string()),
            last_heartbeat_at: Some("2026-07-01T00:10:00Z".to_string()),
            requeue_reason: None,
            requeue_count: 0,
            updated_at: "2026-07-01T00:10:00Z".to_string(),
        }],
        vec![DatasetProgressCursorRecord {
            cursor_id: "cursor-1".to_string(),
            dataset_shard_id: "dataset-a".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            state: DatasetShardState::Consuming,
            cursor_kind: DataCursorKind::SampleOffset,
            next_sample_offset: 4,
            consumed_samples: 4,
            consumed_bytes: 512,
            completed_epochs: 0,
            last_sample_key: Some("sample-4".to_string()),
            updated_at: "2026-07-01T00:10:05Z".to_string(),
            completed_at: None,
        }],
        runtime_security(WorkloadKind::AdapterSft),
    )
    .expect("persisted runtime");

    let report = runtime.run_to_completion().expect("run completes");
    assert_eq!(report.metrics.samples_consumed, 8);
    assert_eq!(report.final_cursor.positions[0].next_sample, 12);
}

#[test]
fn persisted_bindings_reject_foreign_lease_owner() {
    let backend = RecordingBackend::default();
    let (job, assignment, config) = runtime_identity(WorkloadKind::AdapterSft, None, None);

    let error = match SftLearnerRuntime::from_persisted_state(
        job,
        assignment,
        config,
        backend,
        vec![dataset_shard("dataset-a", 12)],
        vec![DatasetShardLeaseRecord {
            lease_id: "lease-1".to_string(),
            dataset_shard_id: "dataset-a".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-9".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Requeued,
            lease_epoch: 2,
            cursor_id: None,
            lease_expires_at: Some("2026-07-01T00:20:00Z".to_string()),
            last_heartbeat_at: None,
            requeue_reason: Some(DataRequeueReason::WorkerLost),
            requeue_count: 1,
            updated_at: "2026-07-01T00:10:00Z".to_string(),
        }],
        Vec::new(),
        runtime_security(WorkloadKind::AdapterSft),
    ) {
        Ok(_) => panic!("foreign lease should be rejected"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        SftRuntimeError::DatasetLeaseOwnerMismatch { .. }
    ));
}

#[test]
fn persisted_bindings_reject_duplicate_delivery_requeue_state() {
    let backend = RecordingBackend::default();
    let (job, assignment, config) = runtime_identity(WorkloadKind::AdapterSft, None, None);

    let error = match SftLearnerRuntime::from_persisted_state(
        job,
        assignment,
        config,
        backend,
        vec![dataset_shard("dataset-a", 12)],
        vec![DatasetShardLeaseRecord {
            lease_id: "lease-1".to_string(),
            dataset_shard_id: "dataset-a".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Requeued,
            lease_epoch: 2,
            cursor_id: Some("cursor-1".to_string()),
            lease_expires_at: Some("2026-07-01T00:20:00Z".to_string()),
            last_heartbeat_at: Some("2026-07-01T00:10:00Z".to_string()),
            requeue_reason: Some(DataRequeueReason::DuplicateDelivery),
            requeue_count: 2,
            updated_at: "2026-07-01T00:10:00Z".to_string(),
        }],
        vec![DatasetProgressCursorRecord {
            cursor_id: "cursor-1".to_string(),
            dataset_shard_id: "dataset-a".to_string(),
            job_id: "job-1".to_string(),
            session_id: "session-1".to_string(),
            assignment_id: "assignment-1".to_string(),
            owner_device_id: "device-1".to_string(),
            state: DatasetShardState::Requeued,
            cursor_kind: DataCursorKind::SampleOffset,
            next_sample_offset: 4,
            consumed_samples: 4,
            consumed_bytes: 512,
            completed_epochs: 0,
            last_sample_key: Some("sample-4".to_string()),
            updated_at: "2026-07-01T00:10:05Z".to_string(),
            completed_at: None,
        }],
        runtime_security(WorkloadKind::AdapterSft),
    ) {
        Ok(_) => panic!("duplicate-delivery requeue state should fail"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        SftRuntimeError::InvalidDatasetLeaseState { .. }
    ));
}

#[test]
fn runtime_rejects_dataset_without_security_grant() {
    let backend = RecordingBackend::default();
    let (job, assignment, config) = runtime_identity(WorkloadKind::AdapterSft, None, None);
    let mut security = runtime_security(WorkloadKind::AdapterSft);
    security.snapshot.artifact_policies.clear();

    let error = match SftLearnerRuntime::new(
        job,
        assignment,
        config,
        backend,
        vec![DatasetShardAssignment {
            shard: dataset_shard("dataset-a", 12),
            start_sample: 0,
            end_sample_exclusive: 12,
        }],
        security,
    ) {
        Ok(_) => panic!("dataset access should deny without grant"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        SftRuntimeError::SecurityDenied {
            action: shared::SensitiveActionKind::ReadDatasetShard,
            ..
        }
    ));
}

fn build_runtime(
    backend: RecordingBackend,
    workload_kind: WorkloadKind,
    sample_count: u64,
    provider_override: Option<ExecutionProviderKind>,
    max_samples: Option<u64>,
) -> Result<SftLearnerRuntime<RecordingBackend>, SftRuntimeError> {
    let (job, assignment, config) = runtime_identity(workload_kind, provider_override, max_samples);
    let dataset_assignments = vec![DatasetShardAssignment {
        shard: dataset_shard("dataset-a", sample_count),
        start_sample: 0,
        end_sample_exclusive: sample_count,
    }];

    SftLearnerRuntime::new(
        job,
        assignment,
        config,
        backend,
        dataset_assignments,
        runtime_security(workload_kind),
    )
}

fn runtime_identity(
    workload_kind: WorkloadKind,
    provider_override: Option<ExecutionProviderKind>,
    max_samples: Option<u64>,
) -> (TrainingJob, RoleAssignment, SftRuntimeConfig) {
    let adapter_version_id = if workload_kind == WorkloadKind::AdapterSft {
        Some(
            AdapterVersion {
                adapter_version_id: "adapter-v1".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_kind: "lora".to_string(),
                rank: 16,
                alpha: 32,
                target_modules: vec!["q_proj".to_string()],
                parameter_count: 42,
                created_at: "2026-07-01T00:00:00Z".to_string(),
            }
            .adapter_version_id,
        )
    } else {
        None
    };
    let job = TrainingJob {
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        workload_kind,
        runtime_family: RuntimeFamily::Sft,
        runtime_mode: RuntimeMode::FitFirst,
        ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
        trainer_backend: ExternalTrainerBackend::ZipmlNative,
        status: "queued".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id,
        dataset_shard_ids: vec!["dataset-a".to_string()],
        replay_trace_ids: Vec::new(),
        required_roles: vec![RoleKind::Learner],
        target_global_batch_size: 4,
        target_micro_batch_size: 2,
        gradient_accumulation_steps: 2,
        max_steps: None,
        max_samples,
        created_at: "2026-07-01T00:00:00Z".to_string(),
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let provider = provider_override.unwrap_or(ExecutionProviderKind::Mps);
    let mut contract = BackendContractDescriptor::for_provider(provider);
    if workload_kind == WorkloadKind::Sft && provider == ExecutionProviderKind::Cpu {
        contract.supports_full_finetune = false;
    }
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
            contributed_memory: 1,
            artifact_shard: ArtifactShard {
                artifact_family: "model".to_string(),
                shard_key: "all".to_string(),
                estimated_memory: 1,
            },
            shard_worker_position: 0,
            shard_total_workers: 1,
            left_neighbor: "device-1".to_string(),
            right_neighbor: "device-1".to_string(),
            connectivity_state: None,
            listen_addrs: Vec::new(),
            direct_candidates: Vec::new(),
            assigned_capacity_units: 1,
            backend_contract: contract,
            supported_roles: vec![RoleKind::Learner],
            throughput_multiplier: Some(1.0),
            observed_tokens_per_second: None,
            observed_deferred_ratio: None,
            observed_fill_ratio: None,
            instability_score: Some(0),
        }],
        peer_punch_plans: Vec::new(),
    };
    let plan = ExecutionPlan {
        plan_id: "plan-1".to_string(),
        runtime_mode: RuntimeMode::SyncTrain,
        role_groups: vec![group],
        auxiliary_groups: Vec::new(),
        segments: vec![WorkSegment {
            segment_id: "segment-1".to_string(),
            session_id: "session-1".to_string(),
            role_group_id: "group-1".to_string(),
            execution_island_id: "island-1".to_string(),
            workload_kind,
            role: RoleKind::Learner,
            model_version_id: "model-v1".to_string(),
            dataset_shard_ids: vec!["dataset-a".to_string()],
            replay_trace_ids: Vec::new(),
            participant_device_ids: vec!["device-1".to_string()],
        }],
        initial_segment_id: "segment-1".to_string(),
    };
    let assignment = RoleAssignment {
        assignment_id: "assignment-1".to_string(),
        job_id: "job-1".to_string(),
        network_id: "net-1".to_string(),
        device_id: "device-1".to_string(),
        workload_kind,
        role: RoleKind::Learner,
        execution_plan: plan.clone(),
        active_segment: plan.segments[0].clone(),
    };
    (
        job,
        assignment,
        SftRuntimeConfig {
            checkpoint_cadence: CheckpointCadence {
                save_every_steps: 1,
            },
            export_policy: ExportPolicy {
                publish_final_artifact: true,
                publish_merged_model: workload_kind == WorkloadKind::AdapterSft,
            },
        },
    )
}

fn dataset_shard(dataset_shard_id: &str, sample_count: u64) -> DatasetShard {
    DatasetShard {
        dataset_shard_id: dataset_shard_id.to_string(),
        dataset_id: "dataset".to_string(),
        split: "train".to_string(),
        format: "parquet".to_string(),
        sample_count,
        size_bytes: 1024,
        content_hash: "hash".to_string(),
        storage_uri: format!("s3://{dataset_shard_id}"),
        created_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn runtime_security(workload_kind: WorkloadKind) -> SftRuntimeSecurity {
    let workload_label = match workload_kind {
        WorkloadKind::Sft => "sft",
        WorkloadKind::AdapterSft => "adapter_sft",
        _ => unreachable!(),
    };
    SftRuntimeSecurity {
        snapshot: RuntimeSecuritySnapshot {
            worker_trust: Some(WorkerTrustRecord {
                device_id: "device-1".to_string(),
                network_id: "net-1".to_string(),
                pool_id: Some("pool-a".to_string()),
                trust_tier: "privileged".to_string(),
                attestation_mode: "signed_heartbeat".to_string(),
                allow_public_peering: false,
                allow_untrusted_artifact_write: true,
                allowed_roles: vec!["learner".to_string()],
                allowed_workloads: vec![workload_label.to_string()],
                verified_at: "2026-07-01T00:00:00Z".to_string(),
                expires_at: None,
            }),
            role_policies: vec![RolePermissionPolicyRecord {
                rule_id: "learner-security".to_string(),
                network_id: "net-1".to_string(),
                role: "learner".to_string(),
                allowed_capabilities: vec![
                    "claim_role".to_string(),
                    "read_dataset".to_string(),
                    "read_artifact".to_string(),
                    "write_artifact".to_string(),
                ],
                required_trust_tier: "standard".to_string(),
                allowed_workloads: vec![workload_label.to_string()],
                allow_cross_pool_claims: false,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            }],
            artifact_policies: vec![
                ArtifactAccessPolicyRecord {
                    policy_id: "dataset-a-read".to_string(),
                    network_id: "net-1".to_string(),
                    resource_kind: "dataset_shard".to_string(),
                    resource_id: "dataset-a".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["learner".to_string()],
                    allowed_device_ids: vec!["device-1".to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                },
                ArtifactAccessPolicyRecord {
                    policy_id: "ckpt-1-read".to_string(),
                    network_id: "net-1".to_string(),
                    resource_kind: "checkpoint".to_string(),
                    resource_id: "job-1-ckpt-000001".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["learner".to_string()],
                    allowed_device_ids: vec!["device-1".to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                },
                ArtifactAccessPolicyRecord {
                    policy_id: "ckpt-2-read".to_string(),
                    network_id: "net-1".to_string(),
                    resource_kind: "checkpoint".to_string(),
                    resource_id: "job-1-ckpt-000002".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["learner".to_string()],
                    allowed_device_ids: vec!["device-1".to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                },
                ArtifactAccessPolicyRecord {
                    policy_id: "ckpt-3-read".to_string(),
                    network_id: "net-1".to_string(),
                    resource_kind: "checkpoint".to_string(),
                    resource_id: "job-1-ckpt-000003".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["learner".to_string()],
                    allowed_device_ids: vec!["device-1".to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                },
            ],
            peer_policies: Vec::new(),
        },
    }
}
