use zipml_sft::{
    BackendMicroBatchResult, BackendSession, BackendStartRequest, BackendUpdateResult,
    CheckpointCadence, DatasetShardAssignment, ExportArtifact, ExportPolicy, LearnerCheckpoint,
    LocalTrainerBackend, MicroBatchSlice, SftLearnerRuntime, SftRuntimeConfig, SftRuntimeError,
};
use zipml_shared::{
    AdapterVersion, ArtifactShard, BackendContractDescriptor, DatasetShard, ExecutionGroupMember,
    ExecutionIslandClass, ExecutionPlan, ExecutionProtocolClass, ExecutionProviderKind,
    ProviderCompatibilityClass, RoleAssignment, RoleGroup, RoleKind, RuntimeMode, TrainingJob,
    TransportCapabilityTier, WorkSegment, WorkloadKind,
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

fn build_runtime(
    backend: RecordingBackend,
    workload_kind: WorkloadKind,
    sample_count: u64,
    provider_override: Option<ExecutionProviderKind>,
    max_samples: Option<u64>,
) -> Result<SftLearnerRuntime<RecordingBackend>, SftRuntimeError> {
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
    let provider = provider_override.unwrap_or(ExecutionProviderKind::Metal);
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
            ExecutionProviderKind::Metal => ProviderCompatibilityClass::MetalFastPath,
            ExecutionProviderKind::Cuda => ProviderCompatibilityClass::CudaFastPath,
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
    let dataset_assignments = vec![DatasetShardAssignment {
        shard: DatasetShard {
            dataset_shard_id: "dataset-a".to_string(),
            dataset_id: "dataset".to_string(),
            split: "train".to_string(),
            format: "parquet".to_string(),
            sample_count,
            size_bytes: 1024,
            content_hash: "hash".to_string(),
            storage_uri: "s3://dataset-a".to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        },
        start_sample: 0,
        end_sample_exclusive: sample_count,
    }];

    SftLearnerRuntime::new(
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
        backend,
        dataset_assignments,
    )
}
