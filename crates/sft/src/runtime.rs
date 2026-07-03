use artifact::{
    materialize_checkpoint, plan_hugging_face_publication, plan_restore,
    CheckpointMaterializationRequest, HuggingFacePublicationRequest, HuggingFaceRepoRef,
    RestorePlanRequest, TrainerStateComponent,
};
use shared::{
    authorize_runtime_request, checkpoint_layout_is_compatible, learner_parallelism_layout,
    ArtifactFormat, ArtifactKind, ArtifactLineageRecord, ArtifactTier, AuthorizationDeniedReason,
    AuthorizationRequest, AuthorizationStatus, CheckpointPublicationRecord, CheckpointRecord,
    CheckpointRestoreCompatibility, DatasetProgressCursorRecord, DatasetShard,
    DatasetShardLeaseRecord, ExecutionProviderKind, IntegrityAlgorithm, ModelVersion,
    RoleAssignment, RoleKind, SecuredResourceKind, SensitiveActionAuditEvent, SensitiveActionKind,
    TrainingJob, WorkloadKind,
};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::backend::{
    BackendMicroBatchResult, BackendSession, BackendStartRequest, BackendUpdateResult,
    LocalTrainerBackend,
};
use crate::dataset::{
    derive_assignments_from_persisted_state, DatasetCursor, DatasetCursorSnapshot,
    DatasetShardAssignment,
};
use crate::types::{
    ExportArtifact, LearnerCheckpoint, LearnerUpdateMode, MicroBatchSlice, RuntimeIdentity,
    RuntimeMetrics, SftRunReport, SftRuntimeConfig, SftRuntimeError, SftRuntimeSecurity,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveWindow {
    window: crate::types::BatchWindow,
    next_micro_batch_index: u32,
}

pub struct SftLearnerRuntime<B> {
    identity: RuntimeIdentity,
    config: SftRuntimeConfig,
    backend: B,
    dataset_cursor: DatasetCursor,
    initial_cursor: DatasetCursorSnapshot,
    active_window: Option<ActiveWindow>,
    session: Option<BackendSession>,
    checkpoints: Vec<LearnerCheckpoint>,
    exports: Vec<ExportArtifact>,
    metrics: RuntimeMetrics,
    security: SftRuntimeSecurity,
    security_audits: Vec<SensitiveActionAuditEvent>,
}

impl<B: LocalTrainerBackend> SftLearnerRuntime<B> {
    pub fn new(
        job: TrainingJob,
        assignment: RoleAssignment,
        config: SftRuntimeConfig,
        backend: B,
        dataset_assignments: Vec<DatasetShardAssignment>,
        security: SftRuntimeSecurity,
    ) -> Result<Self, SftRuntimeError> {
        validate_runtime_inputs(&job, &assignment, config, &security)?;
        let update_mode = resolve_update_mode(&job)?;
        validate_provider_support(&assignment, update_mode)?;
        validate_dataset_binding(&job, &assignment)?;
        validate_dataset_security(&job, &assignment, &dataset_assignments, &security)?;

        let dataset_cursor = DatasetCursor::new(dataset_assignments)?;
        let initial_cursor = dataset_cursor.snapshot();

        Ok(Self {
            identity: RuntimeIdentity {
                job,
                assignment,
                update_mode,
            },
            config,
            backend,
            dataset_cursor,
            initial_cursor,
            active_window: None,
            session: None,
            checkpoints: Vec::new(),
            exports: Vec::new(),
            metrics: RuntimeMetrics::default(),
            security,
            security_audits: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_persisted_state(
        job: TrainingJob,
        assignment: RoleAssignment,
        config: SftRuntimeConfig,
        backend: B,
        shards: Vec<DatasetShard>,
        leases: Vec<DatasetShardLeaseRecord>,
        cursors: Vec<DatasetProgressCursorRecord>,
        security: SftRuntimeSecurity,
    ) -> Result<Self, SftRuntimeError> {
        let dataset_assignments =
            derive_assignments_from_persisted_state(&assignment, &shards, &leases, &cursors)?;
        Self::new(
            job,
            assignment,
            config,
            backend,
            dataset_assignments,
            security,
        )
    }

    pub fn run_to_completion(&mut self) -> Result<SftRunReport, SftRuntimeError> {
        self.ensure_session()?;

        while self.dataset_cursor.remaining_samples() > 0 {
            let remaining_budget = self
                .identity
                .job
                .max_samples
                .map(|limit| limit.saturating_sub(self.metrics.samples_consumed));

            if matches!(remaining_budget, Some(0)) {
                break;
            }

            if let Some(max_steps) = self.identity.job.max_steps {
                if self.metrics.optimizer_steps_completed >= max_steps {
                    break;
                }
            }

            let active = self.active_window.clone().unwrap_or_else(|| ActiveWindow {
                window: self
                    .dataset_cursor
                    .next_window(
                        &self.identity.job.job_id,
                        self.metrics.optimizer_steps_completed + 1,
                        samples_per_window(&self.identity.job),
                        self.identity.job.target_micro_batch_size,
                        self.identity.job.gradient_accumulation_steps,
                        remaining_budget,
                    )
                    .expect("remaining samples should produce a window"),
                next_micro_batch_index: 0,
            });
            self.active_window = Some(active.clone());

            while let Some(slice) = self.next_micro_batch_slice()? {
                let BackendMicroBatchResult { samples_processed } = self
                    .backend
                    .run_micro_batch(self.session.as_ref().expect("session"), &slice)?;
                self.metrics.micro_batches_completed += 1;
                self.metrics.samples_consumed += u64::from(samples_processed);
                self.active_window
                    .as_mut()
                    .expect("active window")
                    .next_micro_batch_index += 1;
            }

            let BackendUpdateResult {
                optimizer_step_completed,
                backend_state_reference,
                durable_state_size_bytes,
            } = self.backend.finish_optimizer_step(
                self.session.as_ref().expect("session"),
                &active.window.window_id,
                active.window.optimizer_step,
            )?;

            self.dataset_cursor.commit_window(&active.window)?;
            self.metrics.optimizer_steps_completed = optimizer_step_completed;
            self.active_window = None;

            if self.should_checkpoint() {
                let checkpoint =
                    self.build_checkpoint(backend_state_reference, durable_state_size_bytes)?;
                self.authorize(
                    SensitiveActionKind::WriteArtifact,
                    Some(SecuredResourceKind::Checkpoint),
                    Some(checkpoint.record.checkpoint_id.clone()),
                )?;
                self.backend
                    .write_checkpoint(self.session.as_ref().expect("session"), &checkpoint)?;
                self.metrics.checkpoints_emitted += 1;
                self.checkpoints.push(checkpoint);
            }
        }

        self.publish_final_export_if_needed()?;

        Ok(SftRunReport {
            job_id: self.identity.job.job_id.clone(),
            workload_kind: self.identity.job.workload_kind,
            update_mode: self.identity.update_mode,
            metrics: self.metrics.clone(),
            checkpoints: self.checkpoints.clone(),
            exports: self.exports.clone(),
            final_cursor: self.dataset_cursor.snapshot(),
            security_audits: self.security_audits.clone(),
        })
    }

    pub fn restart_from_last_checkpoint(&mut self) -> Result<(), SftRuntimeError> {
        let snapshot = self
            .checkpoints
            .last()
            .map(|checkpoint| checkpoint.resume_cursor.clone())
            .unwrap_or_else(|| self.initial_cursor.clone());
        self.dataset_cursor.restore(&snapshot)?;
        self.active_window = None;
        self.session = None;
        self.metrics.restarts += 1;
        Ok(())
    }

    pub fn seed_checkpoint(
        &mut self,
        checkpoint: LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        if !checkpoint_layout_is_compatible(
            checkpoint.record.parallelism_layout.as_ref(),
            checkpoint.record.restore_compatibility.as_ref(),
            &self.identity.assignment,
        ) {
            return Err(SftRuntimeError::ResumeCheckpointMismatch);
        }
        self.dataset_cursor.restore(&checkpoint.resume_cursor)?;
        self.metrics.optimizer_steps_completed = checkpoint.optimizer_steps_completed;
        self.metrics.micro_batches_completed = checkpoint.micro_batches_completed;
        self.metrics.samples_consumed = checkpoint.record.global_sample_count;
        self.checkpoints.push(checkpoint);
        self.active_window = None;
        self.session = None;
        Ok(())
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn ensure_session(&mut self) -> Result<(), SftRuntimeError> {
        if self.session.is_some() {
            return Ok(());
        }

        let request = BackendStartRequest {
            identity: self.identity.clone(),
            assignment: self.identity.assignment.clone(),
            samples_per_window: samples_per_window(&self.identity.job),
        };
        let session = self.backend.start_session(&request)?;
        if let Some(checkpoint) = self.checkpoints.last().cloned() {
            if !checkpoint_layout_is_compatible(
                checkpoint.record.parallelism_layout.as_ref(),
                checkpoint.record.restore_compatibility.as_ref(),
                &self.identity.assignment,
            ) {
                return Err(SftRuntimeError::ResumeCheckpointMismatch);
            }
            self.authorize(
                SensitiveActionKind::ReadArtifact,
                Some(SecuredResourceKind::Checkpoint),
                Some(checkpoint.record.checkpoint_id.clone()),
            )?;
            let target_parallelism_layout = learner_parallelism_layout(&self.identity.assignment)
                .unwrap_or_else(shared::ParallelismLayout::single_process);
            plan_restore(&RestorePlanRequest {
                checkpoint: checkpoint.record.clone(),
                manifest: checkpoint.artifact_manifest.clone(),
                target_device_id: self.identity.assignment.device_id.clone(),
                target_role: shared::RestoreTargetKind::Learner,
                target_parallelism_layout,
                preferred_source_tier: ArtifactTier::Hot,
                require_integrity_verification: true,
                session_id: Some(session.session_id.clone()),
                started_at: now_rfc3339()?,
            })
            .map_err(model_io_error)?;
            self.backend.restore_checkpoint(&session, &checkpoint)?;
        }
        self.session = Some(session);
        Ok(())
    }

    fn next_micro_batch_slice(&self) -> Result<Option<MicroBatchSlice>, SftRuntimeError> {
        let Some(active) = &self.active_window else {
            return Ok(None);
        };
        if active.next_micro_batch_index >= active.window.micro_batch_count() {
            return Ok(None);
        }

        let start_sample = active.window.start_sample
            + u64::from(active.next_micro_batch_index) * u64::from(active.window.micro_batch_size);
        if start_sample >= active.window.start_sample + active.window.sample_count {
            return Ok(None);
        }

        let remaining = active.window.start_sample + active.window.sample_count - start_sample;
        let sample_count = remaining.min(u64::from(active.window.micro_batch_size));
        let sample_count: u32 = sample_count
            .try_into()
            .map_err(|_| SftRuntimeError::Backend("micro-batch size overflow".to_string()))?;

        Ok(Some(MicroBatchSlice {
            window_id: active.window.window_id.clone(),
            dataset_shard_id: active.window.dataset_shard_id.clone(),
            storage_uri: active.window.storage_uri.clone(),
            start_sample,
            sample_count,
            micro_batch_index: active.next_micro_batch_index,
            gradient_accumulation_step: active.next_micro_batch_index + 1,
            optimizer_step: active.window.optimizer_step,
        }))
    }

    fn should_checkpoint(&self) -> bool {
        self.metrics.optimizer_steps_completed > 0
            && self
                .metrics
                .optimizer_steps_completed
                .is_multiple_of(self.config.checkpoint_cadence.save_every_steps)
    }

    fn build_checkpoint(
        &self,
        backend_state_reference: String,
        durable_state_size_bytes: u64,
    ) -> Result<LearnerCheckpoint, SftRuntimeError> {
        let now = now_rfc3339()?;
        let checkpoint_id = format!(
            "{}-ckpt-{:06}",
            self.identity.job.job_id, self.metrics.optimizer_steps_completed
        );
        let storage_uri = format!(
            "s3://{}/checkpoints/{checkpoint_id}",
            self.identity.job.network_id
        );
        let publication_uri = format!("{storage_uri}/publish");
        let parallelism_layout = learner_parallelism_layout(&self.identity.assignment)
            .unwrap_or_else(shared::ParallelismLayout::single_process);
        let record = CheckpointRecord {
            checkpoint_id: checkpoint_id.clone(),
            job_id: self.identity.job.job_id.clone(),
            model_version_id: self.identity.job.model_version_id.clone(),
            adapter_version_id: self.identity.job.adapter_version_id.clone(),
            workload_kind: self.identity.job.workload_kind,
            step: self.metrics.optimizer_steps_completed,
            global_sample_count: self.metrics.samples_consumed,
            size_bytes: durable_state_size_bytes.max(self.metrics.samples_consumed * 64),
            storage_uri: storage_uri.clone(),
            content_hash: format!("sha256:{checkpoint_id}:{}", self.metrics.samples_consumed),
            artifact_manifest_id: None,
            storage_tier: None,
            parallelism_layout: Some(parallelism_layout),
            restore_compatibility: Some(CheckpointRestoreCompatibility::fixed_layout_only()),
            created_at: now.clone(),
        };
        let checkpoint_components = sft_checkpoint_components(
            &self.identity,
            &checkpoint_id,
            self.metrics.optimizer_steps_completed,
            self.metrics.samples_consumed,
        );
        let materialization = materialize_checkpoint(&CheckpointMaterializationRequest {
            checkpoint: record.clone(),
            created_by_device_id: self.identity.assignment.device_id.clone(),
            role: RoleKind::Learner,
            source_tier: ArtifactTier::Hot,
            target_tier: ArtifactTier::Warm,
            chunk_size_bytes: 4_096,
            resumable: true,
            retention_class: shared::RetentionClass::Job,
            keep_hot_until: Some(now.clone()),
            keep_warm_until: None,
            delete_after: self.identity.job.updated_at.clone(),
            components: checkpoint_components,
        })
        .map_err(model_io_error)?;
        let publication = CheckpointPublicationRecord {
            publication_id: format!("{checkpoint_id}-publication"),
            checkpoint_id: checkpoint_id.clone(),
            device_id: self.identity.assignment.device_id.clone(),
            network_id: self.identity.job.network_id.clone(),
            status: "published".to_string(),
            publication_uri: Some(publication_uri),
            publication_tier: Some("warm".to_string()),
            created_at: now,
        };

        Ok(LearnerCheckpoint {
            record: CheckpointRecord {
                artifact_manifest_id: Some(materialization.manifest.manifest_id.clone()),
                storage_tier: Some(ArtifactTier::Warm),
                ..record
            },
            publication,
            artifact_manifest: materialization.manifest,
            tier_locations: materialization.tier_locations,
            transfer_session: materialization.transfer_session,
            retention_policy: materialization.retention_policy,
            artifact_lineage: materialization.lineage,
            optimizer_state_shards: materialization.optimizer_shards,
            resume_cursor: self.dataset_cursor.snapshot(),
            update_mode: self.identity.update_mode,
            optimizer_steps_completed: self.metrics.optimizer_steps_completed,
            micro_batches_completed: self.metrics.micro_batches_completed,
            backend_state_reference,
        })
    }

    fn publish_final_export_if_needed(&mut self) -> Result<(), SftRuntimeError> {
        if !self.config.export_policy.publish_final_artifact
            || self.metrics.optimizer_steps_completed == 0
        {
            return Ok(());
        }
        if self.config.export_policy.publish_merged_model
            && self.identity.update_mode != LearnerUpdateMode::Adapter
        {
            return Err(SftRuntimeError::ExportPolicyConflict);
        }

        let checkpoint = self
            .checkpoints
            .last()
            .cloned()
            .unwrap_or(self.build_checkpoint("final-export".to_string(), 0)?);
        let now = now_rfc3339()?;
        let artifact_kind = match self.identity.update_mode {
            LearnerUpdateMode::Adapter => {
                if self.config.export_policy.publish_merged_model {
                    "merged_model"
                } else {
                    "adapter"
                }
            }
            LearnerUpdateMode::FullWeight => "model",
        }
        .to_string();
        let artifact_id = format!(
            "{}-export-{:06}",
            self.identity.job.job_id, self.metrics.optimizer_steps_completed
        );
        let publication_plan = plan_hugging_face_publication(&HuggingFacePublicationRequest {
            repo: HuggingFaceRepoRef {
                repo_id: format!(
                    "{}/{}",
                    self.identity.job.network_id, self.identity.job.model_version_id
                ),
                revision: checkpoint.record.checkpoint_id.clone(),
            },
            model_version: runtime_model_version(&self.identity, checkpoint.record.size_bytes),
            checkpoint: checkpoint.record.clone(),
            checkpoint_manifest: checkpoint.artifact_manifest.clone(),
            adapter_version: self.identity.job.adapter_version_id.as_ref().map(
                |adapter_version_id| shared::AdapterVersion {
                    adapter_version_id: adapter_version_id.clone(),
                    model_version_id: self.identity.job.model_version_id.clone(),
                    adapter_kind: "lora".to_string(),
                    rank: 0,
                    alpha: 0,
                    target_modules: Vec::new(),
                    parameter_count: checkpoint.record.size_bytes,
                    created_at: self.identity.job.updated_at.clone(),
                },
            ),
            export_precision: "bf16".to_string(),
            export_quantization: None,
            include_tokenizer: true,
            include_adapter: self.identity.update_mode == LearnerUpdateMode::Adapter,
            include_optimizer_state: true,
            optimizer_shard_count: checkpoint.optimizer_state_shards.len() as u32,
            include_replay_bindings: false,
            created_at: now.clone(),
        })
        .map_err(model_io_error)?;
        let export = ExportArtifact {
            publication_id: format!("{artifact_id}-publication"),
            artifact_id: artifact_id.clone(),
            artifact_kind: artifact_kind.clone(),
            model_version_id: self.identity.job.model_version_id.clone(),
            adapter_version_id: self.identity.job.adapter_version_id.clone(),
            merged_model_version_id: Some(publication_plan.merged_export.merged_export_version_id),
            checkpoint_id: checkpoint.record.checkpoint_id.clone(),
            lineage: ArtifactLineageRecord {
                artifact_id,
                ..publication_plan.lineage
            },
            publication_uri: publication_plan.merged_export.storage_uri,
            publication_repo: Some(publication_plan.repo),
            publication_assets: publication_plan.assets,
        };
        self.backend
            .publish_export(self.session.as_ref().expect("session"), &export)?;
        self.metrics.exports_published += 1;
        self.exports.push(export);
        Ok(())
    }

    fn authorize(
        &mut self,
        action: SensitiveActionKind,
        resource_kind: Option<SecuredResourceKind>,
        resource_id: Option<String>,
    ) -> Result<(), SftRuntimeError> {
        let request = AuthorizationRequest {
            request_id: format!(
                "{}-{:?}-{}",
                self.identity.job.job_id,
                action,
                resource_id.clone().unwrap_or_else(|| "runtime".to_string())
            ),
            network_id: self.identity.assignment.network_id.clone(),
            principal_device_id: Some(self.identity.assignment.device_id.clone()),
            principal_user_id: None,
            action,
            role: Some(self.identity.assignment.role),
            workload_kind: Some(self.identity.job.workload_kind),
            resource_kind,
            resource_id,
            target_device_id: None,
        };
        let decision = authorize_runtime_request(&self.security.snapshot, &request);
        self.security_audits.push(SensitiveActionAuditEvent {
            audit_id: format!("audit-{}", request.request_id),
            network_id: request.network_id.clone(),
            action,
            status: decision.status,
            principal_device_id: request.principal_device_id.clone(),
            principal_user_id: None,
            role: request.role,
            workload_kind: request.workload_kind,
            resource_kind: request.resource_kind,
            resource_id: request.resource_id.clone(),
            target_device_id: None,
            policy_ids: decision.policy_ids.clone(),
            occurred_at: now_rfc3339()?,
            detail: decision
                .denied_reason
                .map(|reason| format!("{reason:?}"))
                .or_else(|| Some("allowed".to_string())),
        });
        match decision.status {
            AuthorizationStatus::Allowed => Ok(()),
            AuthorizationStatus::Denied => Err(SftRuntimeError::SecurityDenied {
                action,
                reason: decision
                    .denied_reason
                    .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
            }),
        }
    }
}

fn validate_runtime_inputs(
    job: &TrainingJob,
    assignment: &RoleAssignment,
    config: SftRuntimeConfig,
    security: &SftRuntimeSecurity,
) -> Result<(), SftRuntimeError> {
    if !matches!(
        job.workload_kind,
        WorkloadKind::Sft | WorkloadKind::AdapterSft
    ) {
        return Err(SftRuntimeError::UnsupportedWorkload(job.workload_kind));
    }
    if assignment.workload_kind != job.workload_kind {
        return Err(SftRuntimeError::AssignmentWorkloadMismatch);
    }
    if assignment.role != RoleKind::Learner {
        return Err(SftRuntimeError::AssignmentRoleMismatch);
    }
    config.checkpoint_cadence.validate()?;

    let per_step =
        u64::from(job.target_micro_batch_size) * u64::from(job.gradient_accumulation_steps);
    if job.target_micro_batch_size == 0
        || job.gradient_accumulation_steps == 0
        || job.target_global_batch_size == 0
        || per_step == 0
        || per_step > u64::from(job.target_global_batch_size)
        || !job
            .target_global_batch_size
            .is_multiple_of(job.target_micro_batch_size * job.gradient_accumulation_steps)
    {
        return Err(SftRuntimeError::InvalidBatchGeometry {
            target_global_batch_size: job.target_global_batch_size,
            target_micro_batch_size: job.target_micro_batch_size,
            gradient_accumulation_steps: job.gradient_accumulation_steps,
        });
    }

    let decision = authorize_runtime_request(
        &security.snapshot,
        &AuthorizationRequest {
            request_id: format!("{}-claim-role", job.job_id),
            network_id: assignment.network_id.clone(),
            principal_device_id: Some(assignment.device_id.clone()),
            principal_user_id: None,
            action: SensitiveActionKind::ClaimRole,
            role: Some(assignment.role),
            workload_kind: Some(job.workload_kind),
            resource_kind: None,
            resource_id: None,
            target_device_id: None,
        },
    );
    if decision.status == AuthorizationStatus::Denied {
        return Err(SftRuntimeError::SecurityDenied {
            action: SensitiveActionKind::ClaimRole,
            reason: decision
                .denied_reason
                .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
        });
    }

    Ok(())
}

fn resolve_update_mode(job: &TrainingJob) -> Result<LearnerUpdateMode, SftRuntimeError> {
    match job.workload_kind {
        WorkloadKind::AdapterSft => {
            if job.adapter_version_id.is_none() {
                return Err(SftRuntimeError::MissingAdapterVersion);
            }
            Ok(LearnerUpdateMode::Adapter)
        }
        WorkloadKind::Sft => Ok(LearnerUpdateMode::FullWeight),
        other => Err(SftRuntimeError::UnsupportedWorkload(other)),
    }
}

fn validate_provider_support(
    assignment: &RoleAssignment,
    update_mode: LearnerUpdateMode,
) -> Result<(), SftRuntimeError> {
    let provider = assignment
        .execution_plan
        .role_groups
        .iter()
        .find(|group| group.group_id == assignment.active_segment.role_group_id)
        .and_then(|group| {
            group
                .members
                .iter()
                .find(|member| member.device_id == assignment.device_id)
        })
        .map(|member| member.backend_contract.provider)
        .unwrap_or(ExecutionProviderKind::Cpu);
    let contract = assignment
        .execution_plan
        .role_groups
        .iter()
        .find(|group| group.group_id == assignment.active_segment.role_group_id)
        .and_then(|group| {
            group
                .members
                .iter()
                .find(|member| member.device_id == assignment.device_id)
        })
        .map(|member| member.backend_contract.clone());

    if let Some(contract) = contract {
        match update_mode {
            LearnerUpdateMode::Adapter if !contract.supports_adapter_sft => {
                Err(SftRuntimeError::AdapterTrainingNotSupported {
                    provider: provider.as_str().to_string(),
                })
            }
            LearnerUpdateMode::FullWeight if !contract.supports_full_finetune => {
                Err(SftRuntimeError::FullWeightNotSupported {
                    provider: provider.as_str().to_string(),
                })
            }
            _ => Ok(()),
        }
    } else {
        Ok(())
    }
}

fn validate_dataset_binding(
    job: &TrainingJob,
    assignment: &RoleAssignment,
) -> Result<(), SftRuntimeError> {
    let active_segment_ids = &assignment.active_segment.dataset_shard_ids;
    if !active_segment_ids.is_empty() && active_segment_ids != &job.dataset_shard_ids {
        return Err(SftRuntimeError::AssignmentDatasetMismatch);
    }
    Ok(())
}

fn validate_dataset_security(
    job: &TrainingJob,
    assignment: &RoleAssignment,
    dataset_assignments: &[DatasetShardAssignment],
    security: &SftRuntimeSecurity,
) -> Result<(), SftRuntimeError> {
    for shard_assignment in dataset_assignments {
        let decision = authorize_runtime_request(
            &security.snapshot,
            &AuthorizationRequest {
                request_id: format!(
                    "{}-dataset-{}",
                    job.job_id, shard_assignment.shard.dataset_shard_id
                ),
                network_id: assignment.network_id.clone(),
                principal_device_id: Some(assignment.device_id.clone()),
                principal_user_id: None,
                action: SensitiveActionKind::ReadDatasetShard,
                role: Some(assignment.role),
                workload_kind: Some(job.workload_kind),
                resource_kind: Some(SecuredResourceKind::DatasetShard),
                resource_id: Some(shard_assignment.shard.dataset_shard_id.clone()),
                target_device_id: None,
            },
        );
        if decision.status == AuthorizationStatus::Denied {
            return Err(SftRuntimeError::SecurityDenied {
                action: SensitiveActionKind::ReadDatasetShard,
                reason: decision
                    .denied_reason
                    .unwrap_or(AuthorizationDeniedReason::DatasetAccessDenied),
            });
        }
    }
    Ok(())
}

fn samples_per_window(job: &TrainingJob) -> u64 {
    u64::from(job.target_micro_batch_size) * u64::from(job.gradient_accumulation_steps)
}

fn now_rfc3339() -> Result<String, SftRuntimeError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|err| SftRuntimeError::Backend(format!("failed to format timestamp: {err}")))
}

fn model_io_error(error: artifact::ModelIoError) -> SftRuntimeError {
    SftRuntimeError::Backend(format!("model-io planning failed: {error:?}"))
}

fn runtime_model_version(identity: &RuntimeIdentity, parameter_count: u64) -> ModelVersion {
    let model_family = identity
        .assignment
        .execution_plan
        .role_groups
        .iter()
        .find(|group| group.group_id == identity.assignment.active_segment.role_group_id)
        .map(|group| group.model_family.clone())
        .unwrap_or_else(|| "unknown".to_string());
    ModelVersion {
        model_version_id: identity.job.model_version_id.clone(),
        model_family: model_family.clone(),
        base_model: model_family,
        revision: identity.job.updated_at.clone(),
        tokenizer_revision: identity.job.updated_at.clone(),
        parameter_count,
        precision: "bf16".to_string(),
        sequence_length: 8_192,
        tags: vec!["runtime-derived".to_string()],
        created_at: identity.job.updated_at.clone(),
    }
}

fn sft_checkpoint_components(
    identity: &RuntimeIdentity,
    checkpoint_id: &str,
    optimizer_step: u64,
    sample_count: u64,
) -> Vec<TrainerStateComponent> {
    let checkpoint_kind = match identity.update_mode {
        LearnerUpdateMode::Adapter => ArtifactKind::AdapterCheckpoint,
        LearnerUpdateMode::FullWeight => ArtifactKind::ModelCheckpoint,
    };
    let checkpoint_root = format!(
        "s3://{}/checkpoints/{checkpoint_id}",
        identity.job.network_id
    );
    vec![
        TrainerStateComponent {
            component_id: "model_state".to_string(),
            artifact_kind: checkpoint_kind,
            format: ArtifactFormat::Safetensors,
            role: Some(RoleKind::Learner),
            shard_key: Some("rank-0".to_string()),
            size_bytes: sample_count.saturating_mul(48).max(4_096),
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:model"),
            },
            storage_uri: format!("{checkpoint_root}/model.safetensors"),
        },
        TrainerStateComponent {
            component_id: "tokenizer".to_string(),
            artifact_kind: checkpoint_kind,
            format: ArtifactFormat::Jsonl,
            role: None,
            shard_key: None,
            size_bytes: 2_048,
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:tokenizer"),
            },
            storage_uri: format!("{checkpoint_root}/tokenizer.json"),
        },
        TrainerStateComponent {
            component_id: "optimizer-rank-0".to_string(),
            artifact_kind: ArtifactKind::OptimizerStateShard,
            format: ArtifactFormat::Npz,
            role: Some(RoleKind::Learner),
            shard_key: Some("rank-0".to_string()),
            size_bytes: 4_096 + optimizer_step.saturating_mul(32),
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:optimizer"),
            },
            storage_uri: format!("{checkpoint_root}/optimizer-rank-0.npz"),
        },
        TrainerStateComponent {
            component_id: "curriculum-state".to_string(),
            artifact_kind: checkpoint_kind,
            format: ArtifactFormat::Jsonl,
            role: None,
            shard_key: None,
            size_bytes: 1_024,
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:curriculum"),
            },
            storage_uri: format!("{checkpoint_root}/curriculum-state.json"),
        },
    ]
}
