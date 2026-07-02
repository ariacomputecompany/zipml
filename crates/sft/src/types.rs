use artifact::{HuggingFaceAsset, HuggingFaceRepoRef};
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt::{Display, Formatter};

use shared::{
    ArtifactLineageRecord, ArtifactManifestRecord, ArtifactTierLocationRecord,
    ArtifactTransferSessionRecord, AuthorizationDeniedReason, CheckpointPublicationRecord,
    CheckpointRecord, DataLeaseState, OptimizerStateShardRecord, RetentionPolicyRecord,
    RoleAssignment, RuntimeSecuritySnapshot, SensitiveActionAuditEvent, SensitiveActionKind,
    TrainingJob, WorkloadKind,
};

use crate::dataset::DatasetCursorSnapshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LearnerUpdateMode {
    Adapter,
    FullWeight,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointCadence {
    pub save_every_steps: u64,
}

impl CheckpointCadence {
    pub fn validate(self) -> Result<Self, SftRuntimeError> {
        if self.save_every_steps == 0 {
            return Err(SftRuntimeError::InvalidCheckpointCadence);
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportPolicy {
    pub publish_final_artifact: bool,
    pub publish_merged_model: bool,
}

impl Default for ExportPolicy {
    fn default() -> Self {
        Self {
            publish_final_artifact: true,
            publish_merged_model: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SftRuntimeConfig {
    pub checkpoint_cadence: CheckpointCadence,
    pub export_policy: ExportPolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchWindow {
    pub window_id: String,
    pub dataset_shard_id: String,
    pub storage_uri: String,
    pub start_sample: u64,
    pub sample_count: u64,
    pub micro_batch_size: u32,
    pub gradient_accumulation_steps: u32,
    pub optimizer_step: u64,
}

impl BatchWindow {
    pub fn micro_batch_count(&self) -> u32 {
        self.gradient_accumulation_steps
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroBatchSlice {
    pub window_id: String,
    pub dataset_shard_id: String,
    pub storage_uri: String,
    pub start_sample: u64,
    pub sample_count: u32,
    pub micro_batch_index: u32,
    pub gradient_accumulation_step: u32,
    pub optimizer_step: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearnerCheckpoint {
    pub record: CheckpointRecord,
    pub publication: CheckpointPublicationRecord,
    pub artifact_manifest: ArtifactManifestRecord,
    pub tier_locations: Vec<ArtifactTierLocationRecord>,
    pub transfer_session: ArtifactTransferSessionRecord,
    pub retention_policy: RetentionPolicyRecord,
    pub artifact_lineage: ArtifactLineageRecord,
    pub optimizer_state_shards: Vec<OptimizerStateShardRecord>,
    pub resume_cursor: DatasetCursorSnapshot,
    pub update_mode: LearnerUpdateMode,
    pub optimizer_steps_completed: u64,
    pub micro_batches_completed: u64,
    pub backend_state_reference: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportArtifact {
    pub publication_id: String,
    pub artifact_id: String,
    pub artifact_kind: String,
    pub model_version_id: String,
    pub adapter_version_id: Option<String>,
    pub merged_model_version_id: Option<String>,
    pub checkpoint_id: String,
    pub lineage: ArtifactLineageRecord,
    pub publication_uri: String,
    pub publication_repo: Option<HuggingFaceRepoRef>,
    pub publication_assets: Vec<HuggingFaceAsset>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RuntimeMetrics {
    pub optimizer_steps_completed: u64,
    pub micro_batches_completed: u64,
    pub samples_consumed: u64,
    pub checkpoints_emitted: u64,
    pub exports_published: u64,
    pub restarts: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SftRunReport {
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub update_mode: LearnerUpdateMode,
    pub metrics: RuntimeMetrics,
    pub checkpoints: Vec<LearnerCheckpoint>,
    pub exports: Vec<ExportArtifact>,
    pub final_cursor: DatasetCursorSnapshot,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeIdentity {
    pub job: TrainingJob,
    pub assignment: RoleAssignment,
    pub update_mode: LearnerUpdateMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SftRuntimeError {
    UnsupportedWorkload(WorkloadKind),
    AssignmentWorkloadMismatch,
    AssignmentRoleMismatch,
    AssignmentDatasetMismatch,
    MissingDatasetLease {
        dataset_shard_id: String,
    },
    DatasetLeaseOwnerMismatch {
        dataset_shard_id: String,
        expected_device_id: String,
        actual_device_id: String,
    },
    DatasetLeaseAssignmentMismatch {
        dataset_shard_id: String,
        expected_assignment_id: String,
        actual_assignment_id: String,
    },
    InvalidDatasetLeaseState {
        dataset_shard_id: String,
        state: DataLeaseState,
    },
    DatasetCursorOwnerMismatch {
        cursor_id: String,
        expected_device_id: String,
        actual_device_id: String,
    },
    DatasetCursorAssignmentMismatch {
        cursor_id: String,
        expected_assignment_id: String,
        actual_assignment_id: String,
    },
    EmptyDatasetAssignments,
    InvalidDatasetRange {
        dataset_shard_id: String,
        start_sample: u64,
        end_sample_exclusive: u64,
        sample_count: u64,
    },
    InvalidBatchGeometry {
        target_global_batch_size: u32,
        target_micro_batch_size: u32,
        gradient_accumulation_steps: u32,
    },
    InvalidCheckpointCadence,
    MissingAdapterVersion,
    FullWeightNotSupported {
        provider: String,
    },
    AdapterTrainingNotSupported {
        provider: String,
    },
    ResumeCheckpointMismatch,
    ExportPolicyConflict,
    SecurityDenied {
        action: SensitiveActionKind,
        reason: AuthorizationDeniedReason,
    },
    Backend(String),
}

impl Display for SftRuntimeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedWorkload(kind) => {
                write!(f, "unsupported workload for SFT runtime: {kind:?}")
            }
            Self::AssignmentWorkloadMismatch => {
                write!(f, "assignment workload does not match the submitted job")
            }
            Self::AssignmentRoleMismatch => {
                write!(f, "assignment role must be learner for SFT execution")
            }
            Self::AssignmentDatasetMismatch => {
                write!(f, "assignment segment datasets do not match learner datasets")
            }
            Self::MissingDatasetLease { dataset_shard_id } => {
                write!(f, "dataset shard {dataset_shard_id} is missing a durable lease")
            }
            Self::DatasetLeaseOwnerMismatch {
                dataset_shard_id,
                expected_device_id,
                actual_device_id,
            } => write!(
                f,
                "dataset shard {dataset_shard_id} lease belongs to {actual_device_id}, expected {expected_device_id}"
            ),
            Self::DatasetLeaseAssignmentMismatch {
                dataset_shard_id,
                expected_assignment_id,
                actual_assignment_id,
            } => write!(
                f,
                "dataset shard {dataset_shard_id} lease belongs to assignment {actual_assignment_id}, expected {expected_assignment_id}"
            ),
            Self::InvalidDatasetLeaseState {
                dataset_shard_id,
                state,
            } => write!(
                f,
                "dataset shard {dataset_shard_id} is in invalid lease state {:?}",
                state
            ),
            Self::DatasetCursorOwnerMismatch {
                cursor_id,
                expected_device_id,
                actual_device_id,
            } => write!(
                f,
                "dataset cursor {cursor_id} belongs to {actual_device_id}, expected {expected_device_id}"
            ),
            Self::DatasetCursorAssignmentMismatch {
                cursor_id,
                expected_assignment_id,
                actual_assignment_id,
            } => write!(
                f,
                "dataset cursor {cursor_id} belongs to assignment {actual_assignment_id}, expected {expected_assignment_id}"
            ),
            Self::EmptyDatasetAssignments => write!(f, "dataset assignments cannot be empty"),
            Self::InvalidDatasetRange {
                dataset_shard_id,
                start_sample,
                end_sample_exclusive,
                sample_count,
            } => write!(
                f,
                "dataset shard {dataset_shard_id} has invalid range {start_sample}..{end_sample_exclusive} for {sample_count} samples"
            ),
            Self::InvalidBatchGeometry {
                target_global_batch_size,
                target_micro_batch_size,
                gradient_accumulation_steps,
            } => write!(
                f,
                "invalid batch geometry: global={target_global_batch_size} micro={target_micro_batch_size} accumulation={gradient_accumulation_steps}"
            ),
            Self::InvalidCheckpointCadence => {
                write!(f, "checkpoint cadence must save at least every 1 step")
            }
            Self::MissingAdapterVersion => {
                write!(f, "adapter workload requires an adapter_version_id")
            }
            Self::FullWeightNotSupported { provider } => {
                write!(f, "provider {provider} does not support full-weight fine-tuning")
            }
            Self::AdapterTrainingNotSupported { provider } => {
                write!(f, "provider {provider} does not support adapter fine-tuning")
            }
            Self::ResumeCheckpointMismatch => {
                write!(f, "resume checkpoint does not match the active runtime identity")
            }
            Self::ExportPolicyConflict => {
                write!(f, "merged exports are only valid for adapter-first execution")
            }
            Self::SecurityDenied { action, reason } => {
                write!(f, "runtime security denied {:?}: {:?}", action, reason)
            }
            Self::Backend(message) => write!(f, "{message}"),
        }
    }
}

impl Error for SftRuntimeError {}

#[derive(Debug, Clone)]
pub struct SftRuntimeSecurity {
    pub snapshot: RuntimeSecuritySnapshot,
}
