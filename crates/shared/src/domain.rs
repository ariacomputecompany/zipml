use serde::{Deserialize, Serialize};

use crate::architecture::{ExternalTrainerBackend, RuntimeFamily, RuntimeOwnershipMode};
use crate::rollout::{RolloutDeterminismMode, RolloutParityMitigation, RolloutRoutingProvenance};
use crate::runtime::{RoleKind, RuntimeMode, WorkloadKind};
use crate::RoleAssignment;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelVersion {
    pub model_version_id: String,
    pub model_family: String,
    pub base_model: String,
    pub revision: String,
    pub tokenizer_revision: String,
    pub parameter_count: u64,
    pub precision: String,
    pub sequence_length: u32,
    #[serde(default)]
    pub tags: Vec<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AdapterVersion {
    pub adapter_version_id: String,
    pub model_version_id: String,
    pub adapter_kind: String,
    pub rank: u32,
    pub alpha: u32,
    pub target_modules: Vec<String>,
    pub parameter_count: u64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RewardModelVersion {
    pub reward_model_version_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub reward_head_revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_revision: Option<String>,
    pub parameter_count: u64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MergedExportVersion {
    pub merged_export_version_id: String,
    pub model_version_id: String,
    pub adapter_version_id: String,
    pub precision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    pub parameter_count: u64,
    pub storage_uri: String,
    pub content_hash: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetShard {
    pub dataset_shard_id: String,
    pub dataset_id: String,
    pub split: String,
    pub format: String,
    pub sample_count: u64,
    pub size_bytes: u64,
    pub content_hash: String,
    pub storage_uri: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayTrace {
    pub replay_trace_id: String,
    pub job_id: String,
    pub rollout_session_id: String,
    pub actor_model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_model_version_id: Option<String>,
    pub rollout_engine_id: String,
    pub rollout_backend: String,
    pub rollout_backend_version: String,
    pub precision_recipe: String,
    pub determinism_mode: RolloutDeterminismMode,
    pub max_logprob_drift_micros: u64,
    pub parity_mitigation: RolloutParityMitigation,
    #[serde(default)]
    pub routing_provenance: RolloutRoutingProvenance,
    pub sample_count: u64,
    pub token_count: u64,
    pub storage_uri: String,
    pub content_hash: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParallelismLayout {
    pub data_parallel_degree: u32,
    pub tensor_parallel_degree: u32,
    pub pipeline_parallel_degree: u32,
    pub context_parallel_degree: u32,
    pub expert_parallel_degree: u32,
}

impl ParallelismLayout {
    pub const fn single_process() -> Self {
        Self {
            data_parallel_degree: 1,
            tensor_parallel_degree: 1,
            pipeline_parallel_degree: 1,
            context_parallel_degree: 1,
            expert_parallel_degree: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointRestoreCompatibility {
    pub reshape_allowed: bool,
    pub supports_tensor_parallel_resize: bool,
    pub supports_pipeline_parallel_resize: bool,
    pub supports_context_parallel_resize: bool,
    pub supports_expert_parallel_resize: bool,
}

impl CheckpointRestoreCompatibility {
    pub const fn fixed_layout_only() -> Self {
        Self {
            reshape_allowed: false,
            supports_tensor_parallel_resize: false,
            supports_pipeline_parallel_resize: false,
            supports_context_parallel_resize: false,
            supports_expert_parallel_resize: false,
        }
    }
}

pub fn checkpoint_layout_is_compatible(
    checkpoint_layout: Option<&ParallelismLayout>,
    restore_compatibility: Option<&CheckpointRestoreCompatibility>,
    assignment: &RoleAssignment,
) -> bool {
    let Some(checkpoint_layout) = checkpoint_layout else {
        return true;
    };
    let Some(active_layout) = learner_parallelism_layout(assignment) else {
        return true;
    };

    if checkpoint_layout == &active_layout {
        return true;
    }

    let Some(compatibility) = restore_compatibility else {
        return false;
    };
    if !compatibility.reshape_allowed {
        return false;
    }

    checkpoint_layout.data_parallel_degree == active_layout.data_parallel_degree
        && (checkpoint_layout.tensor_parallel_degree == active_layout.tensor_parallel_degree
            || compatibility.supports_tensor_parallel_resize)
        && (checkpoint_layout.pipeline_parallel_degree == active_layout.pipeline_parallel_degree
            || compatibility.supports_pipeline_parallel_resize)
        && (checkpoint_layout.context_parallel_degree == active_layout.context_parallel_degree
            || compatibility.supports_context_parallel_resize)
        && (checkpoint_layout.expert_parallel_degree == active_layout.expert_parallel_degree
            || compatibility.supports_expert_parallel_resize)
}

pub fn learner_parallelism_layout(assignment: &RoleAssignment) -> Option<ParallelismLayout> {
    let learner_group = assignment.execution_plan.role_groups.iter().find(|group| {
        group.group_id == assignment.active_segment.role_group_id && group.role == RoleKind::Learner
    })?;
    let data_parallel_degree = learner_group.members.len().max(1) as u32;
    Some(ParallelismLayout {
        data_parallel_degree,
        ..ParallelismLayout::single_process()
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    ModelCheckpoint,
    AdapterCheckpoint,
    RewardModelCheckpoint,
    MergedExport,
    OptimizerStateShard,
    ReplayTraceBundle,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFormat {
    Safetensors,
    PyTorch,
    Npz,
    Jsonl,
    Parquet,
    ArrowIpc,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactTier {
    Hot,
    Warm,
    Cold,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IntegrityAlgorithm {
    Sha256,
    Blake3,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactProvenanceKind {
    JobOutput,
    CheckpointMaterialization,
    RestoreBundle,
    ReplayCapture,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RestoreTargetKind {
    Actor,
    Learner,
    Verifier,
    Evaluator,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RetentionClass {
    Session,
    Job,
    PublishedVersion,
    Audit,
    Replay,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactChecksum {
    pub algorithm: IntegrityAlgorithm,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactChunkManifest {
    pub chunk_id: String,
    pub chunk_index: u32,
    pub byte_offset: u64,
    pub size_bytes: u64,
    pub checksum: ArtifactChecksum,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactComponentManifest {
    pub component_id: String,
    pub artifact_kind: ArtifactKind,
    pub format: ArtifactFormat,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<RoleKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard_key: Option<String>,
    pub size_bytes: u64,
    pub checksum: ArtifactChecksum,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactTierLocation {
    pub tier: ArtifactTier,
    pub storage_uri: String,
    pub content_hash: String,
    pub size_bytes: u64,
    pub available: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactManifest {
    pub manifest_id: String,
    pub artifact_id: String,
    pub artifact_kind: ArtifactKind,
    pub format: ArtifactFormat,
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub created_by_device_id: String,
    pub size_bytes: u64,
    pub chunk_size_bytes: u64,
    pub checksum: ArtifactChecksum,
    #[serde(default)]
    pub components: Vec<ArtifactComponentManifest>,
    #[serde(default)]
    pub chunks: Vec<ArtifactChunkManifest>,
    #[serde(default)]
    pub tiers: Vec<ArtifactTierLocation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallelism_layout: Option<ParallelismLayout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_restore_compatibility: Option<CheckpointRestoreCompatibility>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OptimizerStateShard {
    pub optimizer_state_shard_id: String,
    pub checkpoint_id: String,
    pub role_group_id: String,
    pub shard_index: u32,
    pub shard_count: u32,
    pub format: ArtifactFormat,
    pub size_bytes: u64,
    pub storage_uri: String,
    pub checksum: ArtifactChecksum,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointRecord {
    pub checkpoint_id: String,
    pub job_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub workload_kind: WorkloadKind,
    pub step: u64,
    pub global_sample_count: u64,
    pub size_bytes: u64,
    pub storage_uri: String,
    pub content_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_manifest_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub storage_tier: Option<ArtifactTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallelism_layout: Option<ParallelismLayout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restore_compatibility: Option<CheckpointRestoreCompatibility>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EvaluationResult {
    pub evaluation_result_id: String,
    pub job_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub benchmark: String,
    pub split: String,
    pub metric_name: String,
    pub metric_value_micros: i64,
    pub sample_count: u64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainingJob {
    pub job_id: String,
    pub network_id: String,
    pub workload_kind: WorkloadKind,
    pub runtime_family: RuntimeFamily,
    pub runtime_mode: RuntimeMode,
    pub ownership_mode: RuntimeOwnershipMode,
    pub trainer_backend: ExternalTrainerBackend,
    pub status: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    #[serde(default)]
    pub dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub replay_trace_ids: Vec<String>,
    #[serde(default)]
    pub required_roles: Vec<RoleKind>,
    pub target_global_batch_size: u32,
    pub target_micro_batch_size: u32,
    pub gradient_accumulation_steps: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_samples: Option<u64>,
    pub created_at: String,
    pub updated_at: String,
}
