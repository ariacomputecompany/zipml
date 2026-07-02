use serde::{Deserialize, Serialize};

use crate::architecture::{ExternalTrainerBackend, RuntimeFamily, RuntimeOwnershipMode};
use crate::data::{
    CorpusSourceKind, CorpusTransformKind, CurriculumStrategy, DataArtifactKind, DataCursorKind,
    DataLeaseState, DataRequeueReason, DataRetentionPolicyKind, DatasetShardState,
    HardNegativeViolationKind, ReplayDedupScope, ReplayIntegrityStatus, ReplayTraceState,
    TeacherInferenceMode, TrajectoryQualityLabel,
};
use crate::domain::{
    ArtifactChunkManifest, ArtifactManifest, ArtifactTier, CheckpointRestoreCompatibility,
    OptimizerStateShard, ParallelismLayout,
};
use crate::failover::{RecoveryFailureKind, RecoveryRoleState, StaleWorkAction};
use crate::rollout::RolloutRoutingProvenance;
use crate::runtime::{
    ExecutionIslandClass, RoleKind, RuntimeMode, TransportCapabilityTier, WorkClaimMode,
    WorkloadKind,
};
use crate::security::{
    ArtifactPublicationProvenanceRecord, DatasetProvenanceRecord, DestructiveActionPolicyRecord,
    SandboxPolicyRecord, SecretHandlingPolicyRecord, TeacherModelRunProvenanceRecord,
};
use crate::status::{
    ArtifactTransferSessionStatus, CheckpointRestoreStatus, RetentionPolicyStatus,
    RolloutEngineMemoryRegionStatus,
};
use crate::verification::{
    GateStatus, ReleaseStage, VerificationMetricSnapshot, VerificationProviderShape,
    VerificationRunnerKind,
};
use crate::{ProviderCompatibilityClass, RolloutDeterminismMode, RolloutWeightRefitMethod};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PersistenceEntityKind {
    Network,
    Device,
    ModelVersion,
    AdapterVersion,
    DatasetShard,
    DatasetShardManifest,
    DatasetShardLease,
    DatasetProgressCursor,
    DatasetCacheEntry,
    CorpusSource,
    TeacherOrchestrationRun,
    NormalizedTrajectory,
    DatasetLineageRecord,
    HardNegativeRecord,
    CounterexamplePair,
    CurriculumSnapshot,
    CurriculumStage,
    DatasetVersionSnapshot,
    ReplayTrace,
    ReplayTraceIngestion,
    ReplayTraceIndex,
    ReplayCacheEntry,
    ReplayDedupRecord,
    RolloutEngineStatus,
    EnvironmentContract,
    EnvironmentWorker,
    ObservationActionBinding,
    SimulationTelemetry,
    DataRetentionPolicy,
    TrainingJob,
    WorkSession,
    WorkAssignment,
    WorkLease,
    RoleGroupMember,
    StateTransfer,
    Checkpoint,
    CheckpointPublication,
    RewardModelVersion,
    MergedExportVersion,
    OptimizerStateShard,
    ArtifactManifest,
    ArtifactChunk,
    ArtifactTierLocation,
    ArtifactTransferSession,
    ArtifactLineage,
    RestoreOperation,
    RetentionPolicy,
    ArtifactCleanup,
    SchedulerEvent,
    RecoveryEvent,
    VerificationRun,
    ReleaseGateReport,
    WorkerTrust,
    TeacherModelRunProvenance,
    DatasetProvenance,
    ArtifactPublicationProvenance,
    SecretHandlingPolicy,
    SandboxPolicy,
    DestructiveActionPolicy,
    ArtifactAccessPolicy,
    PolicyPublicationAuthorization,
    PeerConnectivityPolicy,
    RolePermissionPolicy,
    SensitiveActionAuditEvent,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ColumnType {
    Text,
    Integer,
    BigInt,
    Boolean,
    Json,
    BlobRef,
    Timestamp,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ColumnSchema {
    pub name: String,
    pub column_type: ColumnType,
    pub nullable: bool,
    #[serde(default)]
    pub primary_key: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TableSchema {
    pub table_name: String,
    pub entity_kind: PersistenceEntityKind,
    #[serde(default)]
    pub columns: Vec<ColumnSchema>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchemaManifest {
    pub schema_version: u32,
    #[serde(default)]
    pub tables: Vec<TableSchema>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NetworkRecord {
    pub network_id: String,
    pub owner_user_id: String,
    pub name: String,
    pub status: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceRecord {
    pub device_id: String,
    pub network_id: String,
    pub peer_id: String,
    pub status: String,
    pub last_seen_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelVersionRecord {
    pub model_version_id: String,
    pub model_family: String,
    pub base_model: String,
    pub revision: String,
    pub tokenizer_revision: String,
    pub parameter_count: u64,
    pub precision: String,
    pub sequence_length: u32,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AdapterVersionRecord {
    pub adapter_version_id: String,
    pub model_version_id: String,
    pub adapter_kind: String,
    pub rank: u32,
    pub alpha: u32,
    pub parameter_count: u64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RewardModelVersionRecord {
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
pub struct MergedExportVersionRecord {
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
pub struct DatasetShardRecord {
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
pub struct DatasetShardManifestRecord {
    pub manifest_id: String,
    pub dataset_shard_id: String,
    pub dataset_id: String,
    pub workload_kind: WorkloadKind,
    pub split: String,
    pub format: String,
    pub manifest_version: u32,
    pub sample_count: u64,
    pub size_bytes: u64,
    pub sample_offset_start: u64,
    pub sample_offset_end: u64,
    pub content_hash: String,
    pub ordering_fingerprint: String,
    pub schema_digest: String,
    pub storage_uri: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetShardLeaseRecord {
    pub lease_id: String,
    pub dataset_shard_id: String,
    pub job_id: String,
    pub session_id: String,
    pub assignment_id: String,
    pub owner_device_id: String,
    pub owner_role: RoleKind,
    pub state: DataLeaseState,
    pub lease_epoch: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cursor_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requeue_reason: Option<DataRequeueReason>,
    pub requeue_count: u32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetProgressCursorRecord {
    pub cursor_id: String,
    pub dataset_shard_id: String,
    pub job_id: String,
    pub session_id: String,
    pub assignment_id: String,
    pub owner_device_id: String,
    pub state: DatasetShardState,
    pub cursor_kind: DataCursorKind,
    pub next_sample_offset: u64,
    pub consumed_samples: u64,
    pub consumed_bytes: u64,
    pub completed_epochs: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_sample_key: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetCacheEntryRecord {
    pub cache_entry_id: String,
    pub dataset_shard_id: String,
    pub device_id: String,
    pub network_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    pub bytes_cached: u64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CorpusSourceRecord {
    pub source_id: String,
    pub dataset_id: String,
    pub source_kind: CorpusSourceKind,
    pub source_uri: String,
    pub source_revision: String,
    pub content_hash: String,
    pub license_label: String,
    pub attribution: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TeacherOrchestrationRunRecord {
    pub teacher_run_id: String,
    pub dataset_id: String,
    pub source_id: String,
    pub teacher_model_version_id: String,
    pub inference_mode: TeacherInferenceMode,
    pub prompt_contract_id: String,
    pub decoding_profile: String,
    pub sample_count: u64,
    pub token_count: u64,
    pub trace_uri: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NormalizedTrajectoryRecord {
    pub trajectory_id: String,
    pub dataset_id: String,
    pub source_id: String,
    pub source_kind: CorpusSourceKind,
    pub quality_label: TrajectoryQualityLabel,
    pub task_category: String,
    pub language: String,
    pub turn_count: u32,
    pub tool_call_count: u32,
    pub token_count: u64,
    pub difficulty_score: u32,
    pub failure_tags: Vec<String>,
    pub lineage_id: String,
    pub content_hash: String,
    pub storage_uri: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetLineageRecordRow {
    pub lineage_id: String,
    pub dataset_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_shard_id: Option<String>,
    pub source_id: String,
    pub source_kind: CorpusSourceKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub teacher_run_id: Option<String>,
    pub transform_kind: CorpusTransformKind,
    pub transform_fingerprint: String,
    pub content_hash: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HardNegativeRecordRow {
    pub hard_negative_id: String,
    pub dataset_id: String,
    pub anchor_trajectory_id: String,
    pub negative_trajectory_id: String,
    pub violation_kind: HardNegativeViolationKind,
    pub mining_strategy: String,
    pub score_margin: i32,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CounterexamplePairRecord {
    pub counterexample_id: String,
    pub dataset_id: String,
    pub positive_trajectory_id: String,
    pub negative_trajectory_id: String,
    pub counterexample_kind: crate::data::CounterexampleKind,
    pub score_margin: i32,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CurriculumSnapshotRecord {
    pub curriculum_id: String,
    pub workload_kind: WorkloadKind,
    pub strategy: CurriculumStrategy,
    pub source_dataset_ids: Vec<String>,
    pub seed: u64,
    pub stage_count: u32,
    pub materialized_sample_count: u64,
    pub hard_negative_count: u64,
    pub content_hash: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CurriculumStageRecord {
    pub stage_id: String,
    pub curriculum_id: String,
    pub stage_index: u32,
    pub dataset_id: String,
    pub minimum_difficulty: u32,
    pub maximum_difficulty: u32,
    pub sample_budget: u64,
    pub hard_negative_ratio_bps: u32,
    pub trajectory_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetVersionSnapshotRecord {
    pub dataset_version_id: String,
    pub dataset_id: String,
    pub workload_kind: WorkloadKind,
    pub source_ids: Vec<String>,
    pub teacher_run_ids: Vec<String>,
    pub trajectory_ids: Vec<String>,
    pub hard_negative_ids: Vec<String>,
    pub counterexample_ids: Vec<String>,
    pub sample_count: u64,
    pub token_count: u64,
    pub content_hash: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayTraceRecord {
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
    pub determinism_mode: String,
    pub max_logprob_drift_micros: u64,
    pub parity_mitigation: String,
    #[serde(default)]
    pub routing_provenance: RolloutRoutingProvenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_artifact_id: Option<String>,
    pub sample_count: u64,
    pub token_count: u64,
    pub storage_uri: String,
    pub content_hash: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayTraceIngestionRecord {
    pub ingestion_id: String,
    pub replay_trace_id: String,
    pub job_id: String,
    pub state: ReplayTraceState,
    pub integrity_status: ReplayIntegrityStatus,
    pub sample_count: u64,
    pub token_count: u64,
    pub actor_model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model_version_id: Option<String>,
    pub content_hash: String,
    pub storage_uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indexed_at: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayTraceIndexRecord {
    pub index_id: String,
    pub replay_trace_id: String,
    pub job_id: String,
    pub state: ReplayTraceState,
    pub integrity_status: ReplayIntegrityStatus,
    pub actor_model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model_version_id: Option<String>,
    pub sample_count: u64,
    pub token_count: u64,
    pub content_hash: String,
    pub dedup_key: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayCacheEntryRecord {
    pub cache_entry_id: String,
    pub replay_trace_id: String,
    pub device_id: String,
    pub network_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    pub bytes_cached: u64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedRolloutEngineStatusRecord {
    pub engine_id: String,
    pub device_id: String,
    pub job_id: String,
    pub session_id: String,
    pub network_id: String,
    pub group_id: String,
    pub execution_island_id: String,
    pub model_version_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub ring_position: u32,
    pub assigned_capacity_units: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_contract_hash: Option<String>,
    pub compatibility_class: ProviderCompatibilityClass,
    pub fast_path_eligible: bool,
    pub island_class: ExecutionIslandClass,
    pub transport_tier: TransportCapabilityTier,
    pub backend: String,
    pub backend_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_weight_version_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_tokenizer_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_routing_artifact_id: Option<String>,
    pub determinism_mode: RolloutDeterminismMode,
    pub paused_request_count: u32,
    pub resumed_request_count: u32,
    pub active_batch_count: u32,
    pub pending_prompt_count: u32,
    pub draining: bool,
    pub refit_in_progress: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refit_method: Option<RolloutWeightRefitMethod>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refit_propagation_lag_ms: Option<u64>,
    #[serde(default)]
    pub memory_regions: Vec<RolloutEngineMemoryRegionStatus>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedEnvironmentContractRecord {
    pub environment_contract_id: String,
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub environment_id: String,
    pub implementation: String,
    pub worker_mode: String,
    pub transport_mode: String,
    pub vector_slot_count: u32,
    pub max_concurrent_episodes: u32,
    pub episode_horizon: u32,
    pub step_timeout_ms: u64,
    pub reset_timeout_ms: u64,
    pub heartbeat_timeout_ms: u64,
    pub trace_commit_policy: String,
    pub supports_deterministic_replay: bool,
    pub reward_integration_required: bool,
    pub verifier_integration_required: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedEnvironmentWorkerRecord {
    pub environment_worker_id: String,
    pub environment_contract_id: String,
    pub job_id: String,
    pub device_id: String,
    pub role: RoleKind,
    pub worker_mode: String,
    pub status: String,
    pub vector_slot_count: u32,
    pub active_episode_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_policy_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_reset_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_failure_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub last_heartbeat_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedObservationActionTraceRecord {
    pub binding_id: String,
    pub replay_trace_id: String,
    pub session_id: String,
    pub segment_id: String,
    pub environment_contract_id: String,
    pub environment_worker_id: String,
    pub vector_slot: u32,
    pub episode_id: String,
    pub transition_index: u64,
    pub policy_version_id: String,
    pub observation_ref: String,
    pub action_ref: String,
    pub next_observation_ref: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_micros: Option<i64>,
    pub done: bool,
    pub truncated: bool,
    pub binding_state: String,
    pub observed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PersistedSimulationTelemetryRecord {
    pub telemetry_id: String,
    pub environment_contract_id: String,
    pub job_id: String,
    pub session_id: String,
    pub worker_mode: String,
    pub online_worker_count: u32,
    pub vector_slot_count: u32,
    pub active_episode_count: u32,
    pub completed_episode_count: u64,
    pub resets_started: u64,
    pub resets_completed: u64,
    pub transitions_emitted: u64,
    pub observations_emitted: u64,
    pub actions_applied: u64,
    pub transitions_per_second: f64,
    pub observations_per_second: f64,
    pub actions_per_second: f64,
    pub p95_step_latency_ms: u64,
    pub p95_reset_latency_ms: u64,
    pub crash_count: u32,
    pub resumed_episode_count: u32,
    pub backpressure_ratio: f64,
    pub captured_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayDedupRecordRow {
    pub dedup_id: String,
    pub replay_trace_id: String,
    pub scope: ReplayDedupScope,
    pub dedup_key: String,
    pub canonical_replay_trace_id: String,
    pub status: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DataRetentionPolicyRecord {
    pub retention_id: String,
    pub artifact_kind: DataArtifactKind,
    pub artifact_id: String,
    pub policy_kind: DataRetentionPolicyKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retain_until: Option<String>,
    pub protect_from_cleanup: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainingJobRecord {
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedWorkSessionRecord {
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub model_version_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub state_owner_device_id: String,
    pub state_transfer_policy: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkAssignmentRecord {
    pub assignment_id: String,
    pub job_id: String,
    pub session_id: String,
    pub network_id: String,
    pub device_id: String,
    pub segment_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub claim_mode: WorkClaimMode,
    pub status: String,
    pub created_at: String,
    pub assigned_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkLeaseRecord {
    pub lease_id: String,
    pub job_id: String,
    pub session_id: String,
    pub assignment_id: String,
    pub segment_id: String,
    pub network_id: String,
    pub device_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_worker_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoleGroupMemberRecord {
    pub group_id: String,
    pub device_id: String,
    pub job_id: String,
    pub session_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub ring_position: u32,
    pub assigned_capacity_units: u32,
    pub execution_provider: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedStateTransferRecord {
    pub transfer_id: String,
    pub session_id: String,
    pub job_id: String,
    pub segment_id: String,
    pub role_group_id: String,
    pub source_device_id: String,
    pub target_device_id: String,
    pub transfer_kind: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_transferred: Option<u64>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedCheckpointRecord {
    pub checkpoint_id: String,
    pub job_id: String,
    pub session_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    pub size_bytes: u64,
    pub content_hash: String,
    pub storage_uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_manifest_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub storage_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksum_algorithm: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallelism_layout: Option<ParallelismLayout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restore_compatibility: Option<CheckpointRestoreCompatibility>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointPublicationRecord {
    pub publication_id: String,
    pub checkpoint_id: String,
    pub device_id: String,
    pub network_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publication_uri: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publication_tier: Option<String>,
    pub created_at: String,
}

pub type OptimizerStateShardRecord = OptimizerStateShard;

pub type ArtifactManifestRecord = ArtifactManifest;

pub type ArtifactChunkRecord = ArtifactChunkManifest;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactTierLocationRecord {
    pub tier_location_id: String,
    pub manifest_id: String,
    pub tier: ArtifactTier,
    pub storage_uri: String,
    pub content_hash: String,
    pub size_bytes: u64,
    pub available: bool,
    pub updated_at: String,
}

pub type ArtifactTransferSessionRecord = ArtifactTransferSessionStatus;

pub type RestoreOperationRecord = CheckpointRestoreStatus;

pub type RetentionPolicyRecord = RetentionPolicyStatus;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactLineageRecord {
    pub lineage_id: String,
    pub artifact_id: String,
    pub artifact_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_artifact_id: Option<String>,
    pub source_job_id: String,
    pub source_kind: String,
    pub content_hash: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactCleanupRecord {
    pub cleanup_run_id: String,
    pub scope: String,
    pub status: String,
    pub candidate_count: u32,
    pub deleted_count: u32,
    pub reclaimed_bytes: u64,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerEventRecord {
    pub event_id: i64,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub event_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryEventRecord {
    pub event_id: i64,
    pub network_id: String,
    pub job_id: String,
    pub session_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub role_state: RecoveryRoleState,
    pub failure_kind: RecoveryFailureKind,
    pub event_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stale_work_action: Option<StaleWorkAction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_attempt: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooldown_until: Option<String>,
    pub observed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationRunRecord {
    pub run_id: String,
    pub scenario_id: String,
    pub workload_kind: WorkloadKind,
    pub runner_kind: VerificationRunnerKind,
    pub status: GateStatus,
    pub deterministic_seed: u64,
    pub provider_shape: VerificationProviderShape,
    pub host_backed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_record_path: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "crate::verification::verification_metrics_are_empty"
    )]
    pub metrics: VerificationMetricSnapshot,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseGateReportRecord {
    pub report_id: String,
    pub release_stage: ReleaseStage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workload_kind: Option<WorkloadKind>,
    pub status: GateStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocking_gate: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_run_id: Option<String>,
    pub created_at: String,
}

pub type PersistedTeacherModelRunProvenanceRecord = TeacherModelRunProvenanceRecord;
pub type PersistedDatasetProvenanceRecord = DatasetProvenanceRecord;
pub type PersistedArtifactPublicationProvenanceRecord = ArtifactPublicationProvenanceRecord;
pub type PersistedSecretHandlingPolicyRecord = SecretHandlingPolicyRecord;
pub type PersistedSandboxPolicyRecord = SandboxPolicyRecord;
pub type PersistedDestructiveActionPolicyRecord = DestructiveActionPolicyRecord;

pub fn canonical_schema_manifest() -> SchemaManifest {
    SchemaManifest {
        schema_version: 10,
        tables: vec![
            table(
                "networks",
                PersistenceEntityKind::Network,
                vec![
                    pk("network_id"),
                    text("owner_user_id"),
                    text("status"),
                    ts("created_at"),
                ],
            ),
            table(
                "devices",
                PersistenceEntityKind::Device,
                vec![
                    pk("device_id"),
                    text("network_id"),
                    text("peer_id"),
                    ts("last_seen_at"),
                ],
            ),
            table(
                "model_versions",
                PersistenceEntityKind::ModelVersion,
                vec![
                    pk("model_version_id"),
                    text("model_family"),
                    text("revision"),
                    ts("created_at"),
                ],
            ),
            table(
                "adapter_versions",
                PersistenceEntityKind::AdapterVersion,
                vec![
                    pk("adapter_version_id"),
                    text("model_version_id"),
                    text("adapter_kind"),
                    ts("created_at"),
                ],
            ),
            table(
                "reward_model_versions",
                PersistenceEntityKind::RewardModelVersion,
                vec![
                    pk("reward_model_version_id"),
                    text("model_version_id"),
                    text("reward_head_revision"),
                    ts("created_at"),
                ],
            ),
            table(
                "merged_export_versions",
                PersistenceEntityKind::MergedExportVersion,
                vec![
                    pk("merged_export_version_id"),
                    text("model_version_id"),
                    text("adapter_version_id"),
                    blob("storage_uri"),
                    ts("created_at"),
                ],
            ),
            table(
                "dataset_shards",
                PersistenceEntityKind::DatasetShard,
                vec![
                    pk("dataset_shard_id"),
                    text("dataset_id"),
                    text("content_hash"),
                    ts("created_at"),
                ],
            ),
            table(
                "dataset_shard_manifests",
                PersistenceEntityKind::DatasetShardManifest,
                vec![
                    pk("manifest_id"),
                    text("dataset_shard_id"),
                    text("workload_kind"),
                    text("content_hash"),
                    ts("created_at"),
                ],
            ),
            table(
                "dataset_shard_leases",
                PersistenceEntityKind::DatasetShardLease,
                vec![
                    pk("lease_id"),
                    text("dataset_shard_id"),
                    text("owner_device_id"),
                    text("state"),
                    ts("updated_at"),
                ],
            ),
            table(
                "dataset_progress_cursors",
                PersistenceEntityKind::DatasetProgressCursor,
                vec![
                    pk("cursor_id"),
                    text("dataset_shard_id"),
                    text("owner_device_id"),
                    bigint("consumed_samples"),
                    ts("updated_at"),
                ],
            ),
            table(
                "dataset_cache_entries",
                PersistenceEntityKind::DatasetCacheEntry,
                vec![
                    pk("cache_entry_id"),
                    text("dataset_shard_id"),
                    text("device_id"),
                    ts("updated_at"),
                ],
            ),
            table(
                "corpus_sources",
                PersistenceEntityKind::CorpusSource,
                vec![
                    pk("source_id"),
                    text("dataset_id"),
                    text("source_kind"),
                    text("content_hash"),
                    ts("created_at"),
                ],
            ),
            table(
                "teacher_orchestration_runs",
                PersistenceEntityKind::TeacherOrchestrationRun,
                vec![
                    pk("teacher_run_id"),
                    text("dataset_id"),
                    text("source_id"),
                    text("teacher_model_version_id"),
                    ts("created_at"),
                ],
            ),
            table(
                "normalized_trajectories",
                PersistenceEntityKind::NormalizedTrajectory,
                vec![
                    pk("trajectory_id"),
                    text("dataset_id"),
                    text("source_id"),
                    text("quality_label"),
                    json_col("failure_tags"),
                    ts("created_at"),
                ],
            ),
            table(
                "dataset_lineage_records",
                PersistenceEntityKind::DatasetLineageRecord,
                vec![
                    pk("lineage_id"),
                    text("dataset_id"),
                    text("source_id"),
                    text("transform_kind"),
                    text("content_hash"),
                    ts("created_at"),
                ],
            ),
            table(
                "hard_negative_records",
                PersistenceEntityKind::HardNegativeRecord,
                vec![
                    pk("hard_negative_id"),
                    text("dataset_id"),
                    text("anchor_trajectory_id"),
                    text("negative_trajectory_id"),
                    text("violation_kind"),
                    ts("created_at"),
                ],
            ),
            table(
                "counterexample_pairs",
                PersistenceEntityKind::CounterexamplePair,
                vec![
                    pk("counterexample_id"),
                    text("dataset_id"),
                    text("positive_trajectory_id"),
                    text("negative_trajectory_id"),
                    text("counterexample_kind"),
                    ts("created_at"),
                ],
            ),
            table(
                "curriculum_snapshots",
                PersistenceEntityKind::CurriculumSnapshot,
                vec![
                    pk("curriculum_id"),
                    text("workload_kind"),
                    text("strategy"),
                    bigint("seed"),
                    ts("created_at"),
                ],
            ),
            table(
                "curriculum_stages",
                PersistenceEntityKind::CurriculumStage,
                vec![
                    pk("stage_id"),
                    text("curriculum_id"),
                    text("dataset_id"),
                    json_col("trajectory_ids"),
                    bigint("sample_budget"),
                ],
            ),
            table(
                "dataset_version_snapshots",
                PersistenceEntityKind::DatasetVersionSnapshot,
                vec![
                    pk("dataset_version_id"),
                    text("dataset_id"),
                    text("workload_kind"),
                    json_col("trajectory_ids"),
                    text("content_hash"),
                    ts("created_at"),
                ],
            ),
            table(
                "replay_traces",
                PersistenceEntityKind::ReplayTrace,
                vec![
                    pk("replay_trace_id"),
                    text("job_id"),
                    text("content_hash"),
                    text("rollout_engine_id"),
                    text("precision_recipe"),
                    json_col("routing_provenance"),
                    ts("created_at"),
                ],
            ),
            table(
                "replay_trace_ingestions",
                PersistenceEntityKind::ReplayTraceIngestion,
                vec![
                    pk("ingestion_id"),
                    text("replay_trace_id"),
                    text("integrity_status"),
                    text("content_hash"),
                    ts("updated_at"),
                ],
            ),
            table(
                "replay_trace_indexes",
                PersistenceEntityKind::ReplayTraceIndex,
                vec![
                    pk("index_id"),
                    text("replay_trace_id"),
                    text("actor_model_version_id"),
                    text("dedup_key"),
                    ts("created_at"),
                ],
            ),
            table(
                "replay_cache_entries",
                PersistenceEntityKind::ReplayCacheEntry,
                vec![
                    pk("cache_entry_id"),
                    text("replay_trace_id"),
                    text("device_id"),
                    ts("updated_at"),
                ],
            ),
            table(
                "replay_dedup_records",
                PersistenceEntityKind::ReplayDedupRecord,
                vec![
                    pk("dedup_id"),
                    text("replay_trace_id"),
                    text("dedup_key"),
                    text("status"),
                    ts("created_at"),
                ],
            ),
            table(
                "rollout_engine_status_snapshots",
                PersistenceEntityKind::RolloutEngineStatus,
                vec![
                    pk("engine_id"),
                    text("device_id"),
                    text("job_id"),
                    text("session_id"),
                    text("group_id"),
                    text("backend"),
                    ts("updated_at"),
                ],
            ),
            table(
                "environment_contracts",
                PersistenceEntityKind::EnvironmentContract,
                vec![
                    pk("environment_contract_id"),
                    text("job_id"),
                    text("worker_mode"),
                    integer("vector_slot_count"),
                    ts("created_at"),
                ],
            ),
            table(
                "environment_workers",
                PersistenceEntityKind::EnvironmentWorker,
                vec![
                    pk("environment_worker_id"),
                    text("environment_contract_id"),
                    text("device_id"),
                    text("status"),
                    ts("last_heartbeat_at"),
                ],
            ),
            table(
                "observation_action_bindings",
                PersistenceEntityKind::ObservationActionBinding,
                vec![
                    pk("binding_id"),
                    text("replay_trace_id"),
                    text("environment_worker_id"),
                    bigint("transition_index"),
                    ts("observed_at"),
                ],
            ),
            table(
                "simulation_telemetry",
                PersistenceEntityKind::SimulationTelemetry,
                vec![
                    pk("telemetry_id"),
                    text("environment_contract_id"),
                    integer("online_worker_count"),
                    json_col("transitions_per_second"),
                    ts("captured_at"),
                ],
            ),
            table(
                "data_retention_policies",
                PersistenceEntityKind::DataRetentionPolicy,
                vec![
                    pk("retention_id"),
                    text("artifact_kind"),
                    text("artifact_id"),
                    text("policy_kind"),
                    ts("updated_at"),
                ],
            ),
            table(
                "training_jobs",
                PersistenceEntityKind::TrainingJob,
                vec![
                    pk("job_id"),
                    text("network_id"),
                    text("model_version_id"),
                    ts("updated_at"),
                ],
            ),
            table(
                "work_sessions",
                PersistenceEntityKind::WorkSession,
                vec![
                    pk("session_id"),
                    text("job_id"),
                    text("network_id"),
                    text("state_owner_device_id"),
                    ts("updated_at"),
                ],
            ),
            table(
                "work_assignments",
                PersistenceEntityKind::WorkAssignment,
                vec![
                    pk("assignment_id"),
                    text("job_id"),
                    text("session_id"),
                    text("segment_id"),
                    ts("assigned_at"),
                ],
            ),
            table(
                "work_leases",
                PersistenceEntityKind::WorkLease,
                vec![
                    pk("lease_id"),
                    text("job_id"),
                    text("session_id"),
                    text("device_id"),
                    ts("updated_at"),
                ],
            ),
            table(
                "role_group_members",
                PersistenceEntityKind::RoleGroupMember,
                vec![
                    text("group_id"),
                    text("device_id"),
                    text("job_id"),
                    text("session_id"),
                    text("execution_provider"),
                ],
            ),
            table(
                "state_transfers",
                PersistenceEntityKind::StateTransfer,
                vec![
                    pk("transfer_id"),
                    text("session_id"),
                    text("job_id"),
                    text("segment_id"),
                    ts("updated_at"),
                ],
            ),
            table(
                "checkpoints",
                PersistenceEntityKind::Checkpoint,
                vec![
                    pk("checkpoint_id"),
                    text("job_id"),
                    text("session_id"),
                    text("model_version_id"),
                    json_col("parallelism_layout"),
                    ts("created_at"),
                ],
            ),
            table(
                "checkpoint_publications",
                PersistenceEntityKind::CheckpointPublication,
                vec![
                    pk("publication_id"),
                    text("checkpoint_id"),
                    text("device_id"),
                    ts("created_at"),
                ],
            ),
            table(
                "optimizer_state_shards",
                PersistenceEntityKind::OptimizerStateShard,
                vec![
                    pk("optimizer_state_shard_id"),
                    text("checkpoint_id"),
                    text("role_group_id"),
                    integer("shard_index"),
                    integer("shard_count"),
                    blob("storage_uri"),
                    ts("created_at"),
                ],
            ),
            table(
                "artifact_manifests",
                PersistenceEntityKind::ArtifactManifest,
                vec![
                    pk("manifest_id"),
                    text("artifact_id"),
                    text("artifact_kind"),
                    text("artifact_format"),
                    text("job_id"),
                    text("model_version_id"),
                    json_col("parallelism_layout"),
                    bigint("size_bytes"),
                    bigint("chunk_size_bytes"),
                    text("checksum_value"),
                    ts("created_at"),
                ],
            ),
            table(
                "artifact_chunks",
                PersistenceEntityKind::ArtifactChunk,
                vec![
                    pk("chunk_id"),
                    text("manifest_id"),
                    integer("chunk_index"),
                    bigint("byte_offset"),
                    bigint("size_bytes"),
                    text("checksum_value"),
                ],
            ),
            table(
                "artifact_tier_locations",
                PersistenceEntityKind::ArtifactTierLocation,
                vec![
                    pk("tier_location_id"),
                    text("manifest_id"),
                    text("tier"),
                    blob("storage_uri"),
                    text("content_hash"),
                    bigint("size_bytes"),
                    bool_col("available"),
                    ts("updated_at"),
                ],
            ),
            table(
                "artifact_transfer_sessions",
                PersistenceEntityKind::ArtifactTransferSession,
                vec![
                    pk("transfer_session_id"),
                    text("manifest_id"),
                    text("direction"),
                    text("status"),
                    bigint("bytes_total"),
                    bigint("bytes_transferred"),
                    integer("next_chunk_index"),
                    bool_col("resumable"),
                    ts("updated_at"),
                ],
            ),
            table(
                "artifact_lineage",
                PersistenceEntityKind::ArtifactLineage,
                vec![
                    pk("lineage_id"),
                    text("artifact_id"),
                    text("artifact_kind"),
                    ts("created_at"),
                ],
            ),
            table(
                "restore_operations",
                PersistenceEntityKind::RestoreOperation,
                vec![
                    pk("restore_operation_id"),
                    text("checkpoint_id"),
                    text("manifest_id"),
                    text("target_device_id"),
                    text("target_role"),
                    text("status"),
                    text("source_tier"),
                    bigint("bytes_total"),
                    bigint("bytes_restored"),
                    integer("verified_chunk_count"),
                    ts("started_at"),
                ],
            ),
            table(
                "retention_policies",
                PersistenceEntityKind::RetentionPolicy,
                vec![
                    pk("policy_id"),
                    text("artifact_id"),
                    text("retention_class"),
                    ts("delete_after"),
                    bool_col("pinned"),
                    ts("updated_at"),
                ],
            ),
            table(
                "artifact_cleanup_runs",
                PersistenceEntityKind::ArtifactCleanup,
                vec![
                    pk("cleanup_run_id"),
                    text("scope"),
                    text("status"),
                    integer("candidate_count"),
                    integer("deleted_count"),
                    bigint("reclaimed_bytes"),
                    ts("started_at"),
                ],
            ),
            table(
                "scheduler_events",
                PersistenceEntityKind::SchedulerEvent,
                vec![
                    integer_pk("event_id"),
                    text("network_id"),
                    text("event_kind"),
                    ts("created_at"),
                ],
            ),
            table(
                "recovery_events",
                PersistenceEntityKind::RecoveryEvent,
                vec![
                    integer_pk("event_id"),
                    text("network_id"),
                    text("job_id"),
                    text("session_id"),
                    text("role_state"),
                    text("failure_kind"),
                    text("event_kind"),
                    ts("observed_at"),
                ],
            ),
            table(
                "verification_runs",
                PersistenceEntityKind::VerificationRun,
                vec![
                    pk("run_id"),
                    text("scenario_id"),
                    text("workload_kind"),
                    text("runner_kind"),
                    text("status"),
                    text("deterministic_seed"),
                    text("host_backed"),
                    ts("started_at"),
                ],
            ),
            table(
                "release_gate_reports",
                PersistenceEntityKind::ReleaseGateReport,
                vec![
                    pk("report_id"),
                    text("release_stage"),
                    text("status"),
                    ts("created_at"),
                ],
            ),
            table(
                "worker_trust_profiles",
                PersistenceEntityKind::WorkerTrust,
                vec![
                    pk("device_id"),
                    text("network_id"),
                    text("trust_tier"),
                    text("attestation_mode"),
                    ts("verified_at"),
                ],
            ),
            table(
                "teacher_model_run_provenance",
                PersistenceEntityKind::TeacherModelRunProvenance,
                vec![
                    pk("teacher_run_id"),
                    text("network_id"),
                    text("job_id"),
                    text("provider"),
                    ts("generated_at"),
                ],
            ),
            table(
                "dataset_provenance_records",
                PersistenceEntityKind::DatasetProvenance,
                vec![
                    pk("provenance_id"),
                    text("dataset_shard_id"),
                    text("source_kind"),
                    text("content_hash"),
                    ts("imported_at"),
                ],
            ),
            table(
                "artifact_publication_provenance",
                PersistenceEntityKind::ArtifactPublicationProvenance,
                vec![
                    pk("provenance_id"),
                    text("resource_kind"),
                    text("resource_id"),
                    text("publication_channel"),
                    ts("published_at"),
                ],
            ),
            table(
                "secret_handling_policies",
                PersistenceEntityKind::SecretHandlingPolicy,
                vec![
                    pk("policy_id"),
                    text("network_id"),
                    text("scope"),
                    text("backend"),
                    ts("updated_at"),
                ],
            ),
            table(
                "sandbox_policies",
                PersistenceEntityKind::SandboxPolicy,
                vec![
                    pk("policy_id"),
                    text("network_id"),
                    text("workload_kind"),
                    text("filesystem_mode"),
                    text("network_mode"),
                    ts("updated_at"),
                ],
            ),
            table(
                "destructive_action_policies",
                PersistenceEntityKind::DestructiveActionPolicy,
                vec![
                    pk("policy_id"),
                    text("network_id"),
                    text("action_kind"),
                    text("approval_mode"),
                    ts("updated_at"),
                ],
            ),
            table(
                "artifact_access_policies",
                PersistenceEntityKind::ArtifactAccessPolicy,
                vec![
                    pk("policy_id"),
                    text("network_id"),
                    text("resource_kind"),
                    text("access_mode"),
                    ts("updated_at"),
                ],
            ),
            table(
                "policy_publication_authorizations",
                PersistenceEntityKind::PolicyPublicationAuthorization,
                vec![
                    pk("authorization_id"),
                    text("network_id"),
                    text("scope"),
                    text("policy_hash"),
                    ts("authorized_at"),
                ],
            ),
            table(
                "peer_connectivity_policies",
                PersistenceEntityKind::PeerConnectivityPolicy,
                vec![
                    pk("policy_id"),
                    text("network_id"),
                    text("source_device_id"),
                    text("target_device_id"),
                    ts("updated_at"),
                ],
            ),
            table(
                "role_permission_policies",
                PersistenceEntityKind::RolePermissionPolicy,
                vec![
                    pk("rule_id"),
                    text("network_id"),
                    text("role"),
                    text("required_trust_tier"),
                    ts("updated_at"),
                ],
            ),
            table(
                "sensitive_action_audit_events",
                PersistenceEntityKind::SensitiveActionAuditEvent,
                vec![
                    pk("audit_id"),
                    text("network_id"),
                    text("action"),
                    text("status"),
                    ts("occurred_at"),
                ],
            ),
        ],
    }
}

fn table(
    table_name: &str,
    entity_kind: PersistenceEntityKind,
    columns: Vec<ColumnSchema>,
) -> TableSchema {
    TableSchema {
        table_name: table_name.to_string(),
        entity_kind,
        columns,
    }
}

fn pk(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::Text,
        nullable: false,
        primary_key: true,
    }
}

fn integer_pk(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::Integer,
        nullable: false,
        primary_key: true,
    }
}

fn text(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::Text,
        nullable: false,
        primary_key: false,
    }
}

fn bigint(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::BigInt,
        nullable: false,
        primary_key: false,
    }
}

fn integer(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::Integer,
        nullable: false,
        primary_key: false,
    }
}

fn bool_col(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::Boolean,
        nullable: false,
        primary_key: false,
    }
}

fn blob(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::BlobRef,
        nullable: false,
        primary_key: false,
    }
}

fn json_col(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::Json,
        nullable: false,
        primary_key: false,
    }
}

fn ts(name: &str) -> ColumnSchema {
    ColumnSchema {
        name: name.to_string(),
        column_type: ColumnType::Timestamp,
        nullable: false,
        primary_key: false,
    }
}
