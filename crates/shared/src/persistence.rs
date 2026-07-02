use serde::{Deserialize, Serialize};

use crate::data::{
    DataArtifactKind, DataCursorKind, DataLeaseState, DataRequeueReason, DataRetentionPolicyKind,
    DatasetShardState, ReplayDedupScope, ReplayIntegrityStatus, ReplayTraceState,
};
use crate::domain::{
    ArtifactChunkManifest, ArtifactManifest, ArtifactTier, CheckpointRestoreCompatibility,
    OptimizerStateShard, ParallelismLayout,
};
use crate::failover::{RecoveryFailureKind, RecoveryRoleState, StaleWorkAction};
use crate::rollout::RolloutRoutingProvenance;
use crate::runtime::{
    ExecutionIslandClass, RoleKind, TransportCapabilityTier, WorkClaimMode, WorkloadKind,
};
use crate::status::{
    ArtifactTransferSessionStatus, CheckpointRestoreStatus, RetentionPolicyStatus,
    RolloutEngineMemoryRegionStatus,
};
use crate::{
    ProviderCompatibilityClass, RolloutDeterminismMode, RolloutWeightRefitMethod,
};
use crate::verification::{GateStatus, ReleaseStage, VerificationRunnerKind};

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
    pub determinism_mode: RolloutDeterminismMode,
    pub paused_request_count: u32,
    pub resumed_request_count: u32,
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
    pub segment_id: String,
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
    pub host_backed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_record_path: Option<String>,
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

pub fn canonical_schema_manifest() -> SchemaManifest {
    SchemaManifest {
        schema_version: 7,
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
