use serde::{Deserialize, Serialize};

use crate::domain::{
    ArtifactFormat, ArtifactKind, ArtifactTier, IntegrityAlgorithm, RestoreTargetKind,
    RetentionClass,
};
use crate::environment::{
    EnvironmentFailureKind, EnvironmentResetReason, EnvironmentResumeMode, EnvironmentWorkerMode,
};
use crate::failover::{RecoveryFailureKind, RecoveryRoleState, StaleWorkAction};
use crate::observability::{
    canonical_observability_manifest, CheckpointTelemetrySnapshot, JobTelemetrySnapshot,
    PlannerTelemetrySnapshot, ProviderTelemetrySnapshot, RecoveryTelemetrySnapshot,
    RoleTelemetrySnapshot, SchedulerTelemetrySnapshot, StructuredEvent, TransportTelemetrySnapshot,
};
use crate::provider::{BackendContractDescriptor, ProviderCompatibilityClass};
use crate::rollout::{RolloutDeterminismMode, RolloutMemoryRegion, RolloutWeightRefitMethod};
use crate::runtime::{
    ExecutionIslandClass, ExecutionPlan, RoleKind, TransportCapabilityTier, WorkloadKind,
};
use crate::transport::{
    TransportClassPolicy, TransportDataplaneStatus, TransportPathKind, TransportTrafficClass,
};
use crate::worker::{
    DrainDirective, NodeIdentity, SampleTransportStatus, WorkerLogChunk, WorkerProcessRecord,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StateTransferPolicy {
    CoLocated,
    CheckpointHandoff,
    LiveStateHandoff,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkSchedulerQueueState {
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queued_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leased_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_queued_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_ready_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_blocked_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_leased_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_active_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_work_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_depth: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkLeaseStatus {
    pub lease_id: String,
    pub job_id: String,
    pub session_id: String,
    pub segment_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acknowledged_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_owner_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_worker_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_total_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_ready_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_blocked_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_leased_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_active_items: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lease_work_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_renewed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkCheckpointStatus {
    pub checkpoint_id: String,
    pub source_device_id: String,
    pub source_segment_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    pub size_bytes: u64,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_manifest_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<ArtifactKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_format: Option<ArtifactFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub storage_tier: Option<ArtifactTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrity_algorithm: Option<IntegrityAlgorithm>,
    pub created_at: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactTransferDirection {
    Upload,
    Download,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactTransferSessionStatus {
    pub transfer_session_id: String,
    pub artifact_id: String,
    pub manifest_id: String,
    pub artifact_kind: ArtifactKind,
    pub direction: ArtifactTransferDirection,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_tier: Option<ArtifactTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_tier: Option<ArtifactTier>,
    pub bytes_total: u64,
    pub bytes_transferred: u64,
    pub next_chunk_index: u32,
    pub resumable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointRestoreStatus {
    pub restore_operation_id: String,
    pub checkpoint_id: String,
    pub manifest_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub target_device_id: String,
    pub target_role: RestoreTargetKind,
    pub status: String,
    pub source_tier: ArtifactTier,
    pub bytes_total: u64,
    pub bytes_restored: u64,
    pub verified_chunk_count: u32,
    pub require_integrity_verification: bool,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RetentionPolicyStatus {
    pub policy_id: String,
    pub artifact_id: String,
    pub retention_class: RetentionClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_hot_until: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_warm_until: Option<String>,
    pub delete_after: String,
    pub pinned: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactCleanupStatus {
    pub cleanup_run_id: String,
    pub scope: String,
    pub status: String,
    pub candidate_count: u32,
    pub deleted_count: u32,
    pub reclaimed_bytes: u64,
    pub dry_run: bool,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkReplicaStatus {
    pub device_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_created_at: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutEngineMemoryRegionStatus {
    pub region: RolloutMemoryRegion,
    pub resident: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_reserved: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutEngineStatus {
    pub engine_id: String,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkBatchEventStatus {
    pub event_id: i64,
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub device_id: String,
    pub segment_id: String,
    pub processed_items: u32,
    pub execution_time_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_worker_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deferred_work_items: Option<u32>,
    pub observed_at: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StateResidencyKind {
    LiveResident,
    CheckpointStore,
    TransferBundle,
    RemoteReference,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateResidencySliceStatus {
    pub residency_id: i64,
    pub workload_kind: WorkloadKind,
    pub role_group_id: String,
    pub replica_device_id: String,
    pub owner_device_id: String,
    pub residency_kind: StateResidencyKind,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence_first_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence_next_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload_size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_access_uri: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    pub eviction_eligible: bool,
    pub pinned_for_execution: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_accessed_at: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateTransferStatus {
    pub transfer_id: String,
    pub session_id: String,
    pub segment_id: String,
    pub role_group_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_key: Option<String>,
    pub source_device_id: String,
    pub target_device_id: String,
    pub transfer_kind: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_access_uri: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_transferred: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingStateTransferStatus {
    pub transfer_id: String,
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub model_version_id: String,
    pub segment_id: String,
    pub role_group_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_key: Option<String>,
    pub source_device_id: String,
    pub target_device_id: String,
    pub transfer_kind: String,
    pub status: String,
    pub payload_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_access_uri: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_transferred: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkStateSummary {
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub model_version_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub state_owner_device_id: String,
    pub state_transfer_policy: StateTransferPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_checkpoint_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_checkpoint_created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_checkpoint: Option<WorkCheckpointStatus>,
    #[serde(default)]
    pub replicas: Vec<WorkReplicaStatus>,
    #[serde(default)]
    pub residency_slices: Vec<StateResidencySliceStatus>,
    #[serde(default)]
    pub transfers: Vec<StateTransferStatus>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkSessionMetadata {
    pub session_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub state_owner_device_id: String,
    pub state_transfer_policy: StateTransferPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_active_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_deferred_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_worker_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_total_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_ready_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_blocked_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_leased_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_active_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_at: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<WorkCheckpointStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_replica: Option<WorkReplicaStatus>,
    #[serde(default)]
    pub replicas: Vec<WorkReplicaStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_lease: Option<WorkLeaseStatus>,
    #[serde(default)]
    pub transfers: Vec<StateTransferStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_telemetry: Option<RoleTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout_engine: Option<RolloutEngineStatus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observability_events: Vec<StructuredEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkSessionStatus {
    pub session_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub state_owner_device_id: String,
    pub state_transfer_policy: StateTransferPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_active_work_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_deferred_work_items: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lease_work_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_worker_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_total_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_ready_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_blocked_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_leased_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_active_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_checkpoint_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_checkpoint_created_at: Option<String>,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<WorkCheckpointStatus>,
    #[serde(default)]
    pub replicas: Vec<WorkReplicaStatus>,
    #[serde(default)]
    pub recent_batches: Vec<WorkBatchEventStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_telemetry: Option<RoleTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout_engine: Option<RolloutEngineStatus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observability_events: Vec<StructuredEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobAssignmentStatus {
    pub device_id: String,
    pub ring_position: u32,
    pub status: String,
    pub failure_reason: Option<String>,
    pub assigned_capacity_units: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_contract: Option<BackendContractDescriptor>,
    pub execution_time_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkJobStatusResponse {
    pub success: bool,
    pub observability_manifest_version: u32,
    pub job_id: String,
    pub network_id: String,
    pub workload_kind: WorkloadKind,
    pub model_version_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    pub processed_items: u32,
    pub execution_time_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_to_first_result_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub error: Option<String>,
    pub assignments: Vec<JobAssignmentStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_plan: Option<ExecutionPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session: Option<WorkSessionStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_telemetry: Option<JobTelemetrySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provider_telemetry: Vec<ProviderTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transport_telemetry: Option<TransportTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_telemetry: Option<CheckpointTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_telemetry: Option<RecoveryTelemetrySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observability_events: Vec<StructuredEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkQueueEntryStatus {
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub segment_id: String,
    pub role_group_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_key: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_since: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_owner_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_worker_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleGroupLeaseStatus {
    pub lease_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleGroupMemberStatus {
    pub device_id: String,
    pub ring_position: u32,
    pub assigned_capacity_units: u32,
    pub backend_contract: BackendContractDescriptor,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assignment_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assignment_lease_expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleGroupWorkloadStatus {
    pub queued_work_items: u32,
    pub runnable_work_items: u32,
    pub blocked_work_items: u32,
    pub leased_work_items: u32,
    pub active_work_items: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_active_work_items: Option<u32>,
    pub deferred_work_items: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleGroupStatus {
    pub group_id: String,
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub model_version_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub execution_island_id: String,
    pub compatibility_class: ProviderCompatibilityClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_contract_hash: Option<String>,
    pub fast_path_eligible: bool,
    pub island_class: ExecutionIslandClass,
    pub transport_tier: TransportCapabilityTier,
    pub member_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease: Option<RoleGroupLeaseStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workload: Option<RoleGroupWorkloadStatus>,
    #[serde(default)]
    pub members: Vec<RoleGroupMemberStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_telemetry: Option<RoleTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_telemetry: Option<ProviderTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout_engine: Option<RolloutEngineStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryEventStatus {
    pub event_id: i64,
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub model_version_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub role_state: RecoveryRoleState,
    pub failure_kind: RecoveryFailureKind,
    pub group_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    pub event_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_status: Option<String>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerJobSummary {
    pub job_id: String,
    pub model_version_id: String,
    pub workload_kind: WorkloadKind,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub processed_items: u32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerBatchMetrics {
    pub work_queue_depth: u32,
    pub runnable_work_items: u32,
    pub blocked_work_items: u32,
    pub leased_work_items: u32,
    pub active_work_items: u32,
    pub blocked_on_dataset_items: u32,
    pub blocked_on_transfer_items: u32,
    pub items_with_batch_telemetry: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_active_work_items: Option<u32>,
    pub deferred_work_items: u32,
    pub state_residency_slice_count: u32,
    pub remote_state_residency_slice_count: u32,
    pub pinned_state_residency_slice_count: u32,
    pub evictable_state_residency_slice_count: u32,
    pub state_cached_items: u64,
    pub state_payload_bytes: u64,
    pub state_transfer_count: u32,
    pub active_state_transfer_count: u32,
    pub state_transfer_bytes_total: u64,
    pub state_transfer_bytes_transferred: u64,
    pub checkpoint_fallback_transfer_count: u32,
    pub checkpoint_fallback_rate: f64,
    pub checkpoint_handoff_transfer_count: u32,
    pub live_state_handoff_transfer_count: u32,
    pub recent_recovery_event_count: u32,
    pub recent_recovery_failure_count: u32,
    pub recent_recovery_sample_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent_avg_recovery_latency_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent_peak_recovery_latency_ms: Option<u64>,
    pub recent_degraded_session_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent_avg_degraded_duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent_peak_degraded_duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerReadinessThresholds {
    pub max_checkpoint_fallback_rate: f64,
    pub max_recent_recovery_failures: u32,
    pub max_peak_recovery_latency_ms: u64,
    pub min_peak_batch_size: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerReadinessStatus {
    pub ready: bool,
    pub blockers: Vec<String>,
    pub thresholds: SchedulerReadinessThresholds,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerEventStatus {
    pub event_id: i64,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_key: Option<String>,
    pub event_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_worker_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_target_batch_size: Option<u32>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkSchedulerStatusResponse {
    pub success: bool,
    pub observability_manifest_version: u32,
    pub network_id: String,
    pub jobs: Vec<SchedulerJobSummary>,
    pub metrics: SchedulerBatchMetrics,
    pub readiness: SchedulerReadinessStatus,
    pub work_queue: Vec<WorkQueueEntryStatus>,
    pub role_groups: Vec<RoleGroupStatus>,
    pub state_residency: Vec<WorkStateSummary>,
    pub recovery_events: Vec<RecoveryEventStatus>,
    pub scheduler_events: Vec<SchedulerEventStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planner_telemetry: Option<PlannerTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler_telemetry: Option<SchedulerTelemetrySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provider_telemetry: Vec<ProviderTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transport_telemetry: Option<TransportTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_telemetry: Option<CheckpointTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_telemetry: Option<RecoveryTelemetrySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observability_events: Vec<StructuredEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSchedulerStatusResponse {
    pub success: bool,
    pub observability_manifest_version: u32,
    pub job_id: String,
    pub network_id: String,
    pub model_version_id: String,
    pub workload_kind: WorkloadKind,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub processed_items: u32,
    pub updated_at: String,
    pub metrics: SchedulerBatchMetrics,
    pub readiness: SchedulerReadinessStatus,
    pub work_queue: Vec<WorkQueueEntryStatus>,
    pub role_groups: Vec<RoleGroupStatus>,
    pub state_residency: Vec<WorkStateSummary>,
    pub recovery_events: Vec<RecoveryEventStatus>,
    pub scheduler_events: Vec<SchedulerEventStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_telemetry: Option<JobTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planner_telemetry: Option<PlannerTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler_telemetry: Option<SchedulerTelemetrySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provider_telemetry: Vec<ProviderTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transport_telemetry: Option<TransportTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_telemetry: Option<CheckpointTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_telemetry: Option<RecoveryTelemetrySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observability_events: Vec<StructuredEvent>,
}

pub fn canonical_observability_manifest_version() -> u32 {
    canonical_observability_manifest().schema_version
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransportPathHealthStatus {
    pub traffic_class: TransportTrafficClass,
    pub selected_path: TransportPathKind,
    pub healthy_peer_paths: u32,
    pub degraded_peer_paths: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransportPolicyClassStatus {
    pub traffic_class: TransportTrafficClass,
    pub priority_weight: u32,
    pub fairness_weight: u32,
    pub guaranteed_bandwidth_bytes_per_sec: u64,
    pub max_bandwidth_bytes_per_sec: u64,
    pub preferred_path: TransportPathKind,
    pub relay_fallback_allowed: bool,
}

impl From<&TransportClassPolicy> for TransportPolicyClassStatus {
    fn from(value: &TransportClassPolicy) -> Self {
        Self {
            traffic_class: value.traffic_class,
            priority_weight: value.priority_weight,
            fairness_weight: value.fairness_weight,
            guaranteed_bandwidth_bytes_per_sec: value.guaranteed_bandwidth_bytes_per_sec,
            max_bandwidth_bytes_per_sec: value.max_bandwidth_bytes_per_sec,
            preferred_path: value.preferred_path,
            relay_fallback_allowed: value.allow_relay_fallback,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkTransportStatusResponse {
    pub success: bool,
    pub network_id: String,
    pub observed_at: String,
    pub telemetry: TransportTelemetrySnapshot,
    pub dataplane: TransportDataplaneStatus,
    #[serde(default)]
    pub policy_classes: Vec<TransportPolicyClassStatus>,
    #[serde(default)]
    pub path_health: Vec<TransportPathHealthStatus>,
}

impl NetworkTransportStatusResponse {
    pub fn from_dataplane(
        dataplane: TransportDataplaneStatus,
        policy_classes: Vec<TransportPolicyClassStatus>,
    ) -> Self {
        let mut path_health = Vec::new();

        for traffic_class in TransportTrafficClass::ALL {
            for selected_path in [
                TransportPathKind::DirectQuic,
                TransportPathKind::DirectTcp,
                TransportPathKind::Relay,
            ] {
                let mut healthy_peer_paths = 0u32;
                let mut degraded_peer_paths = 0u32;

                for peer_path in dataplane.peer_paths.iter().filter(|peer_path| {
                    peer_path.traffic_class == traffic_class
                        && peer_path.selected_path == selected_path
                }) {
                    if peer_path.healthy {
                        healthy_peer_paths = healthy_peer_paths.saturating_add(1);
                    } else {
                        degraded_peer_paths = degraded_peer_paths.saturating_add(1);
                    }
                }

                if healthy_peer_paths > 0 || degraded_peer_paths > 0 {
                    path_health.push(TransportPathHealthStatus {
                        traffic_class,
                        selected_path,
                        healthy_peer_paths,
                        degraded_peer_paths,
                    });
                }
            }
        }

        let observed_at = dataplane.observed_at.clone();
        let network_id = dataplane.network_id.clone();
        let telemetry = TransportTelemetrySnapshot::from_dataplane(&dataplane);

        Self {
            success: true,
            network_id,
            observed_at,
            telemetry,
            dataplane,
            policy_classes,
            path_health,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentContractStatus {
    pub environment_contract_id: String,
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub environment_id: String,
    pub implementation: String,
    pub worker_mode: EnvironmentWorkerMode,
    pub vector_slot_count: u32,
    pub max_concurrent_episodes: u32,
    pub episode_horizon: u32,
    pub supports_deterministic_replay: bool,
    pub reward_integration_required: bool,
    pub verifier_integration_required: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentWorkerStatus {
    pub environment_worker_id: String,
    pub environment_contract_id: String,
    pub job_id: String,
    pub device_id: String,
    pub worker_mode: EnvironmentWorkerMode,
    pub status: String,
    pub vector_slot_count: u32,
    pub active_episode_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_policy_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_reset_reason: Option<EnvironmentResetReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_failure_kind: Option<EnvironmentFailureKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub last_heartbeat_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservationActionTraceStatus {
    pub binding_id: String,
    pub replay_trace_id: String,
    pub session_id: String,
    pub segment_id: String,
    pub environment_worker_id: String,
    pub vector_slot: u32,
    pub episode_id: String,
    pub transition_index: u64,
    pub policy_version_id: String,
    pub done: bool,
    pub truncated: bool,
    pub observed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationTelemetryStatus {
    pub telemetry_id: String,
    pub environment_contract_id: String,
    pub worker_mode: EnvironmentWorkerMode,
    pub online_worker_count: u32,
    pub vector_slot_count: u32,
    pub active_episode_count: u32,
    pub completed_episode_count: u64,
    pub transitions_emitted: u64,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentRecoveryStatus {
    pub environment_contract_id: String,
    pub resume_mode: EnvironmentResumeMode,
    pub ready: bool,
    pub recent_failure_count: u32,
    pub recent_reset_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_failure_kind: Option<EnvironmentFailureKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_since: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobEnvironmentStatusResponse {
    pub success: bool,
    pub job_id: String,
    pub network_id: String,
    pub contract: EnvironmentContractStatus,
    pub workers: Vec<EnvironmentWorkerStatus>,
    pub recent_bindings: Vec<ObservationActionTraceStatus>,
    pub telemetry: SimulationTelemetryStatus,
    pub recovery: EnvironmentRecoveryStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRuntimeStatusResponse {
    pub success: bool,
    pub network_id: String,
    pub node: NodeIdentity,
    #[serde(default)]
    pub workers: Vec<WorkerProcessRecord>,
    pub transport: SampleTransportStatus,
    pub learner_drain: DrainDirective,
    pub observed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerLogStatusResponse {
    pub success: bool,
    pub node_id: String,
    pub worker: WorkerProcessRecord,
    pub log: WorkerLogChunk,
    pub observed_at: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{
        TransportClassTelemetry, TransportPeerPathStatus, TransportPolicy, TransportQueueDirection,
    };

    #[test]
    fn network_transport_status_response_rolls_up_paths_and_telemetry() {
        let dataplane = TransportDataplaneStatus {
            network_id: "net-1".to_string(),
            observed_at: "2026-07-02T00:10:00Z".to_string(),
            classes: vec![TransportClassTelemetry {
                traffic_class: TransportTrafficClass::Control,
                ingress_depth_items: 1,
                ingress_depth_bytes: 128,
                egress_depth_items: 2,
                egress_depth_bytes: 512,
                admitted_items: 10,
                admitted_bytes: 4_096,
                dropped_items: 0,
                dropped_bytes: 0,
                active_peers: 1,
                current_bandwidth_bytes_per_sec: Some(2_048),
            }],
            drops: vec![crate::transport::TransportDropAccounting {
                traffic_class: TransportTrafficClass::Control,
                direction: TransportQueueDirection::Egress,
                reason: crate::transport::TransportDropReason::QueueOverflow,
                dropped_items: 0,
                dropped_bytes: 0,
            }],
            peer_paths: vec![
                TransportPeerPathStatus {
                    source_device_id: "device-1".to_string(),
                    target_device_id: "device-2".to_string(),
                    traffic_class: TransportTrafficClass::Control,
                    selected_path: TransportPathKind::Relay,
                    tier: TransportCapabilityTier::RelayFallback,
                    healthy: true,
                    last_error: None,
                },
                TransportPeerPathStatus {
                    source_device_id: "device-1".to_string(),
                    target_device_id: "device-3".to_string(),
                    traffic_class: TransportTrafficClass::Control,
                    selected_path: TransportPathKind::Relay,
                    tier: TransportCapabilityTier::RelayFallback,
                    healthy: false,
                    last_error: Some("rtt spike".to_string()),
                },
            ],
        };
        let policy = TransportPolicy::default();
        let policy_classes = policy
            .classes
            .iter()
            .map(TransportPolicyClassStatus::from)
            .collect();

        let response = NetworkTransportStatusResponse::from_dataplane(dataplane, policy_classes);

        assert!(response.success);
        assert_eq!(response.telemetry.queue_depth, 3);
        assert_eq!(response.path_health.len(), 1);
        assert_eq!(response.path_health[0].healthy_peer_paths, 1);
        assert_eq!(response.path_health[0].degraded_peer_paths, 1);
    }

    #[test]
    fn worker_runtime_status_round_trips_with_transport_and_drain() {
        let status = WorkerRuntimeStatusResponse {
            success: true,
            network_id: "net-1".to_string(),
            node: NodeIdentity {
                node_id: "node-1".to_string(),
                install_id: "install-1".to_string(),
                machine_name: "host-a".to_string(),
                runtime_home: "/tmp/.zipml".into(),
                created_at: "2026-07-02T00:00:00Z".to_string(),
            },
            workers: vec![WorkerProcessRecord {
                worker_id: "worker-1".to_string(),
                node_id: "node-1".to_string(),
                network_id: "net-1".to_string(),
                device_id: "device-1".to_string(),
                runtime_generation: "runtime-1".to_string(),
                runtime_version: "0.1.0".to_string(),
                trainer_protocol: Some(crate::worker::TrainerWorkerProtocol::ZipmlTrainerWorkerV1),
                role: RoleKind::Learner,
                workload_kind: WorkloadKind::RlLearn,
                status: crate::worker::WorkerProcessStatus::Running,
                pid: Some(42),
                restart_epoch: 2,
                restart_count: 1,
                capacity_units: 4,
                last_started_at: Some("2026-07-02T00:00:01Z".to_string()),
                last_exit_at: None,
                last_heartbeat_at: Some("2026-07-02T00:00:05Z".to_string()),
                last_error: None,
                log_path: "/tmp/worker.log".into(),
                state_path: "/tmp/worker.json".into(),
            }],
            transport: SampleTransportStatus {
                queued_items: 3,
                queued_bytes: 4096,
                inflight_items: 1,
                dropped_items: 0,
                backpressure_ratio: 0.25,
            },
            learner_drain: DrainDirective {
                kind: crate::worker::DrainDirectiveKind::Continue,
                paused_worker_ids: Vec::new(),
                reason: None,
            },
            observed_at: "2026-07-02T00:00:06Z".to_string(),
        };

        let json = serde_json::to_string(&status).expect("serialize worker runtime status");
        let decoded: WorkerRuntimeStatusResponse =
            serde_json::from_str(&json).expect("deserialize worker runtime status");
        assert_eq!(decoded.node.node_id, "node-1");
        assert_eq!(decoded.workers.len(), 1);
        assert_eq!(decoded.transport.queued_items, 3);
    }
}
