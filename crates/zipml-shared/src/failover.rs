use serde::{Deserialize, Serialize};

use crate::runtime::{ExecutionPlan, RoleKind, WorkloadKind};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkSessionRecord {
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
    pub latest_checkpoint_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_checkpoint_created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionReplicaRecord {
    pub session_id: String,
    pub device_id: String,
    pub job_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoleGroupRecord {
    pub group_id: String,
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub model_version_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub device_id: String,
    pub ring_position: u32,
    pub shard_key: String,
    pub assigned_capacity_units: u32,
    pub execution_provider: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkQueueRecord {
    pub session_id: String,
    pub job_id: String,
    pub network_id: String,
    pub segment_id: String,
    pub role_group_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_owner_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StateTransferRecord {
    pub session_id: String,
    pub segment_id: String,
    pub source_device_id: String,
    pub target_device_id: String,
    pub transfer_kind: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sequence_position: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FailoverConfig {
    pub prefer_replacement: bool,
    pub max_retry_attempts: u32,
    pub retry_backoff_seconds: u32,
    pub cooldown_seconds: u32,
    pub checkpoint_fallback_after_attempt: u32,
}

impl Default for FailoverConfig {
    fn default() -> Self {
        Self {
            prefer_replacement: true,
            max_retry_attempts: 3,
            retry_backoff_seconds: 30,
            cooldown_seconds: 120,
            checkpoint_fallback_after_attempt: 2,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryFailureKind {
    HeartbeatLost,
    ProcessExit,
    RuntimeRestart,
    LeaseExpired,
    StateTransferFailed,
    CheckpointWriteFailed,
    CheckpointRestoreFailed,
    VerifierUnavailable,
    EnvironmentUnavailable,
    OperatorPaused,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryRoleState {
    Healthy,
    DetectingFailure,
    Quarantined,
    ReclaimingStaleWork,
    AwaitingReplacement,
    AwaitingLiveState,
    AwaitingCheckpoint,
    ReplayingPartialWork,
    CoolingDown,
    ResumeReady,
    FailedTerminal,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryState {
    Healthy,
    ResumeReady,
    Paused,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResumeMode {
    None,
    Immediate,
    RequiresLiveStateTransfer,
    RequiresCheckpointTransfer,
    RequiresPartialReplay,
    ManualIntervention,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StaleWorkAction {
    ReleaseLease,
    RequeueSegment,
    ResetBatchWindow,
    ReassignReplayShard,
    ReassignDatasetShard,
    InvalidatePendingTransfer,
    MarkCheckpointWriterLost,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointFallbackReason {
    LiveStateUnavailable,
    TransferBudgetExceeded,
    WriterLost,
    RestoreCorruptionDetected,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum RegroupStrategy {
    None,
    Replace {
        lost_device_ids: Vec<String>,
        replacement_device_ids: Vec<String>,
    },
    Shrink {
        removed_device_ids: Vec<String>,
    },
    Fail {
        lost_device_ids: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceStatusUpdate {
    pub device_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryRetryStatus {
    pub attempt: u32,
    pub max_attempts: u32,
    pub next_retry_after_seconds: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooldown_until: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryStateMachineStatus {
    pub role: RoleKind,
    pub state: RecoveryRoleState,
    pub failure_kind: RecoveryFailureKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lost_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StaleWorkReclamationPlan {
    #[serde(default)]
    pub actions: Vec<StaleWorkAction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lease_ids_to_clear: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segment_ids_to_requeue: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transfer_ids_to_abort: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointFallbackPlan {
    pub required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<CheckpointFallbackReason>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryTimelineEvent {
    pub sequence: u32,
    pub state: RecoveryRoleState,
    pub observed_at: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryTelemetry {
    pub degraded: bool,
    pub operator_visible_reason: String,
    pub retry: RecoveryRetryStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timeline: Vec<RecoveryTimelineEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PausePlan {
    pub required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_queue_status: Option<String>,
    pub clear_lease: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResumePlan {
    pub mode: ResumeMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_queue_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_state_owner_device_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailoverDecision {
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub failure_kind: RecoveryFailureKind,
    pub recovery_state: RecoveryState,
    pub role_state: RecoveryRoleState,
    pub strategy: RegroupStrategy,
    pub recovery: RecoveryStateMachineStatus,
    pub pause: PausePlan,
    pub resume: ResumePlan,
    pub stale_work: StaleWorkReclamationPlan,
    pub checkpoint_fallback: CheckpointFallbackPlan,
    pub telemetry: RecoveryTelemetry,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_plan: Option<ExecutionPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_group_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_segment_id: Option<String>,
    #[serde(default)]
    pub target_participant_device_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transfer_source_device_id: Option<String>,
    #[serde(default)]
    pub replica_updates: Vec<DeviceStatusUpdate>,
    #[serde(default)]
    pub role_group_updates: Vec<DeviceStatusUpdate>,
    pub reason: String,
}
