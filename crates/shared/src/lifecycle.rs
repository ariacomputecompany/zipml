use serde::{Deserialize, Serialize};

use crate::architecture::{ExternalTrainerBackend, RuntimeFamily, RuntimeOwnershipMode};
use crate::domain::TrainingJob;
use crate::runtime::{ExecutionPlan, RoleKind, RuntimeMode, WorkSegment, WorkloadKind};
use crate::status::{WorkLeaseStatus, WorkSchedulerQueueState, WorkSessionMetadata};
use crate::RoleAssignment;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitWorkRequest {
    pub request_id: String,
    pub device_id: String,
    pub network_id: String,
    pub workload_kind: WorkloadKind,
    pub runtime_family: RuntimeFamily,
    pub runtime_mode: RuntimeMode,
    pub ownership_mode: RuntimeOwnershipMode,
    pub trainer_backend: ExternalTrainerBackend,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    #[serde(default)]
    pub dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub replay_trace_ids: Vec<String>,
    #[serde(default)]
    pub required_roles: Vec<RoleKind>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitWorkResponse {
    pub success: bool,
    pub job_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_plan: Option<ExecutionPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClaimWorkAssignmentRequest {
    pub device_id: String,
    pub network_id: String,
    #[serde(default)]
    pub claim_mode: crate::runtime::WorkClaimMode,
    #[serde(default)]
    pub include_queue_state: bool,
    #[serde(default)]
    pub include_work_session: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseWorkLeaseRequest {
    pub lease_id: String,
    pub device_id: String,
    pub network_id: String,
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcknowledgeWorkAssignmentRequest {
    pub assignment_id: String,
    pub lease_id: String,
    pub device_id: String,
    pub network_id: String,
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acknowledged_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkSessionLease {
    pub session_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_segment_id: Option<String>,
    pub state_owner_device_id: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkExecutionLease {
    pub lease_id: String,
    pub job_id: String,
    pub network_id: String,
    pub device_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub lease_expires_at: String,
    pub execution_plan: ExecutionPlan,
    pub active_segment: WorkSegment,
    pub session: WorkSessionLease,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingAssignmentBundle {
    pub job: TrainingJob,
    pub assignment: RoleAssignment,
    pub lease: WorkExecutionLease,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimWorkAssignmentResponse {
    pub success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assignment: Option<WorkExecutionLease>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_state: Option<WorkSchedulerQueueState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_lease: Option<WorkLeaseStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_session: Option<WorkSessionMetadata>,
}
