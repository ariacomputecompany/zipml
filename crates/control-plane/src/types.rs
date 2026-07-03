use serde::{Deserialize, Serialize};
use shared::{
    ArtifactLineageRecord, ArtifactManifestRecord, ArtifactTierLocationRecord,
    ArtifactTransferSessionRecord, CheckpointPromotionEvaluationBundle,
    CheckpointPublicationRecord, PersistedCheckpointRecord, RecoveryState, RestoreOperationRecord,
    RetentionPolicyRecord, RoleKind,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VersionPublicationKind {
    Policy,
    RewardModel,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VersionPublicationRecord {
    pub publication_id: String,
    pub network_id: String,
    pub publication_kind: VersionPublicationKind,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub published_by_device_id: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointCustodyRecord {
    pub checkpoint_id: String,
    pub custody_device_id: String,
    pub retention_class: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retain_until: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointRegistration {
    pub checkpoint: PersistedCheckpointRecord,
    pub custody: CheckpointCustodyRecord,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage: Option<ArtifactLineageRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub promotion_bundle: Option<CheckpointPromotionEvaluationBundle>,
    #[serde(default)]
    pub publications: Vec<CheckpointPublicationRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointLineageStatus {
    pub checkpoint: PersistedCheckpointRecord,
    pub custody: CheckpointCustodyRecord,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage: Option<ArtifactLineageRecord>,
    #[serde(default)]
    pub publications: Vec<CheckpointPublicationRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRegistration {
    pub manifest: ArtifactManifestRecord,
    #[serde(default)]
    pub tier_locations: Vec<ArtifactTierLocationRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage: Option<ArtifactLineageRecord>,
    #[serde(default)]
    pub retention_policies: Vec<RetentionPolicyRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactInventoryStatus {
    pub manifest: ArtifactManifestRecord,
    #[serde(default)]
    pub tier_locations: Vec<ArtifactTierLocationRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage: Option<ArtifactLineageRecord>,
    #[serde(default)]
    pub retention_policies: Vec<RetentionPolicyRecord>,
    #[serde(default)]
    pub transfer_sessions: Vec<ArtifactTransferSessionRecord>,
    #[serde(default)]
    pub restore_operations: Vec<RestoreOperationRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlannerStatusResponse {
    pub success: bool,
    pub job_id: String,
    pub planner_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planner_intent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryStatusResponse {
    pub success: bool,
    pub job_id: String,
    pub recovery_state: RecoveryState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PoolWorkerStatus {
    pub device_id: String,
    pub name: String,
    pub peer_id: String,
    pub status: String,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
    pub last_seen_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PoolStatusResponse {
    pub success: bool,
    pub network_id: String,
    pub online_workers: u32,
    pub stale_workers: u32,
    pub workers: Vec<PoolWorkerStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoleWorkerStatus {
    pub device_id: String,
    pub status: String,
    pub last_seen_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoleStatusResponse {
    pub success: bool,
    pub network_id: String,
    pub role: RoleKind,
    pub registered_workers: u32,
    pub online_workers: u32,
    pub workers: Vec<RoleWorkerStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EventHistoryItem {
    pub event_id: i64,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<RoleKind>,
    pub event_kind: String,
    pub detail: String,
    pub created_at: String,
}
