use serde::{Deserialize, Serialize};

use crate::domain::ReplayTrace;
use crate::runtime::{RoleKind, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DatasetShardState {
    PendingImport,
    Ready,
    Leased,
    Consuming,
    Completed,
    Requeued,
    Quarantined,
    Retired,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DataLeaseState {
    Active,
    Released,
    Expired,
    Requeued,
    LostWorker,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DataCursorKind {
    SampleOffset,
    SequenceOffset,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DataRequeueReason {
    LeaseExpired,
    WorkerLost,
    CursorConflict,
    DuplicateDelivery,
    CorruptionDetected,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReplayTraceState {
    PendingIngest,
    Indexing,
    Ready,
    Quarantined,
    Expired,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReplayIntegrityStatus {
    Pending,
    Verified,
    Corrupt,
    Quarantined,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReplayDedupScope {
    GlobalContentHash,
    JobScoped,
    PolicyScoped,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DataArtifactKind {
    DatasetShard,
    ReplayTrace,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DataRetentionPolicyKind {
    RetainUntilConsumed,
    RetainUntilJobComplete,
    RetainUntilCheckpoint,
    HoldUntilReleased,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetShardManifest {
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
pub struct DatasetShardLease {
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
pub struct DatasetProgressCursor {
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
pub struct ReplayVersionFilter {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actor_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model_version_id: Option<String>,
}

impl ReplayVersionFilter {
    pub fn matches(&self, trace: &ReplayTrace) -> bool {
        fn matches_opt(expected: Option<&String>, actual: Option<&String>) -> bool {
            match expected {
                Some(expected) => actual == Some(expected),
                None => true,
            }
        }

        matches_opt(
            self.actor_model_version_id.as_ref(),
            Some(&trace.actor_model_version_id),
        ) && matches_opt(
            self.reference_model_version_id.as_ref(),
            trace.reference_model_version_id.as_ref(),
        ) && matches_opt(
            self.reward_model_version_id.as_ref(),
            trace.reward_model_version_id.as_ref(),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayTraceIngestion {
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
pub struct ReplayTraceIndex {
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
pub struct ReplayDedupRecord {
    pub dedup_id: String,
    pub replay_trace_id: String,
    pub scope: ReplayDedupScope,
    pub dedup_key: String,
    pub canonical_replay_trace_id: String,
    pub status: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DataRetentionPolicy {
    pub retention_id: String,
    pub artifact_kind: DataArtifactKind,
    pub artifact_id: String,
    pub policy_kind: DataRetentionPolicyKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retain_until: Option<String>,
    pub protect_from_cleanup: bool,
    pub updated_at: String,
}
