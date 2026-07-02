use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::runtime::{RoleKind, WorkloadKind};
use crate::scheduler::SchedulerBlockedReason;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NodeIdentity {
    pub node_id: String,
    pub machine_name: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementRequest {
    pub assignment_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
    pub required_capacity_units: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_worker_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_version_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementWorkerState {
    pub worker_id: String,
    pub device_id: String,
    pub online: bool,
    pub capacity_units: u32,
    pub active_capacity_units: u32,
    pub inflight_samples: u32,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
    #[serde(default)]
    pub loaded_model_version_ids: Vec<String>,
}

impl PlacementWorkerState {
    pub fn available_capacity_units(&self) -> u32 {
        self.capacity_units
            .saturating_sub(self.active_capacity_units)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementCandidate {
    pub worker_id: String,
    pub score: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<SchedulerBlockedReason>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementDecision {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_worker_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<SchedulerBlockedReason>,
    #[serde(default)]
    pub candidates: Vec<PlacementCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SampleEnvelope {
    pub sample_id: String,
    pub session_id: String,
    pub payload_bytes: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SampleTransportConfig {
    pub max_queue_items: usize,
    pub max_queue_bytes: u64,
    pub max_inflight_items: usize,
    pub max_payload_bytes: u64,
}

impl Default for SampleTransportConfig {
    fn default() -> Self {
        Self {
            max_queue_items: 512,
            max_queue_bytes: 128 * 1024 * 1024,
            max_inflight_items: 256,
            max_payload_bytes: 8 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SampleTransportStatus {
    pub queued_items: usize,
    pub queued_bytes: u64,
    pub inflight_items: usize,
    pub dropped_items: u64,
    pub backpressure_ratio: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct DrainCoordinatorConfig {
    pub pause_backpressure_ratio: f64,
    pub resume_backpressure_ratio: f64,
    pub max_inflight_items: usize,
}

impl Default for DrainCoordinatorConfig {
    fn default() -> Self {
        Self {
            pause_backpressure_ratio: 0.80,
            resume_backpressure_ratio: 0.35,
            max_inflight_items: 128,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DrainDirectiveKind {
    Continue,
    PauseIngress,
    DrainLearner,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DrainDirective {
    pub kind: DrainDirectiveKind,
    #[serde(default)]
    pub paused_worker_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RestartPolicy {
    pub max_restarts: u32,
    pub restart_backoff_ms: u64,
    pub restart_on_clean_exit: bool,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            max_restarts: 3,
            restart_backoff_ms: 500,
            restart_on_clean_exit: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerProcessSpec {
    pub worker_id: String,
    pub network_id: String,
    pub device_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
    pub command: Vec<String>,
    #[serde(default)]
    pub env: Vec<(String, String)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    pub heartbeat_ttl_ms: u64,
    #[serde(default)]
    pub restart_policy: RestartPolicy,
    pub capacity_units: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerProcessStatus {
    Starting,
    Running,
    Restarting,
    Exited,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerHeartbeat {
    pub observed_at: String,
    pub queue_depth: u32,
    pub inflight_samples: u32,
    pub drained: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerProcessRecord {
    pub worker_id: String,
    pub node_id: String,
    pub network_id: String,
    pub device_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
    pub status: WorkerProcessStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub restart_epoch: u64,
    pub restart_count: u32,
    pub capacity_units: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_exit_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub log_path: PathBuf,
    pub state_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerLogChunk {
    pub worker_id: String,
    pub next_offset: u64,
    pub chunk: String,
}
