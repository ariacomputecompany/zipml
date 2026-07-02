use serde::{Deserialize, Serialize};

use crate::runtime::{RoleKind, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentWorkerMode {
    LocalVectorized,
    RemoteVectorized,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentTransportMode {
    InProcess,
    PeerMesh,
    RelayMesh,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentResetReason {
    InitialAssignment,
    EpisodeCompleted,
    HorizonReached,
    FailureRecovery,
    PolicyVersionChanged,
    OperatorRequested,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentFailureKind {
    WorkerCrash,
    SimulatorCrash,
    StepTimeout,
    ResetTimeout,
    TransportFailure,
    InvalidObservation,
    InvalidAction,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentResumeMode {
    FreshEpisode,
    ReplayCommittedTransitions,
    RestoreSnapshot,
    WaitForReplacementWorker,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TraceCommitPolicy {
    PerStep,
    BoundedWindow,
    EpisodeBoundary,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TraceBindingState {
    PendingCommit,
    Committed,
    Discarded,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentWorkerState {
    Registering,
    Ready,
    Active,
    Recovering,
    Draining,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnvironmentRoleContract {
    pub environment_contract_id: String,
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub environment_id: String,
    pub implementation: String,
    pub worker_mode: EnvironmentWorkerMode,
    pub transport_mode: EnvironmentTransportMode,
    pub vector_slot_count: u32,
    pub max_concurrent_episodes: u32,
    pub episode_horizon: u32,
    pub step_timeout_ms: u64,
    pub reset_timeout_ms: u64,
    pub heartbeat_timeout_ms: u64,
    pub trace_commit_policy: TraceCommitPolicy,
    pub supports_deterministic_replay: bool,
    pub reward_integration_required: bool,
    pub verifier_integration_required: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VectorizedEnvironmentInterface {
    pub interface_id: String,
    pub environment_contract_id: String,
    pub observation_codec: String,
    pub action_codec: String,
    pub max_observation_bytes: u64,
    pub max_action_bytes: u64,
    pub vector_slot_count: u32,
    pub max_episode_steps: u32,
    pub min_reset_window_ms: u64,
    pub resume_mode: EnvironmentResumeMode,
    #[serde(default)]
    pub reset_reasons: Vec<EnvironmentResetReason>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnvironmentWorker {
    pub environment_worker_id: String,
    pub environment_contract_id: String,
    pub job_id: String,
    pub device_id: String,
    pub role: RoleKind,
    pub worker_mode: EnvironmentWorkerMode,
    pub status: EnvironmentWorkerState,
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnvironmentRecoveryPolicy {
    pub resume_mode: EnvironmentResumeMode,
    pub max_recoverable_failures: u32,
    pub cooldown_ms: u64,
    pub preserve_vector_slot: bool,
    pub requires_operator_intervention_after: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ObservationActionTraceBinding {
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
    pub binding_state: TraceBindingState,
    pub observed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SimulationThroughputTelemetry {
    pub telemetry_id: String,
    pub environment_contract_id: String,
    pub job_id: String,
    pub session_id: String,
    pub worker_mode: EnvironmentWorkerMode,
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
