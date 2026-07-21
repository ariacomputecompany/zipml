use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::architecture::{ExternalTrainerBackend, RuntimeFamily};
use crate::rollout::ModelSyncStatus;
use crate::runtime::{RoleKind, WorkloadKind};
use crate::scheduler::SchedulerBlockedReason;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NodeIdentity {
    pub node_id: String,
    pub install_id: String,
    pub machine_name: String,
    pub runtime_home: PathBuf,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainer_launch: Option<TrainerWorkerLaunchSpec>,
    pub heartbeat_ttl_ms: u64,
    #[serde(default)]
    pub restart_policy: RestartPolicy,
    pub capacity_units: u32,
}

impl WorkerProcessSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn trainer_worker(
        worker_id: impl Into<String>,
        network_id: impl Into<String>,
        device_id: impl Into<String>,
        role: RoleKind,
        workload_kind: WorkloadKind,
        cwd: Option<PathBuf>,
        heartbeat_ttl_ms: u64,
        restart_policy: RestartPolicy,
        capacity_units: u32,
        launch: TrainerWorkerLaunchSpec,
    ) -> Result<Self, String> {
        launch.validate()?;
        let mut env = launch.required_env();
        env.extend(launch.env.clone());
        Ok(Self {
            worker_id: worker_id.into(),
            network_id: network_id.into(),
            device_id: device_id.into(),
            role,
            workload_kind,
            command: launch.build_command()?,
            env,
            cwd,
            trainer_launch: Some(launch),
            heartbeat_ttl_ms,
            restart_policy,
            capacity_units,
        })
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PythonRuntimeManager {
    Uv,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainerWorkerFramework {
    Pytorch,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainerWorkerProcessModel {
    SeparateSupervisedProcess,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainerWorkerProtocol {
    ZipmlTrainerWorkerV1,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerLaunchSpec {
    pub backend: ExternalTrainerBackend,
    pub runtime_family: RuntimeFamily,
    pub framework: TrainerWorkerFramework,
    pub runtime_manager: PythonRuntimeManager,
    pub protocol: TrainerWorkerProtocol,
    pub project_root: PathBuf,
    pub module: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: Vec<(String, String)>,
    #[serde(default = "default_true")]
    pub frozen_lockfile: bool,
}

impl TrainerWorkerLaunchSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.backend != ExternalTrainerBackend::PytorchWorker {
            return Err("trainer worker launch spec must use pytorch_worker backend".to_string());
        }
        if self.framework != TrainerWorkerFramework::Pytorch {
            return Err("trainer worker launch spec must use pytorch framework".to_string());
        }
        if self.runtime_manager != PythonRuntimeManager::Uv {
            return Err("trainer workers must be launched with uv".to_string());
        }
        if self.module.trim().is_empty() {
            return Err("trainer worker module is required".to_string());
        }
        if self.project_root.as_os_str().is_empty() {
            return Err("trainer worker project_root is required".to_string());
        }
        Ok(())
    }

    pub fn build_command(&self) -> Result<Vec<String>, String> {
        self.validate()?;
        let mut command = vec![
            "uv".to_string(),
            "run".to_string(),
            "--project".to_string(),
            self.project_root.display().to_string(),
            "--no-sync".to_string(),
        ];
        if self.frozen_lockfile {
            command.push("--frozen".to_string());
        }
        command.push("python".to_string());
        command.push("-m".to_string());
        command.push(self.module.clone());
        command.extend(self.args.iter().cloned());
        Ok(command)
    }

    pub fn required_env(&self) -> Vec<(String, String)> {
        vec![
            (
                "ZIPML_TRAINER_BACKEND".to_string(),
                "pytorch_worker".to_string(),
            ),
            (
                "ZIPML_TRAINER_PROTOCOL".to_string(),
                "zipml_trainer_worker_v1".to_string(),
            ),
            (
                "ZIPML_RUNTIME_FAMILY".to_string(),
                runtime_family_label(self.runtime_family).to_string(),
            ),
        ]
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainerWorkerRpcMethod {
    HealthCheck,
    StartSession,
    ActivateRolloutPolicy,
    InspectRolloutRuntime,
    ReleaseRolloutMemory,
    RestoreCheckpoint,
    ResumeRolloutMemory,
    RefreshRolloutWeights,
    RunMicroBatch,
    GenerateRolloutBatch,
    ScoreRolloutRewards,
    VerifyRolloutBatch,
    FinishOptimizerStep,
    WriteCheckpoint,
    PublishExport,
    RunPreferenceWindow,
    PublishMetrics,
    RunRlUpdate,
    PublishPolicy,
    Shutdown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainerWorkerKind {
    Sft,
    Preference,
    Rl,
    Rollout,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerPayload<T> {
    pub trainer_kind: TrainerWorkerKind,
    #[serde(flatten)]
    pub body: T,
}

impl<T> TrainerWorkerPayload<T> {
    pub fn new(trainer_kind: TrainerWorkerKind, body: T) -> Self {
        Self { trainer_kind, body }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerStartPayload<R, A, C> {
    pub request: R,
    pub assets: A,
    pub config: C,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerArtifactStartPayload<R> {
    pub request: R,
    pub artifact_root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerCheckpointPayload<C> {
    pub checkpoint: C,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerSlicePayload<S> {
    pub slice: S,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerRequestPayload<R> {
    pub request: R,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerFinishOptimizerStepPayload {
    pub window_id: String,
    pub optimizer_step: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerExportPayload<E> {
    pub export: E,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerPublicationPayload<P> {
    pub publication: P,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerRpcRequest {
    pub request_id: String,
    pub protocol: TrainerWorkerProtocol,
    pub runtime_generation: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub method: TrainerWorkerRpcMethod,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerRpcError {
    pub code: String,
    pub message: String,
    pub retriable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerRpcResponse {
    pub request_id: String,
    pub protocol: TrainerWorkerProtocol,
    pub runtime_generation: String,
    pub worker_version: String,
    pub success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<TrainerWorkerRpcError>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerBootstrapRequest {
    pub method: TrainerWorkerRpcMethod,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerAssetValidation {
    pub validated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_identity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_mode: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerExecutionSurface {
    pub mode: String,
    pub synthetic: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_sync: Option<ModelSyncStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_validation: Option<TrainerWorkerAssetValidation>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerCapabilities {
    #[serde(default)]
    pub supported_runtime_families: Vec<RuntimeFamily>,
    #[serde(default)]
    pub supported_worker_kinds: Vec<TrainerWorkerKind>,
    #[serde(default)]
    pub supported_execution_targets: Vec<String>,
    #[serde(default)]
    pub supported_precisions: Vec<String>,
    #[serde(default)]
    pub supported_dtypes: Vec<String>,
    #[serde(default)]
    pub supported_model_families: Vec<String>,
    pub supports_generation: bool,
    pub supports_training: bool,
    pub supports_hot_refit: bool,
    pub supports_checkpoint_import: bool,
    pub supports_checkpoint_export: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tested_context_length: Option<u32>,
    pub process_model: TrainerWorkerProcessModel,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerHealth {
    pub worker_id: String,
    pub backend: ExternalTrainerBackend,
    pub runtime_family: RuntimeFamily,
    pub framework: TrainerWorkerFramework,
    pub runtime_manager: PythonRuntimeManager,
    pub protocol: TrainerWorkerProtocol,
    pub runtime_generation: String,
    pub worker_version: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub torch_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_available: Option<bool>,
    pub capabilities: TrainerWorkerCapabilities,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution: Option<TrainerWorkerExecutionSurface>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout_runtime: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainerWorkerMetricsRecord {
    pub session_id: String,
    pub published_at: String,
    #[serde(default)]
    pub metrics: Value,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainerWorkerTerminalStatus {
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerWorkerTerminalState {
    pub status: TrainerWorkerTerminalStatus,
    pub observed_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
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
    pub runtime_generation: String,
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
    pub runtime_generation: String,
    pub runtime_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trainer_protocol: Option<TrainerWorkerProtocol>,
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

fn runtime_family_label(value: RuntimeFamily) -> &'static str {
    match value {
        RuntimeFamily::Rollout => "rollout",
        RuntimeFamily::Sft => "sft",
        RuntimeFamily::Preference => "preference",
        RuntimeFamily::Rl => "rl",
        RuntimeFamily::SyncTrain => "sync_train",
        RuntimeFamily::AsyncTrain => "async_train",
    }
}

fn default_true() -> bool {
    true
}
