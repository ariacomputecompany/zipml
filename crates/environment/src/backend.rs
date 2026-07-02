use crate::types::{EnvironmentRuntimeError, EnvironmentRuntimeIdentity};
use zipml_shared::{EnvironmentResumeMode, EnvironmentWorker};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerSession {
    pub worker_session_id: String,
    pub environment_worker_id: String,
    pub device_id: String,
}

#[derive(Debug, Clone)]
pub struct WorkerStartRequest {
    pub identity: EnvironmentRuntimeIdentity,
    pub worker: EnvironmentWorker,
}

#[derive(Debug, Clone)]
pub struct WorkerRestoreRequest {
    pub worker: EnvironmentWorker,
    pub resume_mode: EnvironmentResumeMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerTickResult {
    pub active_episode_count: u32,
    pub completed_episode_count: u64,
    pub resets_started: u64,
    pub resets_completed: u64,
    pub transitions_emitted: u64,
    pub observations_emitted: u64,
    pub actions_applied: u64,
    pub binding_count: u32,
    pub p95_step_latency_ms: u64,
    pub p95_reset_latency_ms: u64,
}

pub trait EnvironmentBackend {
    fn backend_name(&self) -> &'static str;

    fn start_worker(
        &mut self,
        request: &WorkerStartRequest,
    ) -> Result<WorkerSession, EnvironmentRuntimeError>;

    fn restore_worker(
        &mut self,
        session: &WorkerSession,
        request: &WorkerRestoreRequest,
    ) -> Result<(), EnvironmentRuntimeError>;

    fn run_tick(
        &mut self,
        session: &WorkerSession,
        worker: &EnvironmentWorker,
    ) -> Result<WorkerTickResult, EnvironmentRuntimeError>;
}
