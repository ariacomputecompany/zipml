use zipml_shared::RoleAssignment;

use crate::types::{
    ExportArtifact, LearnerCheckpoint, LearnerUpdateMode, MicroBatchSlice, RuntimeIdentity,
    SftRuntimeError,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSession {
    pub session_id: String,
    pub backend_name: String,
    pub update_mode: LearnerUpdateMode,
}

#[derive(Debug, Clone)]
pub struct BackendStartRequest {
    pub identity: RuntimeIdentity,
    pub assignment: RoleAssignment,
    pub samples_per_window: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendMicroBatchResult {
    pub samples_processed: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendUpdateResult {
    pub optimizer_step_completed: u64,
    pub backend_state_reference: String,
}

pub trait LocalTrainerBackend {
    fn backend_name(&self) -> &'static str;

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, SftRuntimeError>;

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError>;

    fn run_micro_batch(
        &mut self,
        session: &BackendSession,
        slice: &MicroBatchSlice,
    ) -> Result<BackendMicroBatchResult, SftRuntimeError>;

    fn finish_optimizer_step(
        &mut self,
        session: &BackendSession,
        window_id: &str,
        optimizer_step: u64,
    ) -> Result<BackendUpdateResult, SftRuntimeError>;

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError>;

    fn publish_export(
        &mut self,
        session: &BackendSession,
        export: &ExportArtifact,
    ) -> Result<(), SftRuntimeError>;
}
