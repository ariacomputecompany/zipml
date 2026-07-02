use crate::types::{RlLearnerCheckpoint, RlRuntimeConfig, RlRuntimeError, RlRuntimeIdentity};
use zipml_shared::{ReplayTrace, RlPolicyPublicationRecord};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSession {
    pub session_id: String,
    pub backend_name: String,
}

#[derive(Debug, Clone)]
pub struct BackendStartRequest {
    pub identity: RlRuntimeIdentity,
    pub config: RlRuntimeConfig,
}

#[derive(Debug, Clone)]
pub struct BackendUpdateRequest {
    pub update_id: String,
    pub target_policy_sequence: u64,
    pub admitted_replays: Vec<ReplayTrace>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendUpdateResult {
    pub committed_step: u64,
    pub backend_state_reference: String,
    pub applied_replay_trace_ids: Vec<String>,
}

pub trait RlTrainerBackend {
    fn backend_name(&self) -> &'static str;

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, RlRuntimeError>;

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError>;

    fn run_update(
        &mut self,
        session: &BackendSession,
        request: &BackendUpdateRequest,
    ) -> Result<BackendUpdateResult, RlRuntimeError>;

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError>;

    fn publish_policy(
        &mut self,
        session: &BackendSession,
        publication: &RlPolicyPublicationRecord,
    ) -> Result<(), RlRuntimeError>;
}
