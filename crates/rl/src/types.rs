use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Display, Formatter};

use serde::{Deserialize, Serialize};

use shared::{
    ArtifactManifestRecord, ArtifactTierLocationRecord, AuthorizationDeniedReason,
    CheckpointPublicationRecord, OptimizerStateShardRecord, PersistedCheckpointRecord, ReplayTrace,
    ReplayTraceIndexRecord, ReplayTraceIngestionRecord, ResumeMode, RlActorVersionState,
    RlLearnWorkloadContract, RlLearnerBlockedReason, RlLearnerCommitRecord,
    RlLearnerStatusSnapshot, RlLearnerUpdateState, RlPolicyPublicationRecord, RoleAssignment,
    RoleKind, RuntimeSecuritySnapshot, SensitiveActionAuditEvent, SensitiveActionKind, TrainingJob,
    WorkloadKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlRuntimeConfig {
    pub max_replay_traces_per_update: usize,
    pub min_replay_traces_per_update: usize,
}

impl Default for RlRuntimeConfig {
    fn default() -> Self {
        Self {
            max_replay_traces_per_update: usize::MAX,
            min_replay_traces_per_update: 1,
        }
    }
}

impl RlRuntimeConfig {
    pub fn validate(self) -> Result<Self, RlRuntimeError> {
        if self.max_replay_traces_per_update == 0 {
            return Err(RlRuntimeError::InvalidReplayWindow(
                "max_replay_traces_per_update must be positive".to_string(),
            ));
        }
        if self.min_replay_traces_per_update == 0 {
            return Err(RlRuntimeError::InvalidReplayWindow(
                "min_replay_traces_per_update must be positive".to_string(),
            ));
        }
        if self.min_replay_traces_per_update > self.max_replay_traces_per_update {
            return Err(RlRuntimeError::InvalidReplayWindow(
                "min_replay_traces_per_update cannot exceed max_replay_traces_per_update"
                    .to_string(),
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlRuntimeSeed {
    pub job: TrainingJob,
    pub assignment: RoleAssignment,
    pub contract: RlLearnWorkloadContract,
    pub replay_catalog: Vec<ReplayTrace>,
    pub replay_candidates: Vec<shared::RlReplayCandidate>,
    pub actor_states: Vec<RlActorVersionState>,
    pub security: RuntimeSecuritySnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlPersistedReplaySeed {
    pub job: TrainingJob,
    pub assignment: RoleAssignment,
    pub contract: RlLearnWorkloadContract,
    pub replay_traces: Vec<ReplayTrace>,
    pub replay_ingestions: Vec<ReplayTraceIngestionRecord>,
    pub replay_indexes: Vec<ReplayTraceIndexRecord>,
    pub replay_actor_bindings: BTreeMap<String, RlActorVersionState>,
    pub actor_states: Vec<RlActorVersionState>,
    pub observed_at: String,
    pub security: RuntimeSecuritySnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlRuntimeIdentity {
    pub job: TrainingJob,
    pub assignment: RoleAssignment,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlLearnerCheckpoint {
    pub record: PersistedCheckpointRecord,
    pub publication: CheckpointPublicationRecord,
    pub artifact_manifest: ArtifactManifestRecord,
    pub tier_locations: Vec<ArtifactTierLocationRecord>,
    pub optimizer_state_shards: Vec<OptimizerStateShardRecord>,
    pub backend_state_reference: String,
    pub committed_step: u64,
    pub policy_sequence: u64,
    pub admitted_replay_trace_ids: Vec<String>,
    pub applied_replay_trace_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RlRuntimeMetrics {
    pub updates_started: u64,
    pub updates_committed: u64,
    pub updates_published: u64,
    pub replay_traces_admitted: u64,
    pub replay_traces_rejected: u64,
    pub checkpoints_written: u64,
    pub restarts: u32,
    pub blocked_updates: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlUpdateReport {
    pub status: RlLearnerStatusSnapshot,
    pub update_state: Option<RlLearnerUpdateState>,
    pub blocked_reason: Option<RlLearnerBlockedReason>,
    pub admitted_replay_trace_ids: Vec<String>,
    pub admitted_lagged_replay_trace_ids: Vec<String>,
    pub rejected_replay_trace_ids: Vec<String>,
    pub policy_lag_rejected_replay_trace_ids: Vec<String>,
    pub checkpoint: Option<RlLearnerCheckpoint>,
    pub commit: Option<RlLearnerCommitRecord>,
    pub publication: Option<RlPolicyPublicationRecord>,
    pub metrics: RlRuntimeMetrics,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RlRuntimeError {
    UnsupportedWorkload(WorkloadKind),
    AssignmentWorkloadMismatch,
    AssignmentRoleMismatch,
    AssignmentReplayMismatch,
    ContractJobMismatch,
    MissingReplayIngestion {
        replay_trace_id: String,
    },
    ReplayIngestionNotReady {
        replay_trace_id: String,
        state: String,
    },
    MissingReplayIndex {
        replay_trace_id: String,
    },
    ReplayIndexNotReady {
        replay_trace_id: String,
        state: String,
    },
    MissingReplayActorBinding {
        replay_trace_id: String,
    },
    InvalidReplayTimestamp(String),
    InvalidReplayWindow(String),
    UnknownReplayTrace(String),
    UnsupportedProvider {
        provider: String,
    },
    NoActiveRecoveryState,
    RecoveryAborted(String),
    UnsupportedFailoverRole {
        role: RoleKind,
    },
    MissingReplacementDevice {
        role: RoleKind,
    },
    MissingRecoveryCheckpoint,
    ResumeCheckpointMismatch,
    UnsupportedResumeMode {
        role: RoleKind,
        resume_mode: ResumeMode,
    },
    SecurityDenied {
        action: SensitiveActionKind,
        reason: AuthorizationDeniedReason,
    },
    Backend(String),
}

impl Display for RlRuntimeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedWorkload(kind) => {
                write!(f, "unsupported workload for RL runtime: {kind:?}")
            }
            Self::AssignmentWorkloadMismatch => {
                write!(f, "assignment workload does not match the RL job")
            }
            Self::AssignmentRoleMismatch => {
                write!(f, "assignment role must be learner for RL execution")
            }
            Self::AssignmentReplayMismatch => {
                write!(f, "assignment replay bindings do not match the RL workload")
            }
            Self::ContractJobMismatch => write!(f, "rl learner contract does not match the job"),
            Self::MissingReplayIngestion { replay_trace_id } => {
                write!(
                    f,
                    "replay trace {replay_trace_id} is missing a persisted ingestion record"
                )
            }
            Self::ReplayIngestionNotReady {
                replay_trace_id,
                state,
            } => write!(
                f,
                "replay trace {replay_trace_id} ingestion is not ready for admission: {state}"
            ),
            Self::MissingReplayIndex { replay_trace_id } => {
                write!(
                    f,
                    "replay trace {replay_trace_id} is missing a persisted index record"
                )
            }
            Self::ReplayIndexNotReady {
                replay_trace_id,
                state,
            } => write!(
                f,
                "replay trace {replay_trace_id} index is not ready for admission: {state}"
            ),
            Self::MissingReplayActorBinding { replay_trace_id } => write!(
                f,
                "replay trace {replay_trace_id} is missing an explicit actor policy/status binding"
            ),
            Self::InvalidReplayTimestamp(message) => write!(f, "{message}"),
            Self::InvalidReplayWindow(message) => write!(f, "{message}"),
            Self::UnknownReplayTrace(replay_trace_id) => {
                write!(f, "unknown replay trace {replay_trace_id}")
            }
            Self::UnsupportedProvider { provider } => {
                write!(
                    f,
                    "provider {provider} does not support RL learner execution"
                )
            }
            Self::NoActiveRecoveryState => write!(f, "no interrupted RL update is available"),
            Self::RecoveryAborted(message) => write!(f, "{message}"),
            Self::UnsupportedFailoverRole { role } => {
                write!(f, "rl runtime does not support failover role {role:?}")
            }
            Self::MissingReplacementDevice { role } => {
                write!(f, "missing replacement device for failover role {role:?}")
            }
            Self::MissingRecoveryCheckpoint => {
                write!(
                    f,
                    "checkpoint transfer was requested but no durable checkpoint is available"
                )
            }
            Self::ResumeCheckpointMismatch => {
                write!(
                    f,
                    "resume checkpoint does not match the active runtime identity"
                )
            }
            Self::UnsupportedResumeMode { role, resume_mode } => write!(
                f,
                "unsupported resume mode {resume_mode:?} for rl failover role {role:?}"
            ),
            Self::SecurityDenied { action, reason } => {
                write!(f, "runtime security denied {:?}: {:?}", action, reason)
            }
            Self::Backend(message) => write!(f, "{message}"),
        }
    }
}

impl Error for RlRuntimeError {}
