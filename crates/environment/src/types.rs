use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Display, Formatter};

use zipml_shared::{
    AuthorizationDeniedReason, EnvironmentRecoveryPolicy, EnvironmentRoleContract,
    EnvironmentWorker, ObservationActionTraceBinding, ResumeMode, RoleKind,
    RuntimeSecuritySnapshot, SensitiveActionAuditEvent, SensitiveActionKind,
    SimulationThroughputTelemetry, VectorizedEnvironmentInterface, WorkloadKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvironmentRuntimeConfig {
    pub max_bindings_per_tick_per_worker: u32,
}

impl Default for EnvironmentRuntimeConfig {
    fn default() -> Self {
        Self {
            max_bindings_per_tick_per_worker: u32::MAX,
        }
    }
}

impl EnvironmentRuntimeConfig {
    pub fn validate(self) -> Result<Self, EnvironmentRuntimeError> {
        if self.max_bindings_per_tick_per_worker == 0 {
            return Err(EnvironmentRuntimeError::InvalidConfig(
                "max_bindings_per_tick_per_worker must be positive".to_string(),
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub struct EnvironmentRuntimeIdentity {
    pub network_id: String,
    pub contract: EnvironmentRoleContract,
    pub interface: VectorizedEnvironmentInterface,
    pub recovery_policy: EnvironmentRecoveryPolicy,
    pub security: BTreeMap<String, RuntimeSecuritySnapshot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentRunReport {
    pub workload_kind: WorkloadKind,
    pub telemetry: SimulationThroughputTelemetry,
    pub workers: Vec<EnvironmentWorker>,
    pub bindings: Vec<ObservationActionTraceBinding>,
    pub degraded: bool,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvironmentRuntimeError {
    InvalidConfig(String),
    SecurityDenied {
        action: SensitiveActionKind,
        reason: AuthorizationDeniedReason,
    },
    InvalidContractRole(RoleKind),
    InvalidWorkerRole(RoleKind),
    WorkerContractMismatch(String),
    UnknownWorker(String),
    UnsupportedFailoverRole {
        role: RoleKind,
    },
    MissingReplacementDevice {
        role: RoleKind,
    },
    UnsupportedResumeMode {
        role: RoleKind,
        resume_mode: ResumeMode,
    },
    Backend(String),
}

impl Display for EnvironmentRuntimeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "{message}"),
            Self::SecurityDenied { action, reason } => {
                write!(f, "environment security denied {action:?}: {reason:?}")
            }
            Self::InvalidContractRole(role) => {
                write!(
                    f,
                    "environment runtime requires environment role, got {role:?}"
                )
            }
            Self::InvalidWorkerRole(role) => {
                write!(
                    f,
                    "environment worker must use environment role, got {role:?}"
                )
            }
            Self::WorkerContractMismatch(worker_id) => {
                write!(
                    f,
                    "environment worker {worker_id} does not match the active contract"
                )
            }
            Self::UnknownWorker(worker_id) => write!(f, "unknown environment worker {worker_id}"),
            Self::UnsupportedFailoverRole { role } => {
                write!(
                    f,
                    "environment runtime does not support failover role {role:?}"
                )
            }
            Self::MissingReplacementDevice { role } => {
                write!(f, "missing replacement device for failover role {role:?}")
            }
            Self::UnsupportedResumeMode { role, resume_mode } => write!(
                f,
                "unsupported resume mode {resume_mode:?} for environment failover role {role:?}"
            ),
            Self::Backend(message) => write!(f, "{message}"),
        }
    }
}

impl Error for EnvironmentRuntimeError {}
