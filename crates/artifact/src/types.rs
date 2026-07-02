use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Display, Formatter};

use zipml_shared::{
    ArtifactCleanupRecord, ArtifactLineageRecord, ArtifactManifestRecord, ArtifactTier,
    ArtifactTierLocationRecord, ArtifactTransferSessionRecord, AuthorizationDeniedReason,
    FailoverDecision, RestoreOperationRecord, ResumeMode, RetentionPolicyRecord, RoleKind,
    RuntimeSecuritySnapshot, SensitiveActionAuditEvent, SensitiveActionKind,
};

#[derive(Debug, Clone)]
pub struct ArtifactRuntimeSeed {
    pub network_id: String,
    pub security: BTreeMap<String, RuntimeSecuritySnapshot>,
    pub inventory: ArtifactRuntimeInventory,
}

#[derive(Debug, Clone)]
pub struct ArtifactRuntimeInventory {
    pub manifest: ArtifactManifestRecord,
    pub tier_locations: Vec<ArtifactTierLocationRecord>,
    pub lineage: Option<ArtifactLineageRecord>,
    pub retention_policies: Vec<RetentionPolicyRecord>,
    pub transfer_sessions: Vec<ArtifactTransferSessionRecord>,
    pub restore_operations: Vec<RestoreOperationRecord>,
}

#[derive(Debug, Clone)]
pub struct ArtifactRunReport {
    pub manifest: ArtifactManifestRecord,
    pub transfer_session: ArtifactTransferSessionRecord,
    pub promoted_tier: Option<ArtifactTier>,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone)]
pub struct RestoreRunReport {
    pub restore_operation: RestoreOperationRecord,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone)]
pub struct ArtifactRetentionReport {
    pub manifest: ArtifactManifestRecord,
    pub demoted_tiers: Vec<ArtifactTier>,
    pub retained_tiers: Vec<ArtifactTier>,
    pub delete_eligible: bool,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone)]
pub struct ArtifactCleanupRunReport {
    pub cleanup_run: ArtifactCleanupRecord,
    pub deleted_artifact: bool,
    pub deleted_lineage: bool,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactRuntimeError {
    UnknownTransferSession(String),
    UnknownRestoreOperation(String),
    SecurityDenied {
        action: SensitiveActionKind,
        reason: AuthorizationDeniedReason,
    },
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
    IntegrityVerificationFailed {
        chunk_id: String,
    },
    MissingTierLocation {
        tier: ArtifactTier,
    },
    NoAvailableTierFallback {
        preferred_tier: ArtifactTier,
    },
    Backend(String),
}

impl Display for ArtifactRuntimeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownTransferSession(transfer_session_id) => {
                write!(f, "unknown transfer session {transfer_session_id}")
            }
            Self::UnknownRestoreOperation(restore_operation_id) => {
                write!(f, "unknown restore operation {restore_operation_id}")
            }
            Self::SecurityDenied { action, reason } => {
                write!(f, "artifact security denied {action:?}: {reason:?}")
            }
            Self::UnsupportedFailoverRole { role } => {
                write!(
                    f,
                    "artifact runtime does not support failover role {role:?}"
                )
            }
            Self::MissingReplacementDevice { role } => {
                write!(f, "missing replacement device for failover role {role:?}")
            }
            Self::UnsupportedResumeMode { role, resume_mode } => write!(
                f,
                "unsupported resume mode {resume_mode:?} for artifact failover role {role:?}"
            ),
            Self::IntegrityVerificationFailed { chunk_id } => {
                write!(f, "integrity verification failed for chunk {chunk_id}")
            }
            Self::MissingTierLocation { tier } => {
                write!(f, "missing artifact tier location for tier {tier:?}")
            }
            Self::NoAvailableTierFallback { preferred_tier } => write!(
                f,
                "no available artifact tier fallback for preferred tier {preferred_tier:?}"
            ),
            Self::Backend(message) => write!(f, "{message}"),
        }
    }
}

impl Error for ArtifactRuntimeError {}

#[derive(Debug, Clone)]
pub struct ActiveFailoverState {
    pub decision: FailoverDecision,
    pub replacement_device_id: String,
}
