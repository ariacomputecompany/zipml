use serde::{Deserialize, Serialize};

use crate::runtime::{RoleKind, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum TrustTier {
    Restricted,
    Standard,
    Privileged,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerAttestationMode {
    KeyPinned,
    MutualTls,
    SignedHeartbeat,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SecurityCapability {
    ClaimRole,
    PublishPolicy,
    ReadArtifact,
    WriteArtifact,
    ReadDataset,
    ReadReplay,
    ManagePeers,
    ReadAudit,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SecuredResourceKind {
    ModelVersion,
    AdapterVersion,
    DatasetShard,
    ReplayTrace,
    Checkpoint,
    PolicyDocument,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactAccessMode {
    Read,
    Write,
    ReadWrite,
    Admin,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PeerPolicyDisposition {
    Allow,
    Block,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PeerPolicyDirection {
    OneWay,
    Bidirectional,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PolicyScope {
    Network,
    Pool,
    Job,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SensitiveActionKind {
    ClaimRole,
    ReadArtifact,
    WriteArtifact,
    ReadDatasetShard,
    ReadReplayTrace,
    PublishPolicy,
    ConnectPeer,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AuthorizationStatus {
    Allowed,
    Denied,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AuthorizationDeniedReason {
    RoleNotPermitted,
    CapabilityMissing,
    TrustTierTooLow,
    WorkloadNotPermitted,
    ArtifactAccessDenied,
    DatasetAccessDenied,
    ReplayAccessDenied,
    PeerBlocked,
    PolicyPublicationDenied,
    NetworkMismatch,
    AttestationExpired,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerTrustProfile {
    pub device_id: String,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_id: Option<String>,
    pub trust_tier: TrustTier,
    pub attestation_mode: WorkerAttestationMode,
    #[serde(default)]
    pub allowed_roles: Vec<RoleKind>,
    #[serde(default)]
    pub allowed_workloads: Vec<WorkloadKind>,
    pub allow_public_peering: bool,
    pub allow_untrusted_artifact_write: bool,
    pub verified_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerTrustRecord {
    pub device_id: String,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_id: Option<String>,
    pub trust_tier: String,
    pub attestation_mode: String,
    pub allow_public_peering: bool,
    pub allow_untrusted_artifact_write: bool,
    #[serde(default)]
    pub allowed_roles: Vec<String>,
    #[serde(default)]
    pub allowed_workloads: Vec<String>,
    pub verified_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolePermissionRule {
    pub rule_id: String,
    pub network_id: String,
    pub role: RoleKind,
    #[serde(default)]
    pub allowed_capabilities: Vec<SecurityCapability>,
    pub required_trust_tier: TrustTier,
    #[serde(default)]
    pub allowed_workloads: Vec<WorkloadKind>,
    pub allow_cross_pool_claims: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolePermissionPolicyRecord {
    pub rule_id: String,
    pub network_id: String,
    pub role: String,
    #[serde(default)]
    pub allowed_capabilities: Vec<String>,
    pub required_trust_tier: String,
    #[serde(default)]
    pub allowed_workloads: Vec<String>,
    pub allow_cross_pool_claims: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactAccessPolicy {
    pub policy_id: String,
    pub network_id: String,
    pub resource_kind: SecuredResourceKind,
    pub resource_id: String,
    pub access_mode: ArtifactAccessMode,
    #[serde(default)]
    pub allowed_roles: Vec<RoleKind>,
    #[serde(default)]
    pub allowed_device_ids: Vec<String>,
    #[serde(default)]
    pub allowed_job_ids: Vec<String>,
    pub require_same_network: bool,
    pub require_trusted_worker: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactAccessPolicyRecord {
    pub policy_id: String,
    pub network_id: String,
    pub resource_kind: String,
    pub resource_id: String,
    pub access_mode: String,
    #[serde(default)]
    pub allowed_roles: Vec<String>,
    #[serde(default)]
    pub allowed_device_ids: Vec<String>,
    #[serde(default)]
    pub allowed_job_ids: Vec<String>,
    pub require_same_network: bool,
    pub require_trusted_worker: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolicyPublicationAuthorization {
    pub authorization_id: String,
    pub network_id: String,
    pub publisher_user_id: String,
    pub scope: PolicyScope,
    pub policy_hash: String,
    #[serde(default)]
    pub authorized_roles: Vec<RoleKind>,
    pub requires_dual_control: bool,
    pub authorized_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolicyPublicationAuthorizationRecord {
    pub authorization_id: String,
    pub network_id: String,
    pub publisher_user_id: String,
    pub scope: String,
    pub policy_hash: String,
    #[serde(default)]
    pub authorized_roles: Vec<String>,
    pub requires_dual_control: bool,
    pub authorized_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerConnectivityPolicy {
    pub policy_id: String,
    pub network_id: String,
    pub source_device_id: String,
    pub target_device_id: String,
    pub direction: PeerPolicyDirection,
    pub disposition: PeerPolicyDisposition,
    pub reason: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerConnectivityPolicyRecord {
    pub policy_id: String,
    pub network_id: String,
    pub source_device_id: String,
    pub target_device_id: String,
    pub direction: String,
    pub disposition: String,
    pub reason: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuthorizationRequest {
    pub request_id: String,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub principal_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub principal_user_id: Option<String>,
    pub action: SensitiveActionKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<RoleKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workload_kind: Option<WorkloadKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_kind: Option<SecuredResourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_device_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuthorizationDecision {
    pub request_id: String,
    pub status: AuthorizationStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub denied_reason: Option<AuthorizationDeniedReason>,
    #[serde(default)]
    pub policy_ids: Vec<String>,
    pub audit_required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SensitiveActionAuditEvent {
    pub audit_id: String,
    pub network_id: String,
    pub action: SensitiveActionKind,
    pub status: AuthorizationStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub principal_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub principal_user_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<RoleKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workload_kind: Option<WorkloadKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_kind: Option<SecuredResourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_device_id: Option<String>,
    #[serde(default)]
    pub policy_ids: Vec<String>,
    pub occurred_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SensitiveActionAuditEventRecord {
    pub audit_id: String,
    pub network_id: String,
    pub action: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub principal_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub principal_user_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    #[serde(default)]
    pub policy_ids: Vec<String>,
    pub occurred_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}
