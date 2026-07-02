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
    ManageRollout,
    ManageDistributedUpdates,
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
    RolloutSession,
    UpdateGroup,
    RoutingProvenance,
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
    InterruptRollout,
    ApplyWeightRefit,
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
    RolloutControlDenied,
    UpdateGroupAccessDenied,
    NetworkMismatch,
    AttestationExpired,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TeacherModelProviderKind {
    OpenAi,
    Anthropic,
    Google,
    Meta,
    Custom,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSourceKind {
    HumanAuthored,
    TeacherGenerated,
    RepoIngested,
    PublicCorpus,
    ReplayDerived,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PublicationChannelKind {
    InternalRegistry,
    HuggingFace,
    FileExport,
    PartnerDelivery,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LicenseReviewStatus {
    Pending,
    Approved,
    Rejected,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SecretBackendKind {
    Env,
    OsKeychain,
    Vault,
    KmsWrappedFile,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SecretScopeKind {
    Worker,
    Job,
    Publication,
    DatasetIngestion,
    TeacherOrchestration,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SandboxFilesystemMode {
    ReadOnly,
    WorkspaceWrite,
    HostWrite,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SandboxNetworkMode {
    Disabled,
    Allowlisted,
    Full,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GovernedActionKind {
    ShellCommand,
    GitHistoryRewrite,
    GitPush,
    ExternalPublication,
    DatasetRetirement,
    SecretMaterialization,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DestructiveApprovalMode {
    OperatorOnly,
    DualControl,
    AutomatedWithTrace,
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TeacherModelRunProvenance {
    pub teacher_run_id: String,
    pub network_id: String,
    pub job_id: String,
    pub provider: TeacherModelProviderKind,
    pub model_reference: String,
    pub prompt_contract_hash: String,
    pub sampling_config_hash: String,
    pub output_schema_hash: String,
    pub approved_output_license: String,
    pub retained_for_training: bool,
    pub generated_at: String,
}

impl TeacherModelRunProvenance {
    pub fn validate(&self) -> Result<(), String> {
        if self.teacher_run_id.is_empty()
            || self.network_id.is_empty()
            || self.job_id.is_empty()
            || self.model_reference.is_empty()
        {
            return Err("teacher provenance requires stable identity fields".to_string());
        }
        if self.prompt_contract_hash.is_empty()
            || self.sampling_config_hash.is_empty()
            || self.output_schema_hash.is_empty()
        {
            return Err(
                "teacher provenance requires prompt, sampling, and schema hashes".to_string(),
            );
        }
        if self.retained_for_training && self.approved_output_license.is_empty() {
            return Err(
                "teacher provenance retained for training requires an approved output license"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TeacherModelRunProvenanceRecord {
    pub teacher_run_id: String,
    pub network_id: String,
    pub job_id: String,
    pub provider: String,
    pub model_reference: String,
    pub prompt_contract_hash: String,
    pub sampling_config_hash: String,
    pub output_schema_hash: String,
    pub approved_output_license: String,
    pub retained_for_training: bool,
    pub generated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetProvenance {
    pub provenance_id: String,
    pub dataset_shard_id: String,
    pub source_kind: DatasetSourceKind,
    pub source_uri: String,
    pub content_hash: String,
    pub license_label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license_spdx_id: Option<String>,
    pub attribution_required: bool,
    pub contains_pii: bool,
    pub contains_synthetic_data: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub teacher_run_id: Option<String>,
    pub imported_at: String,
}

impl DatasetProvenance {
    pub fn validate(&self) -> Result<(), String> {
        if self.provenance_id.is_empty()
            || self.dataset_shard_id.is_empty()
            || self.source_uri.is_empty()
            || self.content_hash.is_empty()
        {
            return Err(
                "dataset provenance requires stable shard, source, and hash fields".to_string(),
            );
        }
        if self.contains_synthetic_data && self.teacher_run_id.is_none() {
            return Err(
                "synthetic dataset provenance requires a teacher_run_id for auditability"
                    .to_string(),
            );
        }
        if self.attribution_required && self.license_label.is_empty() {
            return Err("attribution-required datasets must declare a license label".to_string());
        }
        if matches!(self.license_spdx_id.as_deref(), Some("")) {
            return Err("license_spdx_id cannot be empty when provided".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetProvenanceRecord {
    pub provenance_id: String,
    pub dataset_shard_id: String,
    pub source_kind: String,
    pub source_uri: String,
    pub content_hash: String,
    pub license_label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license_spdx_id: Option<String>,
    pub attribution_required: bool,
    pub contains_pii: bool,
    pub contains_synthetic_data: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub teacher_run_id: Option<String>,
    pub imported_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactPublicationProvenance {
    pub provenance_id: String,
    pub resource_kind: SecuredResourceKind,
    pub resource_id: String,
    pub publication_channel: PublicationChannelKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_checkpoint_id: Option<String>,
    #[serde(default)]
    pub source_dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub source_replay_trace_ids: Vec<String>,
    pub lineage_hash: String,
    pub license_review_status: LicenseReviewStatus,
    pub published_by_device_id: String,
    pub published_at: String,
}

impl ArtifactPublicationProvenance {
    pub fn validate(&self) -> Result<(), String> {
        let has_lineage_parent = self.source_checkpoint_id.is_some()
            || !self.source_dataset_shard_ids.is_empty()
            || !self.source_replay_trace_ids.is_empty();
        if !has_lineage_parent {
            return Err(
                "artifact publication provenance requires at least one checkpoint, dataset, or replay parent"
                    .to_string(),
            );
        }
        if self.provenance_id.is_empty()
            || self.resource_id.is_empty()
            || self.lineage_hash.is_empty()
            || self.published_by_device_id.is_empty()
        {
            return Err(
                "artifact publication provenance requires stable identity and lineage".to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactPublicationProvenanceRecord {
    pub provenance_id: String,
    pub resource_kind: String,
    pub resource_id: String,
    pub publication_channel: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_checkpoint_id: Option<String>,
    #[serde(default)]
    pub source_dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub source_replay_trace_ids: Vec<String>,
    pub lineage_hash: String,
    pub license_review_status: String,
    pub published_by_device_id: String,
    pub published_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SecretHandlingPolicy {
    pub policy_id: String,
    pub network_id: String,
    pub scope: SecretScopeKind,
    pub backend: SecretBackendKind,
    pub allow_env_injection: bool,
    pub allow_plaintext_persistence: bool,
    pub require_redaction_in_logs: bool,
    pub max_ttl_seconds: u64,
    pub updated_at: String,
}

impl SecretHandlingPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.policy_id.is_empty() || self.network_id.is_empty() {
            return Err("secret handling policy requires stable identity fields".to_string());
        }
        if self.max_ttl_seconds == 0 {
            return Err(
                "secret handling policy must define a positive max_ttl_seconds".to_string(),
            );
        }
        if !self.allow_env_injection && matches!(self.backend, SecretBackendKind::Env) {
            return Err("env-backed secrets require allow_env_injection".to_string());
        }
        if self.allow_plaintext_persistence && self.require_redaction_in_logs {
            return Err(
                "plaintext secret persistence is incompatible with required log redaction"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SecretHandlingPolicyRecord {
    pub policy_id: String,
    pub network_id: String,
    pub scope: String,
    pub backend: String,
    pub allow_env_injection: bool,
    pub allow_plaintext_persistence: bool,
    pub require_redaction_in_logs: bool,
    pub max_ttl_seconds: u64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SandboxPolicy {
    pub policy_id: String,
    pub network_id: String,
    pub workload_kind: WorkloadKind,
    pub filesystem_mode: SandboxFilesystemMode,
    pub network_mode: SandboxNetworkMode,
    pub allow_shell_commands: bool,
    pub allow_git_writes: bool,
    pub allow_binary_execution: bool,
    pub allow_model_publication: bool,
    pub require_audit_trail: bool,
    pub updated_at: String,
}

impl SandboxPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.policy_id.is_empty() || self.network_id.is_empty() {
            return Err("sandbox policy requires stable identity fields".to_string());
        }
        if !self.allow_shell_commands && self.allow_binary_execution {
            return Err("binary execution requires shell command permission".to_string());
        }
        if self.allow_model_publication && matches!(self.network_mode, SandboxNetworkMode::Disabled)
        {
            return Err("model publication requires network access".to_string());
        }
        if matches!(self.filesystem_mode, SandboxFilesystemMode::HostWrite)
            && !self.require_audit_trail
        {
            return Err("host-write sandboxes require an audit trail".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SandboxPolicyRecord {
    pub policy_id: String,
    pub network_id: String,
    pub workload_kind: String,
    pub filesystem_mode: String,
    pub network_mode: String,
    pub allow_shell_commands: bool,
    pub allow_git_writes: bool,
    pub allow_binary_execution: bool,
    pub allow_model_publication: bool,
    pub require_audit_trail: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DestructiveActionPolicy {
    pub policy_id: String,
    pub network_id: String,
    pub action_kind: GovernedActionKind,
    pub approval_mode: DestructiveApprovalMode,
    pub allow_when_worktree_dirty: bool,
    pub allow_force: bool,
    pub require_provenance_reference: bool,
    pub updated_at: String,
}

impl DestructiveActionPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.policy_id.is_empty() || self.network_id.is_empty() {
            return Err("destructive action policy requires stable identity fields".to_string());
        }
        if self.allow_force && matches!(self.approval_mode, DestructiveApprovalMode::OperatorOnly) {
            return Err(
                "forceful destructive actions require dual control or trace automation".to_string(),
            );
        }
        if self.require_provenance_reference
            && matches!(self.action_kind, GovernedActionKind::SecretMaterialization)
        {
            return Err(
                "secret materialization cannot rely on provenance references in place of secret policy"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DestructiveActionPolicyRecord {
    pub policy_id: String,
    pub network_id: String,
    pub action_kind: String,
    pub approval_mode: String,
    pub allow_when_worktree_dirty: bool,
    pub allow_force: bool,
    pub require_provenance_reference: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct RuntimeSecuritySnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker_trust: Option<WorkerTrustRecord>,
    #[serde(default)]
    pub role_policies: Vec<RolePermissionPolicyRecord>,
    #[serde(default)]
    pub artifact_policies: Vec<ArtifactAccessPolicyRecord>,
    #[serde(default)]
    pub peer_policies: Vec<PeerConnectivityPolicyRecord>,
}

pub fn authorize_runtime_request(
    snapshot: &RuntimeSecuritySnapshot,
    request: &AuthorizationRequest,
) -> AuthorizationDecision {
    let Some(principal_device_id) = request.principal_device_id.as_deref() else {
        return denied_decision(
            request,
            AuthorizationDeniedReason::CapabilityMissing,
            Vec::new(),
        );
    };
    let Some(role) = request.role else {
        return denied_decision(
            request,
            AuthorizationDeniedReason::RoleNotPermitted,
            Vec::new(),
        );
    };
    let Some(trust) = snapshot.worker_trust.as_ref() else {
        return denied_decision(
            request,
            AuthorizationDeniedReason::AttestationExpired,
            Vec::new(),
        );
    };
    if trust.device_id != principal_device_id || trust.network_id != request.network_id {
        return denied_decision(
            request,
            AuthorizationDeniedReason::NetworkMismatch,
            Vec::new(),
        );
    }

    let role_label = enum_label(role);
    if !trust
        .allowed_roles
        .iter()
        .any(|allowed| allowed == &role_label)
    {
        return denied_decision(
            request,
            AuthorizationDeniedReason::RoleNotPermitted,
            vec![format!("trust:{}", trust.device_id)],
        );
    }

    if let Some(workload_kind) = request.workload_kind {
        let workload_label = enum_label(workload_kind);
        if !trust
            .allowed_workloads
            .iter()
            .any(|allowed| allowed == &workload_label)
        {
            return denied_decision(
                request,
                AuthorizationDeniedReason::WorkloadNotPermitted,
                vec![format!("trust:{}", trust.device_id)],
            );
        }
    }

    let capability = capability_for_action(request.action);
    let capability_label = enum_label(capability);
    let matched_rule = snapshot.role_policies.iter().find(|rule| {
        rule.network_id == request.network_id
            && rule.role == role_label
            && rule
                .allowed_capabilities
                .iter()
                .any(|allowed| allowed == &capability_label)
            && trust_tier_allows(&trust.trust_tier, &rule.required_trust_tier)
            && match request.workload_kind {
                Some(workload_kind) => {
                    let workload_label = enum_label(workload_kind);
                    rule.allowed_workloads
                        .iter()
                        .any(|allowed| allowed == &workload_label)
                }
                None => true,
            }
    });
    let Some(rule) = matched_rule else {
        return denied_decision(
            request,
            AuthorizationDeniedReason::CapabilityMissing,
            snapshot
                .role_policies
                .iter()
                .map(|rule| rule.rule_id.clone())
                .collect(),
        );
    };

    let mut policy_ids = vec![rule.rule_id.clone()];
    match request.action {
        SensitiveActionKind::ReadArtifact
        | SensitiveActionKind::WriteArtifact
        | SensitiveActionKind::ReadDatasetShard
        | SensitiveActionKind::ReadReplayTrace
        | SensitiveActionKind::InterruptRollout
        | SensitiveActionKind::ApplyWeightRefit => {
            let Some(resource_kind) = request.resource_kind else {
                return denied_decision(
                    request,
                    AuthorizationDeniedReason::CapabilityMissing,
                    policy_ids,
                );
            };
            let Some(resource_id) = request.resource_id.as_deref() else {
                return denied_decision(
                    request,
                    AuthorizationDeniedReason::CapabilityMissing,
                    policy_ids,
                );
            };
            let required_mode = access_mode_for_action(request.action);
            let matched_policy = snapshot.artifact_policies.iter().find(|policy| {
                policy.network_id == request.network_id
                    && policy.resource_kind == enum_label(resource_kind)
                    && policy.resource_id == resource_id
                    && access_mode_allows(&policy.access_mode, required_mode)
                    && (!policy.require_same_network || policy.network_id == trust.network_id)
                    && (!policy.require_trusted_worker || trust.network_id == request.network_id)
                    && (policy.allowed_roles.is_empty()
                        || policy
                            .allowed_roles
                            .iter()
                            .any(|allowed| allowed == &role_label))
                    && (policy.allowed_device_ids.is_empty()
                        || policy
                            .allowed_device_ids
                            .iter()
                            .any(|allowed| allowed == principal_device_id))
            });
            if let Some(policy) = matched_policy {
                policy_ids.push(policy.policy_id.clone());
            } else if request.action == SensitiveActionKind::WriteArtifact
                && trust.allow_untrusted_artifact_write
            {
            } else {
                let denied_reason = match request.action {
                    SensitiveActionKind::ReadArtifact | SensitiveActionKind::WriteArtifact => {
                        AuthorizationDeniedReason::ArtifactAccessDenied
                    }
                    SensitiveActionKind::ReadDatasetShard => {
                        AuthorizationDeniedReason::DatasetAccessDenied
                    }
                    SensitiveActionKind::ReadReplayTrace => {
                        AuthorizationDeniedReason::ReplayAccessDenied
                    }
                    SensitiveActionKind::InterruptRollout => {
                        AuthorizationDeniedReason::RolloutControlDenied
                    }
                    SensitiveActionKind::ApplyWeightRefit => {
                        AuthorizationDeniedReason::UpdateGroupAccessDenied
                    }
                    _ => unreachable!(),
                };
                return denied_decision(
                    request,
                    denied_reason,
                    snapshot
                        .artifact_policies
                        .iter()
                        .filter(|policy| {
                            policy.network_id == request.network_id
                                && request
                                    .resource_kind
                                    .map(|kind| policy.resource_kind == enum_label(kind))
                                    .unwrap_or(false)
                                && request
                                    .resource_id
                                    .as_deref()
                                    .map(|id| policy.resource_id == id)
                                    .unwrap_or(false)
                        })
                        .map(|policy| policy.policy_id.clone())
                        .collect(),
                );
            }
        }
        SensitiveActionKind::ConnectPeer => {
            let Some(target_device_id) = request.target_device_id.as_deref() else {
                return denied_decision(
                    request,
                    AuthorizationDeniedReason::PeerBlocked,
                    policy_ids,
                );
            };
            if let Some(policy) = snapshot.peer_policies.iter().find(|policy| {
                policy.network_id == request.network_id
                    && policy.source_device_id == principal_device_id
                    && policy.target_device_id == target_device_id
                    && policy.disposition == enum_label(PeerPolicyDisposition::Block)
            }) {
                return denied_decision(
                    request,
                    AuthorizationDeniedReason::PeerBlocked,
                    vec![rule.rule_id.clone(), policy.policy_id.clone()],
                );
            }
            if let Some(policy) = snapshot.peer_policies.iter().find(|policy| {
                policy.network_id == request.network_id
                    && policy.source_device_id == principal_device_id
                    && policy.target_device_id == target_device_id
                    && policy.disposition == enum_label(PeerPolicyDisposition::Allow)
            }) {
                policy_ids.push(policy.policy_id.clone());
            } else {
                return denied_decision(
                    request,
                    AuthorizationDeniedReason::PeerBlocked,
                    policy_ids,
                );
            }
        }
        SensitiveActionKind::ClaimRole | SensitiveActionKind::PublishPolicy => {}
    }

    AuthorizationDecision {
        request_id: request.request_id.clone(),
        status: AuthorizationStatus::Allowed,
        denied_reason: None,
        policy_ids,
        audit_required: true,
        expires_at: trust.expires_at.clone(),
    }
}

fn denied_decision(
    request: &AuthorizationRequest,
    denied_reason: AuthorizationDeniedReason,
    policy_ids: Vec<String>,
) -> AuthorizationDecision {
    AuthorizationDecision {
        request_id: request.request_id.clone(),
        status: AuthorizationStatus::Denied,
        denied_reason: Some(denied_reason),
        policy_ids,
        audit_required: true,
        expires_at: None,
    }
}

fn capability_for_action(action: SensitiveActionKind) -> SecurityCapability {
    match action {
        SensitiveActionKind::ClaimRole => SecurityCapability::ClaimRole,
        SensitiveActionKind::ReadArtifact => SecurityCapability::ReadArtifact,
        SensitiveActionKind::WriteArtifact => SecurityCapability::WriteArtifact,
        SensitiveActionKind::ReadDatasetShard => SecurityCapability::ReadDataset,
        SensitiveActionKind::ReadReplayTrace => SecurityCapability::ReadReplay,
        SensitiveActionKind::PublishPolicy => SecurityCapability::PublishPolicy,
        SensitiveActionKind::ConnectPeer => SecurityCapability::ManagePeers,
        SensitiveActionKind::InterruptRollout => SecurityCapability::ManageRollout,
        SensitiveActionKind::ApplyWeightRefit => SecurityCapability::ManageDistributedUpdates,
    }
}

fn access_mode_for_action(action: SensitiveActionKind) -> ArtifactAccessMode {
    match action {
        SensitiveActionKind::ReadArtifact
        | SensitiveActionKind::ReadDatasetShard
        | SensitiveActionKind::ReadReplayTrace => ArtifactAccessMode::Read,
        SensitiveActionKind::WriteArtifact => ArtifactAccessMode::Write,
        SensitiveActionKind::InterruptRollout | SensitiveActionKind::ApplyWeightRefit => {
            ArtifactAccessMode::Admin
        }
        SensitiveActionKind::ClaimRole
        | SensitiveActionKind::PublishPolicy
        | SensitiveActionKind::ConnectPeer => ArtifactAccessMode::Admin,
    }
}

fn access_mode_allows(policy_mode: &str, requested_mode: ArtifactAccessMode) -> bool {
    matches!(
        (policy_mode, requested_mode),
        ("read", ArtifactAccessMode::Read)
            | ("write", ArtifactAccessMode::Write)
            | ("read_write", ArtifactAccessMode::Read)
            | ("read_write", ArtifactAccessMode::Write)
            | ("admin", _)
    )
}

fn trust_tier_allows(actual: &str, required: &str) -> bool {
    fn rank(value: &str) -> Option<u8> {
        match value {
            "restricted" => Some(0),
            "standard" => Some(1),
            "privileged" => Some(2),
            _ => None,
        }
    }

    match (rank(actual), rank(required)) {
        (Some(actual), Some(required)) => actual >= required,
        _ => false,
    }
}

fn enum_label<T: serde::Serialize>(value: T) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(label)) => label,
        Ok(other) => serde_json::to_string(&other).unwrap_or_default(),
        Err(_) => String::new(),
    }
}
