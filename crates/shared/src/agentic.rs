use serde::{Deserialize, Serialize};

use crate::data::ReplayDedupScope;
use crate::runtime::{RoleKind, WorkloadKind};
use crate::security::{TrustTier, WorkerAttestationMode};
use crate::transport::TransportTrafficClass;
use crate::verification::{GateStatus, ReadinessGateKind, ReleaseStage};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgenticGateKind {
    RolloutEnvironmentCoupling,
    SyntheticDataReadiness,
    RewardVerifierConsistency,
    TransportCapacity,
    SandboxPolicy,
    TrustCoverage,
    VerificationCoverage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticSyntheticDataPolicy {
    pub minimum_dataset_shards: u32,
    pub minimum_replay_traces: u32,
    pub require_indexed_replay: bool,
    pub require_integrity_verified_replay: bool,
    pub dedup_scope: ReplayDedupScope,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticRewardVerifierPolicy {
    pub require_reward_model: bool,
    pub require_verifier_model: bool,
    pub require_uniform_reward_model_version: bool,
    pub require_uniform_verifier_model_version: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticTransportContract {
    #[serde(default)]
    pub required_traffic_classes: Vec<TransportTrafficClass>,
    pub require_direct_rollout_path: bool,
    pub allow_checkpoint_relay_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticSandboxPolicy {
    pub minimum_trust_tier: TrustTier,
    pub required_attestation: WorkerAttestationMode,
    pub require_role_authorization: bool,
    pub require_audit_trail: bool,
    pub allow_untrusted_artifact_write: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticVerificationContract {
    pub release_stage: ReleaseStage,
    #[serde(default)]
    pub required_gates: Vec<ReadinessGateKind>,
    pub require_host_backed_trace: bool,
    pub require_failure_injection: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticTrainingStackContract {
    pub contract_version: u32,
    pub workload_kind: WorkloadKind,
    #[serde(default)]
    pub required_roles: Vec<RoleKind>,
    pub synthetic_data: AgenticSyntheticDataPolicy,
    pub reward_verifier: AgenticRewardVerifierPolicy,
    pub transport: AgenticTransportContract,
    pub sandbox: AgenticSandboxPolicy,
    pub verification: AgenticVerificationContract,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticRoleCoverageStatus {
    pub role: RoleKind,
    pub registered_workers: u32,
    pub online_workers: u32,
    pub trusted_workers: u32,
    pub attested_workers: u32,
    pub authorized_workers: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticReplayStatus {
    pub dataset_shard_count: u32,
    pub replay_trace_count: u32,
    pub indexed_replay_trace_count: u32,
    pub integrity_verified_replay_count: u32,
    #[serde(default)]
    pub reward_model_version_ids: Vec<String>,
    #[serde(default)]
    pub verifier_model_version_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticGateResult {
    pub gate: AgenticGateKind,
    pub status: GateStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgenticTrainingStatusResponse {
    pub success: bool,
    pub job_id: String,
    pub network_id: String,
    pub workload_kind: WorkloadKind,
    pub contract_version: u32,
    #[serde(default)]
    pub required_roles: Vec<RoleKind>,
    #[serde(default)]
    pub role_coverage: Vec<AgenticRoleCoverageStatus>,
    pub replay_status: AgenticReplayStatus,
    #[serde(default)]
    pub gate_results: Vec<AgenticGateResult>,
    pub observed_at: String,
}

pub fn canonical_agentic_training_stack_contracts() -> Vec<AgenticTrainingStackContract> {
    vec![
        AgenticTrainingStackContract {
            contract_version: 1,
            workload_kind: WorkloadKind::RlRollout,
            required_roles: vec![
                RoleKind::Actor,
                RoleKind::Environment,
                RoleKind::Verifier,
                RoleKind::Aggregator,
            ],
            synthetic_data: AgenticSyntheticDataPolicy {
                minimum_dataset_shards: 0,
                minimum_replay_traces: 1,
                require_indexed_replay: true,
                require_integrity_verified_replay: true,
                dedup_scope: ReplayDedupScope::PolicyScoped,
            },
            reward_verifier: AgenticRewardVerifierPolicy {
                require_reward_model: false,
                require_verifier_model: true,
                require_uniform_reward_model_version: true,
                require_uniform_verifier_model_version: true,
            },
            transport: AgenticTransportContract {
                required_traffic_classes: vec![
                    TransportTrafficClass::Control,
                    TransportTrafficClass::Rollout,
                    TransportTrafficClass::Evaluation,
                    TransportTrafficClass::Checkpoint,
                ],
                require_direct_rollout_path: true,
                allow_checkpoint_relay_fallback: true,
            },
            sandbox: AgenticSandboxPolicy {
                minimum_trust_tier: TrustTier::Standard,
                required_attestation: WorkerAttestationMode::SignedHeartbeat,
                require_role_authorization: true,
                require_audit_trail: true,
                allow_untrusted_artifact_write: false,
            },
            verification: AgenticVerificationContract {
                release_stage: ReleaseStage::PreMerge,
                required_gates: vec![
                    ReadinessGateKind::DeterministicScenarioSuite,
                    ReadinessGateKind::TraceCaptureAndReplay,
                    ReadinessGateKind::HostBackedEndToEnd,
                    ReadinessGateKind::FailureInjectionRecovery,
                    ReadinessGateKind::MixedProviderValidation,
                ],
                require_host_backed_trace: true,
                require_failure_injection: true,
            },
        },
        AgenticTrainingStackContract {
            contract_version: 1,
            workload_kind: WorkloadKind::RlLearn,
            required_roles: vec![RoleKind::Learner, RoleKind::Actor, RoleKind::Verifier],
            synthetic_data: AgenticSyntheticDataPolicy {
                minimum_dataset_shards: 0,
                minimum_replay_traces: 1,
                require_indexed_replay: true,
                require_integrity_verified_replay: true,
                dedup_scope: ReplayDedupScope::PolicyScoped,
            },
            reward_verifier: AgenticRewardVerifierPolicy {
                require_reward_model: false,
                require_verifier_model: true,
                require_uniform_reward_model_version: true,
                require_uniform_verifier_model_version: true,
            },
            transport: AgenticTransportContract {
                required_traffic_classes: vec![
                    TransportTrafficClass::Control,
                    TransportTrafficClass::Rollout,
                    TransportTrafficClass::Replay,
                    TransportTrafficClass::ModelSync,
                    TransportTrafficClass::Checkpoint,
                ],
                require_direct_rollout_path: true,
                allow_checkpoint_relay_fallback: true,
            },
            sandbox: AgenticSandboxPolicy {
                minimum_trust_tier: TrustTier::Standard,
                required_attestation: WorkerAttestationMode::SignedHeartbeat,
                require_role_authorization: true,
                require_audit_trail: true,
                allow_untrusted_artifact_write: false,
            },
            verification: AgenticVerificationContract {
                release_stage: ReleaseStage::PreMerge,
                required_gates: vec![
                    ReadinessGateKind::DeterministicScenarioSuite,
                    ReadinessGateKind::TraceCaptureAndReplay,
                    ReadinessGateKind::HostBackedEndToEnd,
                    ReadinessGateKind::FailureInjectionRecovery,
                    ReadinessGateKind::MixedProviderValidation,
                ],
                require_host_backed_trace: true,
                require_failure_injection: true,
            },
        },
    ]
}

pub fn canonical_agentic_training_stack_contract(
    workload_kind: WorkloadKind,
) -> Option<AgenticTrainingStackContract> {
    canonical_agentic_training_stack_contracts()
        .into_iter()
        .find(|contract| contract.workload_kind == workload_kind)
}
