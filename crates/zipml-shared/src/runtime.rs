use serde::{Deserialize, Serialize};

use crate::connectivity::{DeviceConnectivityState, DirectPeerCandidate, PeerPunchPlan};
use crate::provider::{BackendContractDescriptor, ProviderCompatibilityClass};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeMode {
    FitFirst,
    ThroughputFirst,
    LatencyFirst,
    ResilientEdge,
    SyncTrain,
    AsyncTrain,
}

impl Default for RuntimeMode {
    fn default() -> Self {
        Self::ThroughputFirst
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadKind {
    Sft,
    AdapterSft,
    Dpo,
    Orpo,
    OnlineDpo,
    RewardModel,
    RlRollout,
    RlLearn,
    Evaluation,
    SyncTrain,
    AsyncTrain,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProgressEventKind {
    SegmentPrepared,
    BatchProgress,
    RolloutStep,
    LearnerStep,
    EvaluationComplete,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum RoleKind {
    Learner,
    Actor,
    ReferenceModel,
    RewardModel,
    Verifier,
    Environment,
    Aggregator,
    CheckpointStore,
    DatasetCache,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkClaimMode {
    Any,
    Rollout,
    Learner,
    Evaluation,
}

impl Default for WorkClaimMode {
    fn default() -> Self {
        Self::Any
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportCapabilityTier {
    RelayFallback,
    DirectTcp,
    DirectPreferred,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionIslandClass {
    UniformModelPod,
    ProviderHomogeneousFastPod,
    ProviderHeterogeneousPortablePod,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProtocolClass {
    UniformModelRing,
    ProviderHomogeneousFastRing,
    ProviderHeterogeneousPortableRing,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactShard {
    pub artifact_family: String,
    pub shard_key: String,
    pub estimated_memory: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExecutionGroupMember {
    pub device_id: String,
    pub peer_id: String,
    pub ring_position: u32,
    pub status: String,
    pub contributed_memory: u64,
    pub artifact_shard: ArtifactShard,
    pub shard_worker_position: u32,
    pub shard_total_workers: u32,
    pub left_neighbor: String,
    pub right_neighbor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connectivity_state: Option<DeviceConnectivityState>,
    #[serde(default)]
    pub listen_addrs: Vec<String>,
    #[serde(default)]
    pub direct_candidates: Vec<DirectPeerCandidate>,
    pub assigned_capacity_units: u32,
    pub backend_contract: BackendContractDescriptor,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub throughput_multiplier: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_tokens_per_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_deferred_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_fill_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instability_score: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoleGroup {
    pub group_id: String,
    pub execution_island_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub model_family: String,
    pub compatibility_class: ProviderCompatibilityClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_contract_hash: Option<String>,
    pub fast_path_eligible: bool,
    pub protocol_class: ExecutionProtocolClass,
    pub island_class: ExecutionIslandClass,
    pub transport_tier: TransportCapabilityTier,
    pub total_capacity_units: u32,
    pub members: Vec<ExecutionGroupMember>,
    #[serde(default)]
    pub peer_punch_plans: Vec<PeerPunchPlan>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AuxiliaryGroup {
    pub group_id: String,
    pub execution_island_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub model_family: String,
    pub compatibility_class: ProviderCompatibilityClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_contract_hash: Option<String>,
    pub fast_path_eligible: bool,
    pub protocol_class: ExecutionProtocolClass,
    pub island_class: ExecutionIslandClass,
    pub transport_tier: TransportCapabilityTier,
    pub total_capacity_units: u32,
    pub members: Vec<ExecutionGroupMember>,
    #[serde(default)]
    pub peer_punch_plans: Vec<PeerPunchPlan>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkSegment {
    pub segment_id: String,
    pub session_id: String,
    pub role_group_id: String,
    pub execution_island_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub model_version_id: String,
    pub dataset_shard_ids: Vec<String>,
    pub replay_trace_ids: Vec<String>,
    pub participant_device_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExecutionPlan {
    pub plan_id: String,
    #[serde(default)]
    pub runtime_mode: RuntimeMode,
    pub role_groups: Vec<RoleGroup>,
    #[serde(default)]
    pub auxiliary_groups: Vec<AuxiliaryGroup>,
    pub segments: Vec<WorkSegment>,
    pub initial_segment_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoleAssignment {
    pub assignment_id: String,
    pub job_id: String,
    pub network_id: String,
    pub device_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub execution_plan: ExecutionPlan,
    pub active_segment: WorkSegment,
}
