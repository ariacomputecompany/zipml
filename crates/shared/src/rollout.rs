use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ActorMode {
    Training,
    EvaluationOnly,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ActorLifecycleState {
    Registering,
    WaitingForPolicy,
    ActivatingPolicy,
    Ready,
    ExecutingRollout,
    WaitingForVerifier,
    EmittingTrace,
    Recovering,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RolloutDeterminismMode {
    BestEffort,
    Deterministic,
    BitwiseDeterministic,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum RolloutMemoryRegion {
    KvCache,
    Weights,
    Activations,
    RoutingCache,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RolloutWeightRefitMethod {
    FromDisk,
    FromTensor,
    FromDistributed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelSyncPhase {
    Pending,
    Applying,
    Active,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelSyncSourceKind {
    PolicyActivation,
    WeightRefit,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSyncStatus {
    pub source_kind: ModelSyncSourceKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publication_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refit_id: Option<String>,
    pub policy_sequence: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<RolloutWeightRefitMethod>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_weight_version_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_weight_version_label: Option<String>,
    pub phase: ModelSyncPhase,
    pub requested_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub propagation_lag_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RolloutRefitStepKind {
    Requested,
    RequestsAborted,
    CacheInvalidated,
    WeightsLoaded,
    ExecutionGraphRecaptured,
    RollbackStarted,
    RolledBack,
    Completed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "source_kind", rename_all = "snake_case")]
pub enum RolloutWeightRefitSource {
    FromDisk {
        storage_uri: String,
        content_hash: String,
    },
    FromTensor {
        tensor_bundle_id: String,
        tensor_count: u32,
    },
    FromDistributed {
        update_group_id: String,
        coordinator_device_id: String,
        participant_device_ids: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutWeightRefitRequest {
    pub refit_id: String,
    pub rollout_session_id: String,
    pub policy_sequence: u64,
    pub target_weight_version_label: String,
    pub policy: RolloutWeightRefitPolicy,
    pub source: RolloutWeightRefitSource,
    pub requested_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutRefitStepPublication {
    pub refit_id: String,
    pub rollout_session_id: String,
    pub actor_device_id: String,
    pub policy_sequence: u64,
    pub method: RolloutWeightRefitMethod,
    pub step_kind: RolloutRefitStepKind,
    pub weight_version_label: String,
    pub requests_aborted: u32,
    pub cache_invalidated: bool,
    pub recaptured_execution_graph: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_descriptor: Option<String>,
    pub emitted_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutWeightRefitOutcome {
    pub refit_id: String,
    pub rollout_session_id: String,
    pub actor_device_id: String,
    pub weight_version_label: String,
    pub method: RolloutWeightRefitMethod,
    pub requests_aborted: u32,
    pub cache_invalidated: bool,
    pub recaptured_execution_graph: bool,
    pub refit_propagation_lag_ms: u64,
    #[serde(default)]
    pub publications: Vec<RolloutRefitStepPublication>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DistributedRolloutWeightRefitOutcome {
    pub refit_id: String,
    pub rollout_session_id: String,
    pub weight_version_label: String,
    pub method: RolloutWeightRefitMethod,
    pub actor_count: u32,
    pub total_requests_aborted: u32,
    pub max_refit_propagation_lag_ms: u64,
    #[serde(default)]
    pub actor_outcomes: Vec<RolloutWeightRefitOutcome>,
    #[serde(default)]
    pub publications: Vec<RolloutRefitStepPublication>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RolloutParityMitigation {
    Reject,
    RequireDeterministicReplay,
    TruncatedImportanceSampling,
    MaskedImportanceSampling,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutEngineControlContract {
    pub pause_generation_supported: bool,
    pub continue_generation_supported: bool,
    pub release_memory_supported: bool,
    pub resume_memory_supported: bool,
    pub requires_idle_for_release: bool,
    pub requires_idle_for_refit: bool,
}

impl Default for RolloutEngineControlContract {
    fn default() -> Self {
        Self {
            pause_generation_supported: true,
            continue_generation_supported: true,
            release_memory_supported: true,
            resume_memory_supported: true,
            requires_idle_for_release: true,
            requires_idle_for_refit: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutWeightRefitPolicy {
    pub method: RolloutWeightRefitMethod,
    pub flush_cache: bool,
    pub abort_all_requests: bool,
    pub keep_paused: bool,
    pub recapture_execution_graph: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub update_group_backend: Option<String>,
}

impl Default for RolloutWeightRefitPolicy {
    fn default() -> Self {
        Self {
            method: RolloutWeightRefitMethod::FromDisk,
            flush_cache: true,
            abort_all_requests: false,
            keep_paused: false,
            recapture_execution_graph: false,
            update_group_backend: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutParityPolicy {
    pub determinism_mode: RolloutDeterminismMode,
    pub precision_recipe: String,
    pub max_logprob_drift_micros: u64,
    pub mitigation: RolloutParityMitigation,
}

impl Default for RolloutParityPolicy {
    fn default() -> Self {
        Self {
            determinism_mode: RolloutDeterminismMode::Deterministic,
            precision_recipe: "bf16".to_string(),
            max_logprob_drift_micros: 0,
            mitigation: RolloutParityMitigation::Reject,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct RolloutRoutingProvenance {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router_contract_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_count: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutLongTailPolicy {
    pub oversubscription_factor_bps: u32,
    pub recycle_partial_rollouts: bool,
    pub allow_postponed_generation: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_timeout_ms: Option<u64>,
}

impl Default for RolloutLongTailPolicy {
    fn default() -> Self {
        Self {
            oversubscription_factor_bps: 10_000,
            recycle_partial_rollouts: true,
            allow_postponed_generation: true,
            stall_timeout_ms: Some(5_000),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolicyPublication {
    pub publication_id: String,
    pub job_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub policy_sequence: u64,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activated_at: Option<String>,
    pub evaluation_only: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_version_label: Option<String>,
    #[serde(default)]
    pub parity_policy: RolloutParityPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutPrompt {
    pub prompt_id: String,
    pub prompt_text: String,
    pub input_token_count: u32,
    pub max_output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutParityMeasurement {
    pub prompt_id: String,
    pub observed_logprob_drift_micros: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutShardSpec {
    pub rollout_shard_id: String,
    pub job_id: String,
    pub rollout_session_id: String,
    pub segment_id: String,
    pub actor_device_id: String,
    pub policy: PolicyPublication,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_model_version_id: Option<String>,
    pub actor_mode: ActorMode,
    #[serde(default)]
    pub engine_control: RolloutEngineControlContract,
    #[serde(default)]
    pub weight_refit: RolloutWeightRefitPolicy,
    #[serde(default)]
    pub parity_policy: RolloutParityPolicy,
    #[serde(default)]
    pub routing_provenance: RolloutRoutingProvenance,
    #[serde(default)]
    pub long_tail: RolloutLongTailPolicy,
    #[serde(default)]
    pub prompts: Vec<RolloutPrompt>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RewardAttachment {
    pub reward_model_version_id: String,
    pub score_micros: i64,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerifierAttachment {
    pub verifier_model_version_id: String,
    pub verdict: String,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutSampleTrace {
    pub prompt_id: String,
    pub prompt_text: String,
    pub input_token_count: u32,
    #[serde(default)]
    pub completion_token_ids: Vec<u32>,
    pub output_token_count: u32,
    pub total_token_count: u32,
    pub completion_text: String,
    pub actor_model_version_id: String,
    pub policy_sequence: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy_logprob_micros: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_logprob_micros: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward: Option<RewardAttachment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier: Option<VerifierAttachment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_logprob_drift_micros: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutTraceEnvelope {
    pub replay_trace_id: String,
    pub rollout_shard_id: String,
    pub job_id: String,
    pub rollout_session_id: String,
    pub actor_device_id: String,
    pub actor_mode: ActorMode,
    pub actor_model_version_id: String,
    pub policy_sequence: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_model_version_id: Option<String>,
    pub rollout_engine_id: String,
    pub rollout_backend: String,
    pub rollout_backend_version: String,
    pub precision_recipe: String,
    pub determinism_mode: RolloutDeterminismMode,
    pub max_logprob_drift_micros: u64,
    pub parity_mitigation: RolloutParityMitigation,
    #[serde(default)]
    pub routing_provenance: RolloutRoutingProvenance,
    pub sample_count: u64,
    pub token_count: u64,
    pub started_at: String,
    pub completed_at: String,
    #[serde(default)]
    pub samples: Vec<RolloutSampleTrace>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutRecoveryPoint {
    pub rollout_shard_id: String,
    pub policy_sequence: u64,
    #[serde(default)]
    pub completed_prompt_ids: Vec<String>,
    #[serde(default)]
    pub pending_prompt_ids: Vec<String>,
    #[serde(default)]
    pub completed_samples: Vec<RolloutSampleTrace>,
    pub emitted_sample_count: u64,
    pub paused_sample_count: u64,
    pub recycled_sample_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_token: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutTelemetry {
    pub actor_device_id: String,
    pub rollout_shard_id: String,
    pub batch_count: u32,
    pub sample_count: u32,
    pub token_count: u64,
    pub actor_compute_ms: u64,
    pub reward_latency_ms: u64,
    pub verifier_latency_ms: u64,
    pub wall_time_ms: u64,
    pub samples_per_second_micros: u64,
    pub tokens_per_second_micros: u64,
    pub stale_policy_events: u32,
    pub version_skew_events: u32,
    pub slow_verifier_batches: u32,
    pub parity_drift_rejections: u32,
    pub paused_requests: u32,
    pub resumed_requests: u32,
    pub recycled_trajectories: u32,
    pub route_instability_events: u32,
    pub refit_propagation_lag_ms: u64,
    pub max_observed_logprob_drift_micros: u64,
}
