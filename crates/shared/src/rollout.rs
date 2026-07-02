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
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutPrompt {
    pub prompt_id: String,
    pub prompt_text: String,
    pub input_token_count: u32,
    pub max_output_tokens: u32,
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
    pub input_token_count: u32,
    pub output_token_count: u32,
    pub total_token_count: u32,
    pub completion_text: String,
    pub actor_model_version_id: String,
    pub policy_sequence: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward: Option<RewardAttachment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier: Option<VerifierAttachment>,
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
    pub completed_samples: Vec<RolloutSampleTrace>,
    pub emitted_sample_count: u64,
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
}
