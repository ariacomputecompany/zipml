use serde::{Deserialize, Serialize};

use shared::{SensitiveActionAuditEvent, WorkloadKind};

use crate::{
    EvaluationBundle, PreferenceCheckpointState, PreferenceOptimizationMethod, RuntimeCheckpoint,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceExample {
    pub example_id: String,
    pub prompt_text: String,
    pub chosen_text: String,
    pub rejected_text: String,
    pub chosen_logprob_micros: i64,
    pub rejected_logprob_micros: i64,
    pub reference_chosen_logprob_micros: i64,
    pub reference_rejected_logprob_micros: i64,
    pub chosen_token_count: u32,
    pub rejected_token_count: u32,
    pub chosen_is_desirable: bool,
    pub preference_weight_micros: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceWindowBatch {
    pub window_id: String,
    pub examples: Vec<PreferenceExample>,
}

impl PreferenceWindowBatch {
    pub fn pair_count(&self) -> u32 {
        self.examples.len() as u32
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceRuntimeConfig {
    pub publish_metrics_every_windows: u32,
    pub publish_final_metrics: bool,
}

impl Default for PreferenceRuntimeConfig {
    fn default() -> Self {
        Self {
            publish_metrics_every_windows: 1,
            publish_final_metrics: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceMetricPublication {
    pub publication_id: String,
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub method: PreferenceOptimizationMethod,
    pub window_id: String,
    pub optimizer_steps_completed: u64,
    pub windows_committed: u64,
    pub mean_loss_micros: u64,
    pub mean_reward_margin_micros: i64,
    pub chosen_rate_micros: i64,
    pub backend_state_reference: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PreferenceRuntimeMetrics {
    pub windows_started: u64,
    pub windows_committed: u64,
    pub optimizer_steps_completed: u64,
    pub checkpoints_written: u64,
    pub evaluations_emitted: u64,
    pub metric_publications_emitted: u64,
    pub restarts: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceRunReport {
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub method: PreferenceOptimizationMethod,
    pub metrics: PreferenceRuntimeMetrics,
    pub checkpoints: Vec<RuntimeCheckpoint>,
    pub evaluations: Vec<EvaluationBundle>,
    pub metric_publications: Vec<PreferenceMetricPublication>,
    pub final_state: PreferenceCheckpointState,
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}
