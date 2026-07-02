use serde::{Deserialize, Serialize};

use crate::runtime::WorkloadKind;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PreferenceOptimizationMethod {
    Dpo,
    Orpo,
    Kto,
    OnlineDpo,
}

impl PreferenceOptimizationMethod {
    pub fn workload_kind(self) -> WorkloadKind {
        match self {
            Self::Dpo => WorkloadKind::Dpo,
            Self::Orpo => WorkloadKind::Orpo,
            Self::Kto => WorkloadKind::Kto,
            Self::OnlineDpo => WorkloadKind::OnlineDpo,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PreferenceShardSourceKind {
    OfflineDataset,
    ReplayTrace,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceVersionBinding {
    pub binding_id: String,
    pub policy_model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy_adapter_version_id: Option<String>,
    pub policy_publication_id: String,
    pub policy_generation: u64,
    pub reference_model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_adapter_version_id: Option<String>,
    pub reference_publication_id: String,
    pub reference_generation: u64,
    pub bound_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceShard {
    pub preference_shard_id: String,
    pub source_kind: PreferenceShardSourceKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_shard_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_trace_id: Option<String>,
    pub pair_count: u64,
    pub sequence_number: u32,
    pub content_hash: String,
    pub storage_uri: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceWindowContract {
    pub window_id: String,
    pub preference_shard_id: String,
    pub workload_kind: WorkloadKind,
    pub sequence_number: u32,
    pub pair_offset: u64,
    pub pair_count: u32,
    pub accumulation_slot: u32,
    pub binding_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceWorkloadContract {
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub method: PreferenceOptimizationMethod,
    pub version_binding: PreferenceVersionBinding,
    #[serde(default)]
    pub preference_shards: Vec<PreferenceShard>,
    pub target_pairs_per_window: u32,
    pub gradient_accumulation_steps: u32,
    pub checkpoint_interval_windows: u32,
    pub evaluation_interval_windows: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_online_pair_skew: Option<u32>,
}

impl PreferenceWorkloadContract {
    pub fn validate(&self) -> Result<(), String> {
        if self.workload_kind != self.method.workload_kind() {
            return Err("workload_kind must match preference optimization method".to_string());
        }
        if self.preference_shards.is_empty() {
            return Err("preference workload requires at least one shard".to_string());
        }
        if self.target_pairs_per_window == 0 {
            return Err("target_pairs_per_window must be positive".to_string());
        }
        if self.gradient_accumulation_steps == 0 {
            return Err("gradient_accumulation_steps must be positive".to_string());
        }
        if self.checkpoint_interval_windows == 0 {
            return Err("checkpoint_interval_windows must be positive".to_string());
        }
        if self.evaluation_interval_windows == 0 {
            return Err("evaluation_interval_windows must be positive".to_string());
        }
        for shard in &self.preference_shards {
            match shard.source_kind {
                PreferenceShardSourceKind::OfflineDataset if shard.dataset_shard_id.is_none() => {
                    return Err("offline_dataset shards require dataset_shard_id".to_string());
                }
                PreferenceShardSourceKind::ReplayTrace if shard.replay_trace_id.is_none() => {
                    return Err("replay_trace shards require replay_trace_id".to_string());
                }
                _ => {}
            }
            if shard.pair_count == 0 {
                return Err("preference shards must contain at least one pair".to_string());
            }
        }
        if self.method == PreferenceOptimizationMethod::OnlineDpo
            && self.max_online_pair_skew.is_none()
        {
            return Err("online_dpo requires max_online_pair_skew".to_string());
        }
        Ok(())
    }
}
