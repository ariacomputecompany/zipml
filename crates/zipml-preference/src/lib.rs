use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use zipml_shared::{
    ArtifactTier, CheckpointRecord, EvaluationResult, PreferenceOptimizationMethod,
    PreferenceShard, PreferenceShardSourceKind, PreferenceVersionBinding, PreferenceWindowContract,
    PreferenceWorkloadContract, TrainingJob, WorkloadKind,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreferenceRuntimeError {
    InvalidContract(String),
    InvalidJob(String),
    StalePolicyVersion {
        expected_publication_id: String,
        observed_publication_id: String,
    },
    StaleReferenceVersion {
        expected_publication_id: String,
        observed_publication_id: String,
    },
    OnlineBatchSkew {
        sequence_number: u32,
        min_pairs: u64,
        max_pairs: u64,
        allowed_skew: u32,
    },
    CheckpointMismatch(String),
    WindowOrderViolation {
        expected_window_id: String,
        observed_window_id: String,
    },
    UnknownWindow(String),
    SessionComplete,
}

impl std::fmt::Display for PreferenceRuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidContract(message) | Self::InvalidJob(message) => write!(f, "{message}"),
            Self::StalePolicyVersion {
                expected_publication_id,
                observed_publication_id,
            } => write!(
                f,
                "policy publication changed from {expected_publication_id} to {observed_publication_id}"
            ),
            Self::StaleReferenceVersion {
                expected_publication_id,
                observed_publication_id,
            } => write!(
                f,
                "reference publication changed from {expected_publication_id} to {observed_publication_id}"
            ),
            Self::OnlineBatchSkew {
                sequence_number,
                min_pairs,
                max_pairs,
                allowed_skew,
            } => write!(
                f,
                "online batch skew exceeded for sequence {sequence_number}: min={min_pairs}, max={max_pairs}, allowed={allowed_skew}"
            ),
            Self::CheckpointMismatch(message) => write!(f, "{message}"),
            Self::WindowOrderViolation {
                expected_window_id,
                observed_window_id,
            } => write!(
                f,
                "window order violation: expected {expected_window_id}, observed {observed_window_id}"
            ),
            Self::UnknownWindow(window_id) => write!(f, "unknown window {window_id}"),
            Self::SessionComplete => write!(f, "session already complete"),
        }
    }
}

impl std::error::Error for PreferenceRuntimeError {}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PublicationSnapshot {
    pub publication_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub generation: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceSessionSeed {
    pub job: TrainingJob,
    pub contract: PreferenceWorkloadContract,
    pub active_policy: PublicationSnapshot,
    pub active_reference: PublicationSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreparedPreferenceStep {
    pub window: PreferenceWindowContract,
    pub binding: PreferenceVersionBinding,
    pub optimizer_step_on_commit: u64,
    pub source_kind: PreferenceShardSourceKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceWindowResult {
    pub window_id: String,
    pub pair_count: u32,
    pub chosen_wins: u32,
    pub loss_micros: u64,
    pub reward_margin_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceCheckpointState {
    pub binding_id: String,
    pub next_window_index: usize,
    pub windows_committed: u64,
    pub pairs_consumed: u64,
    pub optimizer_steps: u64,
    pub running_loss_micros: u128,
    pub running_margin_micros: i128,
    pub chosen_wins: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeCheckpoint {
    pub checkpoint_record: CheckpointRecord,
    pub runtime_state: PreferenceCheckpointState,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EvaluationBundle {
    pub result: EvaluationResult,
    pub windows_committed: u64,
    pub pairs_evaluated: u64,
    pub mean_loss_micros: u64,
    pub mean_reward_margin_micros: i64,
    pub chosen_rate_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CommitOutcome {
    pub optimizer_steps: u64,
    pub windows_committed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<RuntimeCheckpoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<EvaluationBundle>,
    pub session_complete: bool,
}

#[derive(Debug, Clone)]
pub struct PreferenceSession {
    seed: PreferenceSessionSeed,
    windows: Vec<PreferenceWindowContract>,
    shard_lookup: BTreeMap<String, PreferenceShard>,
    state: PreferenceCheckpointState,
}

impl PreferenceSession {
    pub fn open(seed: PreferenceSessionSeed) -> Result<Self, PreferenceRuntimeError> {
        validate_job(&seed.job, &seed.contract)?;
        seed.contract
            .validate()
            .map_err(PreferenceRuntimeError::InvalidContract)?;
        validate_binding(
            &seed.contract.version_binding,
            &seed.active_policy,
            &seed.active_reference,
        )?;
        let windows = form_windows(&seed.contract)?;
        let shard_lookup = seed
            .contract
            .preference_shards
            .iter()
            .cloned()
            .map(|shard| (shard.preference_shard_id.clone(), shard))
            .collect();
        let binding_id = seed.contract.version_binding.binding_id.clone();

        Ok(Self {
            seed,
            windows,
            shard_lookup,
            state: PreferenceCheckpointState {
                binding_id,
                next_window_index: 0,
                windows_committed: 0,
                pairs_consumed: 0,
                optimizer_steps: 0,
                running_loss_micros: 0,
                running_margin_micros: 0,
                chosen_wins: 0,
            },
        })
    }

    pub fn restore(
        seed: PreferenceSessionSeed,
        checkpoint: RuntimeCheckpoint,
    ) -> Result<Self, PreferenceRuntimeError> {
        let session = Self::open(seed)?;
        if checkpoint.runtime_state.binding_id != session.seed.contract.version_binding.binding_id {
            return Err(PreferenceRuntimeError::CheckpointMismatch(
                "checkpoint binding_id does not match current preference binding".to_string(),
            ));
        }
        if checkpoint.runtime_state.next_window_index > session.windows.len() {
            return Err(PreferenceRuntimeError::CheckpointMismatch(
                "checkpoint next_window_index exceeds planned windows".to_string(),
            ));
        }

        Ok(Self {
            state: checkpoint.runtime_state,
            ..session
        })
    }

    pub fn prepare_next_step(
        &self,
    ) -> Result<Option<PreparedPreferenceStep>, PreferenceRuntimeError> {
        if self.state.next_window_index >= self.windows.len() {
            return Ok(None);
        }
        let window = self.windows[self.state.next_window_index].clone();
        let shard = self
            .shard_lookup
            .get(&window.preference_shard_id)
            .ok_or_else(|| PreferenceRuntimeError::UnknownWindow(window.window_id.clone()))?;

        Ok(Some(PreparedPreferenceStep {
            window,
            binding: self.seed.contract.version_binding.clone(),
            optimizer_step_on_commit: self.state.optimizer_steps + 1,
            source_kind: shard.source_kind,
        }))
    }

    pub fn commit_window(
        &mut self,
        result: PreferenceWindowResult,
        checkpoint_id: &str,
        created_at: &str,
    ) -> Result<CommitOutcome, PreferenceRuntimeError> {
        let planned = self
            .windows
            .get(self.state.next_window_index)
            .ok_or(PreferenceRuntimeError::SessionComplete)?;

        if planned.window_id != result.window_id {
            return Err(PreferenceRuntimeError::WindowOrderViolation {
                expected_window_id: planned.window_id.clone(),
                observed_window_id: result.window_id,
            });
        }
        if planned.pair_count != result.pair_count {
            return Err(PreferenceRuntimeError::CheckpointMismatch(format!(
                "window {} expected {} pairs but commit reported {}",
                planned.window_id, planned.pair_count, result.pair_count
            )));
        }

        self.state.next_window_index += 1;
        self.state.windows_committed += 1;
        self.state.pairs_consumed += u64::from(result.pair_count);
        self.state.running_loss_micros += u128::from(result.loss_micros);
        self.state.running_margin_micros += i128::from(result.reward_margin_micros);
        self.state.chosen_wins += u64::from(result.chosen_wins);
        if self.state.windows_committed % u64::from(self.seed.contract.gradient_accumulation_steps)
            == 0
        {
            self.state.optimizer_steps += 1;
        }

        let checkpoint = if self.state.windows_committed
            % u64::from(self.seed.contract.checkpoint_interval_windows)
            == 0
            || self.state.next_window_index == self.windows.len()
        {
            Some(self.checkpoint(checkpoint_id, created_at))
        } else {
            None
        };

        let evaluation = if self.state.windows_committed
            % u64::from(self.seed.contract.evaluation_interval_windows)
            == 0
            || self.state.next_window_index == self.windows.len()
        {
            Some(self.evaluation(format!("eval-{}", planned.window_id), created_at))
        } else {
            None
        };

        Ok(CommitOutcome {
            optimizer_steps: self.state.optimizer_steps,
            windows_committed: self.state.windows_committed,
            checkpoint,
            evaluation,
            session_complete: self.state.next_window_index == self.windows.len(),
        })
    }

    pub fn checkpoint(&self, checkpoint_id: &str, created_at: &str) -> RuntimeCheckpoint {
        RuntimeCheckpoint {
            checkpoint_record: CheckpointRecord {
                checkpoint_id: checkpoint_id.to_string(),
                job_id: self.seed.job.job_id.clone(),
                model_version_id: self
                    .seed
                    .contract
                    .version_binding
                    .policy_model_version_id
                    .clone(),
                adapter_version_id: self
                    .seed
                    .contract
                    .version_binding
                    .policy_adapter_version_id
                    .clone(),
                workload_kind: self.seed.contract.workload_kind,
                step: self.state.optimizer_steps,
                global_sample_count: self.state.pairs_consumed,
                size_bytes: self.state.pairs_consumed.saturating_mul(256),
                storage_uri: format!(
                    "checkpoint://preference/{}/{}",
                    self.seed.job.job_id, checkpoint_id
                ),
                content_hash: format!(
                    "binding:{}:window:{}:step:{}",
                    self.state.binding_id, self.state.next_window_index, self.state.optimizer_steps
                ),
                artifact_manifest_id: None,
                storage_tier: Some(ArtifactTier::Hot),
                created_at: created_at.to_string(),
            },
            runtime_state: self.state.clone(),
        }
    }

    pub fn evaluation(&self, evaluation_id: String, created_at: &str) -> EvaluationBundle {
        let windows_committed = self.state.windows_committed.max(1);
        let pairs_evaluated = self.state.pairs_consumed.max(1);
        let mean_loss_micros =
            (self.state.running_loss_micros / u128::from(windows_committed)) as u64;
        let mean_reward_margin_micros =
            (self.state.running_margin_micros / i128::from(windows_committed)) as i64;
        let chosen_rate_micros = ((self.state.chosen_wins * 1_000_000) / pairs_evaluated) as i64;

        EvaluationBundle {
            result: EvaluationResult {
                evaluation_result_id: evaluation_id,
                job_id: self.seed.job.job_id.clone(),
                model_version_id: self
                    .seed
                    .contract
                    .version_binding
                    .policy_model_version_id
                    .clone(),
                adapter_version_id: self
                    .seed
                    .contract
                    .version_binding
                    .policy_adapter_version_id
                    .clone(),
                benchmark: format!(
                    "{}_preference_runtime",
                    method_label(self.seed.contract.method)
                ),
                split: if self.seed.contract.method == PreferenceOptimizationMethod::OnlineDpo {
                    "online".to_string()
                } else {
                    "offline".to_string()
                },
                metric_name: "mean_preference_loss_micros".to_string(),
                metric_value_micros: mean_loss_micros as i64,
                sample_count: self.state.pairs_consumed,
                created_at: created_at.to_string(),
            },
            windows_committed: self.state.windows_committed,
            pairs_evaluated: self.state.pairs_consumed,
            mean_loss_micros,
            mean_reward_margin_micros,
            chosen_rate_micros,
        }
    }

    pub fn state(&self) -> &PreferenceCheckpointState {
        &self.state
    }
}

fn validate_job(
    job: &TrainingJob,
    contract: &PreferenceWorkloadContract,
) -> Result<(), PreferenceRuntimeError> {
    if job.job_id != contract.job_id {
        return Err(PreferenceRuntimeError::InvalidJob(
            "training job does not match preference contract".to_string(),
        ));
    }
    if job.workload_kind != contract.workload_kind {
        return Err(PreferenceRuntimeError::InvalidJob(format!(
            "training job workload {:?} does not match preference workload {:?}",
            job.workload_kind, contract.workload_kind
        )));
    }
    if job.model_version_id != contract.version_binding.policy_model_version_id {
        return Err(PreferenceRuntimeError::InvalidJob(
            "training job model_version_id does not match bound policy".to_string(),
        ));
    }
    Ok(())
}

fn validate_binding(
    binding: &PreferenceVersionBinding,
    active_policy: &PublicationSnapshot,
    active_reference: &PublicationSnapshot,
) -> Result<(), PreferenceRuntimeError> {
    if binding.policy_publication_id != active_policy.publication_id
        || binding.policy_generation != active_policy.generation
        || binding.policy_model_version_id != active_policy.model_version_id
        || binding.policy_adapter_version_id != active_policy.adapter_version_id
    {
        return Err(PreferenceRuntimeError::StalePolicyVersion {
            expected_publication_id: binding.policy_publication_id.clone(),
            observed_publication_id: active_policy.publication_id.clone(),
        });
    }
    if binding.reference_publication_id != active_reference.publication_id
        || binding.reference_generation != active_reference.generation
        || binding.reference_model_version_id != active_reference.model_version_id
        || binding.reference_adapter_version_id != active_reference.adapter_version_id
    {
        return Err(PreferenceRuntimeError::StaleReferenceVersion {
            expected_publication_id: binding.reference_publication_id.clone(),
            observed_publication_id: active_reference.publication_id.clone(),
        });
    }
    Ok(())
}

fn form_windows(
    contract: &PreferenceWorkloadContract,
) -> Result<Vec<PreferenceWindowContract>, PreferenceRuntimeError> {
    let mut shards = contract.preference_shards.clone();
    shards.sort_by(|a, b| {
        (a.sequence_number, a.preference_shard_id.as_str())
            .cmp(&(b.sequence_number, b.preference_shard_id.as_str()))
    });

    if contract.method == PreferenceOptimizationMethod::OnlineDpo {
        validate_online_skew(contract.max_online_pair_skew.unwrap_or(0), &shards)?;
    }

    let mut windows = Vec::new();
    let mut accumulation_slot = 0_u32;
    for shard in shards {
        let mut pair_offset = 0_u64;
        while pair_offset < shard.pair_count {
            let pair_count = (shard.pair_count - pair_offset)
                .min(u64::from(contract.target_pairs_per_window))
                as u32;
            windows.push(PreferenceWindowContract {
                window_id: format!(
                    "{}:{}:{}",
                    contract.job_id, shard.preference_shard_id, pair_offset
                ),
                preference_shard_id: shard.preference_shard_id.clone(),
                workload_kind: contract.workload_kind,
                sequence_number: shard.sequence_number,
                pair_offset,
                pair_count,
                accumulation_slot,
                binding_id: contract.version_binding.binding_id.clone(),
            });
            pair_offset += u64::from(pair_count);
            accumulation_slot = (accumulation_slot + 1) % contract.gradient_accumulation_steps;
        }
    }

    Ok(windows)
}

fn validate_online_skew(
    allowed_skew: u32,
    shards: &[PreferenceShard],
) -> Result<(), PreferenceRuntimeError> {
    let mut grouped: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
    for shard in shards {
        grouped
            .entry(shard.sequence_number)
            .or_default()
            .push(shard.pair_count);
    }

    for (sequence_number, pair_counts) in grouped {
        let min_pairs = *pair_counts.iter().min().unwrap_or(&0);
        let max_pairs = *pair_counts.iter().max().unwrap_or(&0);
        if max_pairs.saturating_sub(min_pairs) > u64::from(allowed_skew) {
            return Err(PreferenceRuntimeError::OnlineBatchSkew {
                sequence_number,
                min_pairs,
                max_pairs,
                allowed_skew,
            });
        }
    }

    Ok(())
}

fn method_label(method: PreferenceOptimizationMethod) -> &'static str {
    match method {
        PreferenceOptimizationMethod::Dpo => "dpo",
        PreferenceOptimizationMethod::Orpo => "orpo",
        PreferenceOptimizationMethod::OnlineDpo => "online_dpo",
    }
}

pub fn demo_seed(workload_kind: WorkloadKind) -> PreferenceSessionSeed {
    let method = match workload_kind {
        WorkloadKind::Dpo => PreferenceOptimizationMethod::Dpo,
        WorkloadKind::Orpo => PreferenceOptimizationMethod::Orpo,
        WorkloadKind::OnlineDpo => PreferenceOptimizationMethod::OnlineDpo,
        _ => PreferenceOptimizationMethod::Dpo,
    };
    let online = workload_kind == WorkloadKind::OnlineDpo;

    PreferenceSessionSeed {
        job: TrainingJob {
            job_id: "job-pref-demo".to_string(),
            network_id: "net-1".to_string(),
            workload_kind,
            status: "running".to_string(),
            model_version_id: "policy-v2".to_string(),
            adapter_version_id: Some("adapter-v2".to_string()),
            dataset_shard_ids: vec!["dataset-a".to_string()],
            replay_trace_ids: if online {
                vec!["replay-a".to_string(), "replay-b".to_string()]
            } else {
                Vec::new()
            },
            required_roles: Vec::new(),
            target_global_batch_size: 64,
            target_micro_batch_size: 4,
            gradient_accumulation_steps: 2,
            max_steps: Some(4),
            max_samples: Some(16),
            created_at: "2026-07-01T00:00:00Z".to_string(),
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        contract: PreferenceWorkloadContract {
            job_id: "job-pref-demo".to_string(),
            workload_kind,
            method,
            version_binding: PreferenceVersionBinding {
                binding_id: "binding-demo".to_string(),
                policy_model_version_id: "policy-v2".to_string(),
                policy_adapter_version_id: Some("adapter-v2".to_string()),
                policy_publication_id: "pub-policy-2".to_string(),
                policy_generation: 2,
                reference_model_version_id: "policy-v1".to_string(),
                reference_adapter_version_id: None,
                reference_publication_id: "pub-ref-1".to_string(),
                reference_generation: 1,
                bound_at: "2026-07-01T00:00:00Z".to_string(),
            },
            preference_shards: vec![
                PreferenceShard {
                    preference_shard_id: "pref-a".to_string(),
                    source_kind: if online {
                        PreferenceShardSourceKind::ReplayTrace
                    } else {
                        PreferenceShardSourceKind::OfflineDataset
                    },
                    dataset_shard_id: if online {
                        None
                    } else {
                        Some("dataset-a".to_string())
                    },
                    replay_trace_id: if online {
                        Some("replay-a".to_string())
                    } else {
                        None
                    },
                    pair_count: 8,
                    sequence_number: 1,
                    content_hash: "sha256:a".to_string(),
                    storage_uri: "s3://bucket/pref-a.jsonl".to_string(),
                    created_at: "2026-07-01T00:00:00Z".to_string(),
                },
                PreferenceShard {
                    preference_shard_id: "pref-b".to_string(),
                    source_kind: if online {
                        PreferenceShardSourceKind::ReplayTrace
                    } else {
                        PreferenceShardSourceKind::OfflineDataset
                    },
                    dataset_shard_id: if online {
                        None
                    } else {
                        Some("dataset-b".to_string())
                    },
                    replay_trace_id: if online {
                        Some("replay-b".to_string())
                    } else {
                        None
                    },
                    pair_count: 8,
                    sequence_number: if online { 1 } else { 0 },
                    content_hash: "sha256:b".to_string(),
                    storage_uri: "s3://bucket/pref-b.jsonl".to_string(),
                    created_at: "2026-07-01T00:00:00Z".to_string(),
                },
            ],
            target_pairs_per_window: 4,
            gradient_accumulation_steps: 2,
            checkpoint_interval_windows: 2,
            evaluation_interval_windows: 2,
            max_online_pair_skew: if online { Some(0) } else { None },
        },
        active_policy: PublicationSnapshot {
            publication_id: "pub-policy-2".to_string(),
            model_version_id: "policy-v2".to_string(),
            adapter_version_id: Some("adapter-v2".to_string()),
            generation: 2,
        },
        active_reference: PublicationSnapshot {
            publication_id: "pub-ref-1".to_string(),
            model_version_id: "policy-v1".to_string(),
            adapter_version_id: None,
            generation: 1,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_stale_reference_binding() {
        let mut seed = demo_seed(WorkloadKind::Dpo);
        seed.active_reference.publication_id = "pub-ref-2".to_string();

        let error = PreferenceSession::open(seed).expect_err("stale reference should fail");
        assert!(matches!(
            error,
            PreferenceRuntimeError::StaleReferenceVersion { .. }
        ));
    }

    #[test]
    fn rejects_online_batch_skew() {
        let mut seed = demo_seed(WorkloadKind::OnlineDpo);
        seed.contract.preference_shards[1].pair_count = 12;

        let error = PreferenceSession::open(seed).expect_err("skew should fail");
        assert!(matches!(
            error,
            PreferenceRuntimeError::OnlineBatchSkew {
                sequence_number: 1,
                min_pairs: 8,
                max_pairs: 12,
                allowed_skew: 0
            }
        ));
    }

    #[test]
    fn restores_session_without_reordering_windows() {
        let seed = demo_seed(WorkloadKind::Orpo);
        let mut original = PreferenceSession::open(seed.clone()).expect("open session");

        let first = original
            .prepare_next_step()
            .expect("prepare")
            .expect("step");
        original
            .commit_window(
                PreferenceWindowResult {
                    window_id: first.window.window_id.clone(),
                    pair_count: first.window.pair_count,
                    chosen_wins: 3,
                    loss_micros: 120,
                    reward_margin_micros: 80,
                },
                "ckpt-restore-1",
                "2026-07-01T01:00:00Z",
            )
            .expect("commit");
        let checkpoint = original.checkpoint("ckpt-restore-2", "2026-07-01T01:05:00Z");

        let restored =
            PreferenceSession::restore(seed, checkpoint).expect("restore session from checkpoint");
        let next_original = original
            .prepare_next_step()
            .expect("prepare original")
            .expect("next original");
        let next_restored = restored
            .prepare_next_step()
            .expect("prepare restored")
            .expect("next restored");

        assert_eq!(
            next_original.window.window_id,
            next_restored.window.window_id
        );
        assert_eq!(restored.state().windows_committed, 1);
    }

    #[test]
    fn accumulates_optimizer_steps_and_emits_evaluation() {
        let seed = demo_seed(WorkloadKind::Dpo);
        let mut session = PreferenceSession::open(seed).expect("open session");

        let first = session.prepare_next_step().expect("prepare").expect("step");
        let first_outcome = session
            .commit_window(
                PreferenceWindowResult {
                    window_id: first.window.window_id.clone(),
                    pair_count: first.window.pair_count,
                    chosen_wins: 2,
                    loss_micros: 200,
                    reward_margin_micros: 60,
                },
                "ckpt-1",
                "2026-07-01T01:00:00Z",
            )
            .expect("commit first");
        let second = session.prepare_next_step().expect("prepare").expect("step");
        let second_outcome = session
            .commit_window(
                PreferenceWindowResult {
                    window_id: second.window.window_id.clone(),
                    pair_count: second.window.pair_count,
                    chosen_wins: 3,
                    loss_micros: 100,
                    reward_margin_micros: 140,
                },
                "ckpt-2",
                "2026-07-01T01:10:00Z",
            )
            .expect("commit second");

        assert_eq!(first_outcome.optimizer_steps, 0);
        assert_eq!(second_outcome.optimizer_steps, 1);
        assert!(second_outcome.checkpoint.is_some());
        assert!(second_outcome.evaluation.is_some());
        assert_eq!(
            second_outcome
                .evaluation
                .expect("evaluation")
                .mean_loss_micros,
            150
        );
    }
}
