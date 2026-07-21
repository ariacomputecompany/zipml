use artifact::plan_restore;
use artifact::RestorePlanRequest;
use std::collections::BTreeMap;

use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::backend::{
    BackendSession, BackendStartRequest, BackendWindowRequest, PreferenceTrainerBackend,
};
use crate::types::{
    PreferenceExample, PreferenceMetricPublication, PreferenceRunReport, PreferenceRuntimeConfig,
    PreferenceRuntimeMetrics, PreferenceWindowBatch,
};
use crate::{
    demo_seed, EvaluationBundle, PreferencePersistedInputSeed, PreferenceRuntimeError,
    PreferenceSession, PreferenceSessionSeed, PreparedPreferenceStep, RuntimeCheckpoint,
};
use shared::WorkloadKind;
use shared::{ArtifactTier, RestoreTargetKind};

pub trait PreferenceWindowSource {
    fn load_window(
        &self,
        step: &PreparedPreferenceStep,
    ) -> Result<PreferenceWindowBatch, PreferenceRuntimeError>;
}

#[derive(Debug, Clone, Default)]
pub struct InMemoryPreferenceWindowSource {
    batches: BTreeMap<String, PreferenceWindowBatch>,
}

impl InMemoryPreferenceWindowSource {
    pub fn with_batches(batches: Vec<PreferenceWindowBatch>) -> Self {
        Self {
            batches: batches
                .into_iter()
                .map(|batch| (batch.window_id.clone(), batch))
                .collect(),
        }
    }

    pub fn insert(&mut self, batch: PreferenceWindowBatch) {
        self.batches.insert(batch.window_id.clone(), batch);
    }
}

impl PreferenceWindowSource for InMemoryPreferenceWindowSource {
    fn load_window(
        &self,
        step: &PreparedPreferenceStep,
    ) -> Result<PreferenceWindowBatch, PreferenceRuntimeError> {
        self.batches
            .get(&step.window.window_id)
            .cloned()
            .ok_or_else(|| PreferenceRuntimeError::MissingWindowBatch {
                window_id: step.window.window_id.clone(),
            })
    }
}

pub struct PreferenceLearnerRuntime<S, B> {
    seed: PreferenceSessionSeed,
    session: PreferenceSession,
    source: S,
    backend: B,
    config: PreferenceRuntimeConfig,
    backend_session: Option<BackendSession>,
    checkpoints: Vec<RuntimeCheckpoint>,
    evaluations: Vec<EvaluationBundle>,
    metric_publications: Vec<PreferenceMetricPublication>,
    metrics: PreferenceRuntimeMetrics,
}

impl<S: PreferenceWindowSource, B: PreferenceTrainerBackend> PreferenceLearnerRuntime<S, B> {
    pub fn new(
        seed: PreferenceSessionSeed,
        source: S,
        config: PreferenceRuntimeConfig,
        backend: B,
    ) -> Result<Self, PreferenceRuntimeError> {
        let session = PreferenceSession::open(seed.clone())?;
        validate_config(config)?;

        Ok(Self {
            seed,
            session,
            source,
            backend,
            config,
            backend_session: None,
            checkpoints: Vec::new(),
            evaluations: Vec::new(),
            metric_publications: Vec::new(),
            metrics: PreferenceRuntimeMetrics::default(),
        })
    }

    pub fn from_persisted_state(
        persisted: PreferencePersistedInputSeed,
        source: S,
        config: PreferenceRuntimeConfig,
        backend: B,
    ) -> Result<Self, PreferenceRuntimeError> {
        let seed = persisted.seed.clone();
        let session = PreferenceSession::open_from_persisted_state(persisted)?;
        validate_config(config)?;

        Ok(Self {
            seed,
            session,
            source,
            backend,
            config,
            backend_session: None,
            checkpoints: Vec::new(),
            evaluations: Vec::new(),
            metric_publications: Vec::new(),
            metrics: PreferenceRuntimeMetrics::default(),
        })
    }

    pub fn run_to_completion(&mut self) -> Result<PreferenceRunReport, PreferenceRuntimeError> {
        self.ensure_backend_session()?;

        while let Some(step) = self.session.prepare_next_step()? {
            self.metrics.windows_started += 1;
            let batch = self.source.load_window(&step)?;
            if batch.pair_count() != step.window.pair_count {
                return Err(PreferenceRuntimeError::WindowBatchPairCountMismatch {
                    window_id: step.window.window_id,
                    expected_pairs: step.window.pair_count,
                    actual_pairs: batch.pair_count(),
                });
            }

            let backend_result = self.backend.run_window(
                self.backend_session.as_ref().expect("backend session"),
                &BackendWindowRequest {
                    step: step.clone(),
                    method: self.seed.contract.method,
                    gradient_accumulation_steps: self.seed.contract.gradient_accumulation_steps,
                    batch,
                },
            )?;
            let checkpoint_id = format!(
                "{}-pref-ckpt-{:06}",
                self.seed.job.job_id,
                self.session.state().windows_committed + 1
            );
            let created_at = now_rfc3339();
            let outcome = self.session.commit_window(
                backend_result.window_result,
                &checkpoint_id,
                &created_at,
            )?;

            self.metrics.windows_committed = outcome.windows_committed;
            self.metrics.optimizer_steps_completed = outcome.optimizer_steps;

            if let Some(mut checkpoint) = outcome.checkpoint {
                checkpoint.backend_state_reference =
                    Some(backend_result.backend_state_reference.clone());
                self.backend.write_checkpoint(
                    self.backend_session.as_ref().expect("backend session"),
                    &checkpoint,
                )?;
                self.metrics.checkpoints_written += 1;
                self.checkpoints.push(checkpoint);
            }

            if let Some(evaluation) = outcome.evaluation {
                self.metrics.evaluations_emitted += 1;
                self.evaluations.push(evaluation);
            }

            if self.should_publish_metrics(outcome.session_complete) {
                let publication = self.build_metric_publication(
                    &step,
                    backend_result.backend_state_reference,
                    &created_at,
                );
                self.backend.publish_metrics(
                    self.backend_session.as_ref().expect("backend session"),
                    &publication,
                )?;
                self.metrics.metric_publications_emitted += 1;
                self.metric_publications.push(publication);
            }
        }

        Ok(PreferenceRunReport {
            job_id: self.seed.job.job_id.clone(),
            workload_kind: self.seed.contract.workload_kind,
            method: self.seed.contract.method,
            metrics: self.metrics.clone(),
            checkpoints: self.checkpoints.clone(),
            evaluations: self.evaluations.clone(),
            metric_publications: self.metric_publications.clone(),
            final_state: self.session.state().clone(),
            security_audits: self.session.security_audits().to_vec(),
        })
    }

    pub fn restart_from_last_checkpoint(&mut self) -> Result<(), PreferenceRuntimeError> {
        self.session = if let Some(checkpoint) = self.checkpoints.last().cloned() {
            PreferenceSession::restore(self.seed.clone(), checkpoint)?
        } else {
            PreferenceSession::open(self.seed.clone())?
        };
        self.backend_session = None;
        self.metrics.restarts += 1;
        Ok(())
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn ensure_backend_session(&mut self) -> Result<(), PreferenceRuntimeError> {
        if self.backend_session.is_some() {
            return Ok(());
        }

        let session = self.backend.start_session(&BackendStartRequest {
            seed: self.seed.clone(),
        })?;
        if let Some(checkpoint) = self.checkpoints.last() {
            plan_restore(&RestorePlanRequest {
                checkpoint: checkpoint.checkpoint_record.clone(),
                manifest: checkpoint.artifact_manifest.clone(),
                target_device_id: self.seed.owner_device_id.clone(),
                target_role: RestoreTargetKind::Learner,
                target_parallelism_layout: shared::ParallelismLayout::single_process(),
                preferred_source_tier: ArtifactTier::Hot,
                require_integrity_verification: true,
                session_id: Some(session.session_id.clone()),
                started_at: now_rfc3339(),
            })
            .map_err(|error| {
                PreferenceRuntimeError::Backend(format!(
                    "preference restore plan failed: {error:?}"
                ))
            })?;
            self.backend.restore_checkpoint(&session, checkpoint)?;
        }
        self.backend_session = Some(session);
        Ok(())
    }

    fn should_publish_metrics(&self, session_complete: bool) -> bool {
        let cadence_hit = self.metrics.windows_committed > 0
            && self
                .metrics
                .windows_committed
                .is_multiple_of(u64::from(self.config.publish_metrics_every_windows));
        cadence_hit || (session_complete && self.config.publish_final_metrics)
    }

    fn build_metric_publication(
        &self,
        step: &PreparedPreferenceStep,
        backend_state_reference: String,
        created_at: &str,
    ) -> PreferenceMetricPublication {
        let pairs_evaluated = self.session.state().pairs_consumed.max(1);
        let windows_committed = self.session.state().windows_committed.max(1);
        let mean_loss_micros =
            (self.session.state().running_loss_micros / u128::from(windows_committed)) as u64;
        let mean_reward_margin_micros =
            (self.session.state().running_margin_micros / i128::from(windows_committed)) as i64;
        let chosen_rate_micros =
            ((self.session.state().chosen_wins * 1_000_000) / pairs_evaluated) as i64;

        PreferenceMetricPublication {
            publication_id: format!(
                "{}-metrics-{:06}",
                self.seed.job.job_id, self.metrics.windows_committed
            ),
            job_id: self.seed.job.job_id.clone(),
            workload_kind: self.seed.contract.workload_kind,
            method: self.seed.contract.method,
            window_id: step.window.window_id.clone(),
            optimizer_steps_completed: self.session.state().optimizer_steps,
            windows_committed: self.session.state().windows_committed,
            mean_loss_micros,
            mean_reward_margin_micros,
            chosen_rate_micros,
            backend_state_reference,
            created_at: created_at.to_string(),
        }
    }
}

pub fn demo_window_source(workload_kind: WorkloadKind) -> InMemoryPreferenceWindowSource {
    let seed = demo_seed(workload_kind);
    let session = PreferenceSession::open(seed).expect("demo seed must be valid");
    let mut batches = Vec::new();

    for step in session.planned_steps().expect("planned demo steps") {
        let mut examples = Vec::new();
        for pair_index in 0..step.window.pair_count {
            let ordinal = step.window.pair_offset + u64::from(pair_index) + 1;
            let base = step.window.sequence_number as i64 * 2_000 + ordinal as i64 * 250;
            let method_shift = match step.binding.policy_generation {
                0..=1 => 40,
                2..=3 => 80,
                _ => 120,
            };
            examples.push(PreferenceExample {
                example_id: format!("{}:{pair_index}", step.window.window_id),
                prompt_text: format!("<bos> preference prompt {ordinal}"),
                chosen_text: "<bos> good <eos>".to_string(),
                rejected_text: "<bos> bad <eos>".to_string(),
                chosen_logprob_micros: 2_200_000 + base + method_shift,
                rejected_logprob_micros: 1_700_000 + base / 2,
                reference_chosen_logprob_micros: 2_050_000 + base / 2,
                reference_rejected_logprob_micros: 1_820_000 + base / 3,
                chosen_token_count: 32 + pair_index,
                rejected_token_count: 28 + pair_index,
                chosen_is_desirable: !matches!(workload_kind, WorkloadKind::Kto)
                    || pair_index % 2 == 0,
                preference_weight_micros: 1_000_000 + pair_index * 10_000,
            });
        }
        batches.push(PreferenceWindowBatch {
            window_id: step.window.window_id.clone(),
            examples,
        });
    }

    InMemoryPreferenceWindowSource::with_batches(batches)
}

fn validate_config(config: PreferenceRuntimeConfig) -> Result<(), PreferenceRuntimeError> {
    if config.publish_metrics_every_windows == 0 {
        return Err(PreferenceRuntimeError::InvalidContract(
            "publish_metrics_every_windows must be positive".to_string(),
        ));
    }
    Ok(())
}

fn now_rfc3339() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::NativePreferenceBackend;
    use crate::PreferenceOptimizationMethod;

    #[test]
    fn runtime_executes_kto_and_publishes_metrics() {
        let seed = demo_seed(WorkloadKind::Kto);
        let source = demo_window_source(WorkloadKind::Kto);
        let mut runtime = PreferenceLearnerRuntime::new(
            seed,
            source,
            PreferenceRuntimeConfig::default(),
            NativePreferenceBackend::default(),
        )
        .expect("build runtime");

        let report = runtime.run_to_completion().expect("run preference runtime");

        assert_eq!(report.method, PreferenceOptimizationMethod::Kto);
        assert!(report.metrics.windows_committed > 0);
        assert_eq!(
            report.metrics.metric_publications_emitted as usize,
            report.metric_publications.len()
        );
        assert!(report
            .metric_publications
            .iter()
            .all(|publication| !publication.backend_state_reference.is_empty()));
        assert!(report
            .checkpoints
            .iter()
            .all(|checkpoint| checkpoint.checkpoint_record.artifact_manifest_id.is_some()));
        assert!(report
            .checkpoints
            .iter()
            .all(|checkpoint| !checkpoint.optimizer_state_shards.is_empty()));
    }

    #[test]
    fn runtime_restores_backend_state_after_restart() {
        let seed = demo_seed(WorkloadKind::Dpo);
        let source = demo_window_source(WorkloadKind::Dpo);
        let mut runtime = PreferenceLearnerRuntime::new(
            seed,
            source,
            PreferenceRuntimeConfig {
                publish_metrics_every_windows: 2,
                publish_final_metrics: true,
            },
            NativePreferenceBackend::default(),
        )
        .expect("build runtime");

        let first_report = runtime.run_to_completion().expect("initial run");
        assert!(!first_report.checkpoints.is_empty());
        runtime.restart_from_last_checkpoint().expect("restart");
        let resumed_report = runtime.run_to_completion().expect("resumed run");

        assert_eq!(
            resumed_report.final_state.windows_committed,
            first_report.final_state.windows_committed
        );
        assert!(resumed_report.metrics.restarts >= 1);
        assert!(resumed_report
            .checkpoints
            .iter()
            .all(|checkpoint| !checkpoint.tier_locations.is_empty()));
    }
}
