use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::types::{PreferenceMetricPublication, PreferenceWindowBatch};
use crate::{
    PreferenceOptimizationMethod, PreferenceRuntimeError, PreferenceSessionSeed,
    PreferenceWindowResult, PreparedPreferenceStep, RuntimeCheckpoint,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSession {
    pub session_id: String,
    pub backend_name: String,
    pub method: PreferenceOptimizationMethod,
}

#[derive(Debug, Clone)]
pub struct BackendStartRequest {
    pub seed: PreferenceSessionSeed,
}

#[derive(Debug, Clone)]
pub struct BackendWindowRequest {
    pub step: PreparedPreferenceStep,
    pub method: PreferenceOptimizationMethod,
    pub gradient_accumulation_steps: u32,
    pub batch: PreferenceWindowBatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendWindowResult {
    pub window_result: PreferenceWindowResult,
    pub backend_state_reference: String,
    pub optimizer_steps_completed: u64,
}

pub trait PreferenceTrainerBackend {
    fn backend_name(&self) -> &'static str;

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, PreferenceRuntimeError>;

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError>;

    fn run_window(
        &mut self,
        session: &BackendSession,
        request: &BackendWindowRequest,
    ) -> Result<BackendWindowResult, PreferenceRuntimeError>;

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError>;

    fn publish_metrics(
        &mut self,
        session: &BackendSession,
        publication: &PreferenceMetricPublication,
    ) -> Result<(), PreferenceRuntimeError>;
}

#[derive(Debug, Clone)]
pub struct NativePreferenceBackend {
    artifact_root: PathBuf,
    sessions: BTreeMap<String, NativeSessionState>,
    checkpoint_registry: BTreeMap<String, NativeSessionState>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct NativeSessionState {
    method: PreferenceOptimizationMethod,
    optimizer_steps: u64,
    policy_bias: f64,
    first_moment: f64,
    second_moment: f64,
    pending_gradient: f64,
    windows_processed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct PersistedPreferenceCheckpointBundle {
    checkpoint_id: String,
    session_id: String,
    backend_state_reference: String,
    state: NativeSessionState,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct PersistedPreferencePublicationBundle {
    publication: PreferenceMetricPublication,
    session_id: String,
    backend_name: String,
}

impl NativeSessionState {
    fn new(method: PreferenceOptimizationMethod) -> Self {
        Self {
            method,
            optimizer_steps: 0,
            policy_bias: 0.0,
            first_moment: 0.0,
            second_moment: 0.0,
            pending_gradient: 0.0,
            windows_processed: 0,
        }
    }
}

impl Default for NativePreferenceBackend {
    fn default() -> Self {
        Self::new(std::env::temp_dir().join("zipml-native-preference"))
            .expect("default preference backend should build")
    }
}

impl NativePreferenceBackend {
    pub fn new(artifact_root: PathBuf) -> Result<Self, PreferenceRuntimeError> {
        fs::create_dir_all(artifact_root.join("checkpoints")).map_err(io_error)?;
        fs::create_dir_all(artifact_root.join("metrics")).map_err(io_error)?;
        Ok(Self {
            artifact_root,
            sessions: BTreeMap::new(),
            checkpoint_registry: BTreeMap::new(),
        })
    }

    pub fn checkpoint_bundle_path(&self, checkpoint_id: &str) -> PathBuf {
        self.artifact_root
            .join("checkpoints")
            .join(checkpoint_id)
            .join("state.json")
    }

    pub fn metric_publication_path(&self, publication_id: &str) -> PathBuf {
        self.artifact_root
            .join("metrics")
            .join(format!("{publication_id}.json"))
    }

    fn checkpoint_directory(&self, checkpoint_id: &str) -> PathBuf {
        self.artifact_root.join("checkpoints").join(checkpoint_id)
    }

    fn load_checkpoint_bundle(
        &self,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<PersistedPreferenceCheckpointBundle, PreferenceRuntimeError> {
        let state_ref = checkpoint.backend_state_reference.as_ref().ok_or_else(|| {
            PreferenceRuntimeError::InvalidCheckpointReference(
                "preference checkpoint is missing backend_state_reference".to_string(),
            )
        })?;
        let raw = fs::read_to_string(
            self.checkpoint_bundle_path(&checkpoint.checkpoint_record.checkpoint_id),
        )
        .map_err(io_error)?;
        let bundle: PersistedPreferenceCheckpointBundle =
            serde_json::from_str(&raw).map_err(json_error)?;
        if &bundle.backend_state_reference != state_ref {
            return Err(PreferenceRuntimeError::InvalidCheckpointReference(format!(
                "backend state reference {state_ref} does not match persisted {}",
                bundle.backend_state_reference
            )));
        }
        Ok(bundle)
    }
}

impl PreferenceTrainerBackend for NativePreferenceBackend {
    fn backend_name(&self) -> &'static str {
        "zipml-native-preference"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, PreferenceRuntimeError> {
        let session_id = format!(
            "{}-{}",
            request.seed.job.job_id, request.seed.contract.version_binding.binding_id
        );
        self.sessions.insert(
            session_id.clone(),
            NativeSessionState::new(request.seed.contract.method),
        );
        Ok(BackendSession {
            session_id,
            backend_name: self.backend_name().to_string(),
            method: request.seed.contract.method,
        })
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError> {
        let state_ref = checkpoint.backend_state_reference.as_ref().ok_or_else(|| {
            PreferenceRuntimeError::InvalidCheckpointReference(
                "preference checkpoint is missing backend_state_reference".to_string(),
            )
        })?;
        let state = self
            .checkpoint_registry
            .get(state_ref)
            .cloned()
            .map(|state| PersistedPreferenceCheckpointBundle {
                checkpoint_id: checkpoint.checkpoint_record.checkpoint_id.clone(),
                session_id: session.session_id.clone(),
                backend_state_reference: state_ref.clone(),
                state,
            })
            .or_else(|| self.load_checkpoint_bundle(checkpoint).ok())
            .ok_or_else(|| {
                PreferenceRuntimeError::InvalidCheckpointReference(format!(
                    "backend state reference {state_ref} is not available for restore"
                ))
            })?;
        self.checkpoint_registry
            .insert(state_ref.clone(), state.state.clone());
        self.sessions
            .insert(session.session_id.clone(), state.state);
        Ok(())
    }

    fn run_window(
        &mut self,
        session: &BackendSession,
        request: &BackendWindowRequest,
    ) -> Result<BackendWindowResult, PreferenceRuntimeError> {
        let state = self.sessions.get_mut(&session.session_id).ok_or_else(|| {
            PreferenceRuntimeError::Backend("backend session missing".to_string())
        })?;
        let mut total_loss = 0.0_f64;
        let mut total_margin = 0.0_f64;
        let mut total_gradient = 0.0_f64;
        let mut chosen_wins = 0_u32;
        let beta = beta_for_method(state.method);

        for example in &request.batch.examples {
            let weight = f64::from(example.preference_weight_micros.max(1)) / 1_000_000.0;
            let policy_gap = micros_to_float(example.chosen_logprob_micros)
                - micros_to_float(example.rejected_logprob_micros)
                + state.policy_bias;
            let reference_gap = micros_to_float(example.reference_chosen_logprob_micros)
                - micros_to_float(example.reference_rejected_logprob_micros);
            let reward_margin = policy_gap - reference_gap;
            let target = if example.chosen_is_desirable {
                1.0
            } else {
                -1.0
            };
            let aligned_margin = reward_margin * target;

            let (loss, gradient) = match state.method {
                PreferenceOptimizationMethod::Dpo | PreferenceOptimizationMethod::OnlineDpo => {
                    let scaled = beta * aligned_margin;
                    let sigma = sigmoid(-scaled);
                    (softplus(-scaled) * weight, -beta * sigma * target * weight)
                }
                PreferenceOptimizationMethod::Orpo => {
                    let odds_loss = -log_sigmoid(policy_gap) + 0.25 * softplus(reference_gap);
                    let grad = -(1.0 - sigmoid(policy_gap)) * weight;
                    (odds_loss * weight, grad)
                }
                PreferenceOptimizationMethod::Kto => {
                    let scaled = beta * aligned_margin;
                    let tanh = scaled.tanh();
                    (
                        (1.0 - tanh) * 0.5 * weight,
                        -0.5 * beta * (1.0 - tanh * tanh) * target * weight,
                    )
                }
            };

            if aligned_margin >= 0.0 {
                chosen_wins += 1;
            }
            total_loss += loss;
            total_margin += reward_margin;
            total_gradient += gradient;
        }

        state.pending_gradient += total_gradient;
        state.windows_processed += 1;
        let should_step =
            (request.step.window.accumulation_slot + 1) == request.gradient_accumulation_steps;
        if should_step {
            let grad = state.pending_gradient / f64::from(request.batch.pair_count().max(1));
            state.first_moment = 0.9 * state.first_moment + 0.1 * grad;
            state.second_moment = 0.999 * state.second_moment + 0.001 * grad * grad;
            let m_hat =
                state.first_moment / (1.0 - 0.9_f64.powi((state.optimizer_steps + 1) as i32));
            let v_hat =
                state.second_moment / (1.0 - 0.999_f64.powi((state.optimizer_steps + 1) as i32));
            let lr = learning_rate_for_method(state.method);
            state.policy_bias -= lr * m_hat / (v_hat.sqrt() + 1e-8);
            state.pending_gradient = 0.0;
            state.optimizer_steps += 1;
        }

        let mean_loss_micros =
            float_to_micros(total_loss / f64::from(request.batch.pair_count().max(1)));
        let mean_margin_micros =
            float_to_signed_micros(total_margin / f64::from(request.batch.pair_count().max(1)));
        let backend_state_reference = format!(
            "{}:{}:{}:{:.6}",
            session.session_id,
            request.step.window.window_id,
            state.optimizer_steps,
            state.policy_bias
        );
        self.checkpoint_registry
            .insert(backend_state_reference.clone(), state.clone());

        Ok(BackendWindowResult {
            window_result: PreferenceWindowResult {
                window_id: request.step.window.window_id.clone(),
                pair_count: request.batch.pair_count(),
                chosen_wins,
                loss_micros: mean_loss_micros,
                reward_margin_micros: mean_margin_micros,
            },
            backend_state_reference,
            optimizer_steps_completed: state.optimizer_steps,
        })
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError> {
        let state = self
            .sessions
            .get(&session.session_id)
            .cloned()
            .ok_or_else(|| {
                PreferenceRuntimeError::Backend("backend session missing".to_string())
            })?;
        let state_ref = checkpoint.backend_state_reference.as_ref().ok_or_else(|| {
            PreferenceRuntimeError::InvalidCheckpointReference(
                "preference checkpoint is missing backend_state_reference".to_string(),
            )
        })?;
        let directory = self.checkpoint_directory(&checkpoint.checkpoint_record.checkpoint_id);
        fs::create_dir_all(&directory).map_err(io_error)?;
        let bundle = PersistedPreferenceCheckpointBundle {
            checkpoint_id: checkpoint.checkpoint_record.checkpoint_id.clone(),
            session_id: session.session_id.clone(),
            backend_state_reference: state_ref.clone(),
            state: state.clone(),
        };
        self.checkpoint_registry.insert(state_ref.clone(), state);
        write_json(directory.join("state.json"), &bundle)?;
        write_json(
            directory.join("checkpoint.json"),
            &checkpoint.checkpoint_record,
        )?;
        write_json(
            directory.join("manifest.json"),
            &checkpoint.artifact_manifest,
        )?;
        write_json(
            directory.join("tier_locations.json"),
            &checkpoint.tier_locations,
        )?;
        write_json(
            directory.join("optimizer_shards.json"),
            &checkpoint.optimizer_state_shards,
        )?;
        write_json(
            directory.join("runtime_state.json"),
            &checkpoint.runtime_state,
        )?;
        Ok(())
    }

    fn publish_metrics(
        &mut self,
        session: &BackendSession,
        publication: &PreferenceMetricPublication,
    ) -> Result<(), PreferenceRuntimeError> {
        write_json(
            self.metric_publication_path(&publication.publication_id),
            &PersistedPreferencePublicationBundle {
                publication: publication.clone(),
                session_id: session.session_id.clone(),
                backend_name: self.backend_name().to_string(),
            },
        )?;
        Ok(())
    }
}

fn beta_for_method(method: PreferenceOptimizationMethod) -> f64 {
    match method {
        PreferenceOptimizationMethod::Dpo => 0.2,
        PreferenceOptimizationMethod::Orpo => 0.15,
        PreferenceOptimizationMethod::Kto => 0.25,
        PreferenceOptimizationMethod::OnlineDpo => 0.1,
    }
}

fn learning_rate_for_method(method: PreferenceOptimizationMethod) -> f64 {
    match method {
        PreferenceOptimizationMethod::Dpo => 0.025,
        PreferenceOptimizationMethod::Orpo => 0.02,
        PreferenceOptimizationMethod::Kto => 0.03,
        PreferenceOptimizationMethod::OnlineDpo => 0.015,
    }
}

fn micros_to_float(value: i64) -> f64 {
    value as f64 / 1_000_000.0
}

fn float_to_micros(value: f64) -> u64 {
    (value.max(0.0) * 1_000_000.0).round() as u64
}

fn float_to_signed_micros(value: f64) -> i64 {
    (value * 1_000_000.0).round() as i64
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn softplus(value: f64) -> f64 {
    if value > 20.0 {
        value
    } else if value < -20.0 {
        value.exp()
    } else {
        (1.0 + value.exp()).ln()
    }
}

fn log_sigmoid(value: f64) -> f64 {
    -softplus(-value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{demo_window_source, PreferenceWindowSource};
    use crate::{demo_seed, PreferenceSession};
    use shared::WorkloadKind;

    #[test]
    fn restores_backend_state_from_written_checkpoint() {
        let seed = demo_seed(WorkloadKind::Dpo);
        let session_seed = seed.clone();
        let mut backend = NativePreferenceBackend::default();
        let backend_session = backend
            .start_session(&BackendStartRequest { seed })
            .expect("start session");
        let planner = PreferenceSession::open(session_seed.clone()).expect("open session");
        let step = planner
            .planned_steps()
            .expect("planned steps")
            .into_iter()
            .next()
            .expect("first step");
        let batch = demo_window_source(WorkloadKind::Dpo)
            .load_window(&step)
            .expect("load window");

        let result = backend
            .run_window(
                &backend_session,
                &BackendWindowRequest {
                    step: step.clone(),
                    method: PreferenceOptimizationMethod::Dpo,
                    gradient_accumulation_steps: 2,
                    batch,
                },
            )
            .expect("run window");
        let mut checkpoint = planner.checkpoint("backend-test", "2026-07-02T00:00:00Z");
        checkpoint.backend_state_reference = Some(result.backend_state_reference.clone());
        backend
            .write_checkpoint(&backend_session, &checkpoint)
            .expect("write checkpoint");

        let restored_session = backend
            .start_session(&BackendStartRequest {
                seed: session_seed.clone(),
            })
            .expect("start restored session");
        backend
            .restore_checkpoint(&restored_session, &checkpoint)
            .expect("restore checkpoint");

        let next_step = step.window.clone();
        let second_batch = demo_window_source(WorkloadKind::Dpo)
            .load_window(&PreparedPreferenceStep {
                window: next_step,
                ..step
            })
            .expect("load second batch");
        let resumed = backend
            .run_window(
                &restored_session,
                &BackendWindowRequest {
                    step: planner
                        .planned_steps()
                        .expect("steps")
                        .into_iter()
                        .next()
                        .expect("first step"),
                    method: PreferenceOptimizationMethod::Dpo,
                    gradient_accumulation_steps: 2,
                    batch: second_batch,
                },
            )
            .expect("resume run");

        assert!(
            resumed
                .backend_state_reference
                .contains(&restored_session.session_id),
            "restored backend should continue emitting session-scoped state references"
        );
    }

    #[test]
    fn rejects_restore_without_backend_state_reference() {
        let seed = demo_seed(WorkloadKind::Orpo);
        let planner = PreferenceSession::open(seed.clone()).expect("open session");
        let mut backend = NativePreferenceBackend::default();
        let session = backend
            .start_session(&BackendStartRequest { seed })
            .expect("start session");
        let checkpoint = planner.checkpoint("missing-backend-state", "2026-07-02T00:00:00Z");

        let error = backend
            .restore_checkpoint(&session, &checkpoint)
            .expect_err("restore should fail without backend state reference");
        assert!(matches!(
            error,
            PreferenceRuntimeError::InvalidCheckpointReference(_)
        ));
    }
}

fn io_error(error: std::io::Error) -> PreferenceRuntimeError {
    PreferenceRuntimeError::Backend(error.to_string())
}

fn json_error(error: serde_json::Error) -> PreferenceRuntimeError {
    PreferenceRuntimeError::Backend(error.to_string())
}

fn write_json<T: Serialize>(path: PathBuf, value: &T) -> Result<(), PreferenceRuntimeError> {
    if let Some(parent) = Path::new(&path).parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    fs::write(path, serde_json::to_vec_pretty(value).map_err(json_error)?).map_err(io_error)
}

#[cfg(test)]
mod persistence_tests {
    use super::*;
    use crate::demo_seed;
    use shared::WorkloadKind;

    #[test]
    fn native_preference_backend_persists_checkpoint_bundle_and_restores() {
        let root = std::env::temp_dir().join(format!(
            "zipml-pref-backend-{}",
            time::OffsetDateTime::now_utc().unix_timestamp_nanos()
        ));
        let mut writer = NativePreferenceBackend::new(root.clone()).expect("backend");
        let seed = demo_seed(WorkloadKind::Dpo);
        let session = writer
            .start_session(&BackendStartRequest { seed: seed.clone() })
            .expect("start session");
        let checkpoint = crate::PreferenceSession::open(seed.clone())
            .expect("session")
            .checkpoint("ckpt-backend-1", "2026-07-02T13:30:00Z");
        let mut checkpoint = checkpoint;
        checkpoint.backend_state_reference = Some("backend-ref-1".to_string());

        writer
            .write_checkpoint(&session, &checkpoint)
            .expect("write checkpoint");
        assert!(writer.checkpoint_bundle_path("ckpt-backend-1").exists());

        let mut reader = NativePreferenceBackend::new(root).expect("backend");
        let restored_session = reader
            .start_session(&BackendStartRequest { seed })
            .expect("start session");
        reader
            .restore_checkpoint(&restored_session, &checkpoint)
            .expect("restore checkpoint");
        assert!(reader.sessions.contains_key(&restored_session.session_id));
    }

    #[test]
    fn native_preference_backend_persists_metric_publications() {
        let root = std::env::temp_dir().join(format!(
            "zipml-pref-metrics-{}",
            time::OffsetDateTime::now_utc().unix_timestamp_nanos()
        ));
        let mut backend = NativePreferenceBackend::new(root.clone()).expect("backend");
        let seed = demo_seed(WorkloadKind::Kto);
        let session = backend
            .start_session(&BackendStartRequest { seed })
            .expect("start session");
        let publication = PreferenceMetricPublication {
            publication_id: "metrics-1".to_string(),
            job_id: "job-pref-demo".to_string(),
            workload_kind: WorkloadKind::Kto,
            method: crate::PreferenceOptimizationMethod::Kto,
            window_id: "window-1".to_string(),
            optimizer_steps_completed: 1,
            windows_committed: 1,
            mean_loss_micros: 10,
            mean_reward_margin_micros: 2,
            chosen_rate_micros: 500_000,
            backend_state_reference: "state-ref".to_string(),
            created_at: "2026-07-02T13:31:00Z".to_string(),
        };
        backend
            .publish_metrics(&session, &publication)
            .expect("publish metrics");
        assert!(backend.metric_publication_path("metrics-1").exists());
    }
}
