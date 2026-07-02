use std::collections::BTreeMap;

use crate::types::{PreferenceMetricPublication, PreferenceWindowBatch};
use crate::{
    PreferenceOptimizationMethod, PreferenceRuntimeError, PreferenceSessionSeed,
    PreferenceWindowResult, PreparedPreferenceStep, RuntimeCheckpoint,
};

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

#[derive(Debug, Clone, Default)]
pub struct NativePreferenceBackend {
    sessions: BTreeMap<String, NativeSessionState>,
    checkpoint_registry: BTreeMap<String, NativeSessionState>,
}

#[derive(Debug, Clone)]
struct NativeSessionState {
    method: PreferenceOptimizationMethod,
    optimizer_steps: u64,
    policy_bias: f64,
    first_moment: f64,
    second_moment: f64,
    pending_gradient: f64,
    windows_processed: u64,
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
            .ok_or_else(|| {
                PreferenceRuntimeError::InvalidCheckpointReference(format!(
                    "backend state reference {state_ref} is not available for restore"
                ))
            })?;
        self.sessions.insert(session.session_id.clone(), state);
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
        self.checkpoint_registry.insert(state_ref.clone(), state);
        Ok(())
    }

    fn publish_metrics(
        &mut self,
        _session: &BackendSession,
        _publication: &PreferenceMetricPublication,
    ) -> Result<(), PreferenceRuntimeError> {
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
