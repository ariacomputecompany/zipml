use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::types::{PreferenceMetricPublication, PreferenceWindowBatch};
use crate::{
    PreferenceOptimizationMethod, PreferenceRuntimeError, PreferenceSessionSeed,
    PreferenceWindowResult, PreparedPreferenceStep, RuntimeCheckpoint,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use shared::{
    ExternalTrainerBackend, TrainerWorkerCheckpointPayload, TrainerWorkerKind,
    TrainerWorkerPayload, TrainerWorkerProtocol, TrainerWorkerPublicationPayload,
    TrainerWorkerRequestPayload, TrainerWorkerRpcMethod, TrainerWorkerRpcRequest,
    TrainerWorkerRpcResponse, TrainerWorkerStartPayload,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendSession {
    pub session_id: String,
    pub backend_name: String,
    pub method: PreferenceOptimizationMethod,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStartRequest {
    pub seed: PreferenceSessionSeed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendWindowRequest {
    pub step: PreparedPreferenceStep,
    pub method: PreferenceOptimizationMethod,
    pub gradient_accumulation_steps: u32,
    pub batch: PreferenceWindowBatch,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainerWorkerControlPlane {
    pub requests_dir: PathBuf,
    pub responses_dir: PathBuf,
    pub timeout: Duration,
    pub protocol: TrainerWorkerProtocol,
    pub runtime_generation: String,
}

impl TrainerWorkerControlPlane {
    pub fn new(
        requests_dir: PathBuf,
        responses_dir: PathBuf,
        timeout: Duration,
        protocol: TrainerWorkerProtocol,
        runtime_generation: impl Into<String>,
    ) -> Self {
        Self {
            requests_dir,
            responses_dir,
            timeout,
            protocol,
            runtime_generation: runtime_generation.into(),
        }
    }

    pub fn from_env() -> Result<Self, PreferenceRuntimeError> {
        Ok(Self {
            requests_dir: PathBuf::from(env_required("ZIPML_WORKER_REQUESTS_DIR")?),
            responses_dir: PathBuf::from(env_required("ZIPML_WORKER_RESPONSES_DIR")?),
            timeout: Duration::from_secs(5),
            protocol: TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            runtime_generation: env_required("ZIPML_RUNTIME_GENERATION")?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct PytorchPreferenceBackend {
    artifact_root: PathBuf,
    control_plane: TrainerWorkerControlPlane,
}

#[derive(Debug, Clone)]
pub enum SelectedPreferenceBackend {
    Native(NativePreferenceBackend),
    Pytorch(PytorchPreferenceBackend),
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

impl PytorchPreferenceBackend {
    pub fn new(
        artifact_root: PathBuf,
        control_plane: TrainerWorkerControlPlane,
    ) -> Result<Self, PreferenceRuntimeError> {
        fs::create_dir_all(artifact_root.join("checkpoints")).map_err(io_error)?;
        fs::create_dir_all(artifact_root.join("metrics")).map_err(io_error)?;
        fs::create_dir_all(&control_plane.requests_dir).map_err(io_error)?;
        fs::create_dir_all(&control_plane.responses_dir).map_err(io_error)?;
        Ok(Self {
            artifact_root,
            control_plane,
        })
    }

    pub fn from_env(artifact_root: PathBuf) -> Result<Self, PreferenceRuntimeError> {
        Self::new(artifact_root, TrainerWorkerControlPlane::from_env()?)
    }

    fn rpc<T: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        method: TrainerWorkerRpcMethod,
        session_id: Option<&str>,
        payload: &T,
    ) -> Result<R, PreferenceRuntimeError> {
        let request_id = next_request_id();
        let request_path = self
            .control_plane
            .requests_dir
            .join(format!("{request_id}.json"));
        let response_path = self
            .control_plane
            .responses_dir
            .join(format!("{request_id}.json"));
        if response_path.exists() {
            fs::remove_file(&response_path).map_err(io_error)?;
        }
        let request = TrainerWorkerRpcRequest {
            request_id: request_id.clone(),
            protocol: self.control_plane.protocol,
            runtime_generation: self.control_plane.runtime_generation.clone(),
            session_id: session_id.map(ToOwned::to_owned),
            method,
            payload: serde_json::to_value(payload).map_err(json_error)?,
        };
        write_json(request_path.clone(), &request)?;

        let deadline = std::time::Instant::now() + self.control_plane.timeout;
        while std::time::Instant::now() < deadline {
            if response_path.exists() {
                let response_body = fs::read_to_string(&response_path).map_err(io_error)?;
                cleanup_rpc_transport_files(&request_path, &response_path).map_err(io_error)?;
                let response: TrainerWorkerRpcResponse =
                    serde_json::from_str(&response_body).map_err(json_error)?;
                if response.protocol != self.control_plane.protocol {
                    return Err(PreferenceRuntimeError::Backend(format!(
                        "trainer worker protocol mismatch: expected {:?}, got {:?}",
                        self.control_plane.protocol, response.protocol
                    )));
                }
                if response.runtime_generation != self.control_plane.runtime_generation {
                    return Err(PreferenceRuntimeError::Backend(format!(
                        "trainer worker runtime generation mismatch: expected {}, got {}",
                        self.control_plane.runtime_generation, response.runtime_generation
                    )));
                }
                if response.worker_version.trim().is_empty() {
                    return Err(PreferenceRuntimeError::Backend(
                        "trainer worker response missing worker_version".to_string(),
                    ));
                }
                if !response.success {
                    let message = response
                        .error
                        .map(|error| error.message)
                        .unwrap_or_else(|| "trainer worker request failed".to_string());
                    return Err(PreferenceRuntimeError::Backend(message));
                }
                let payload = response.payload.ok_or_else(|| {
                    PreferenceRuntimeError::Backend(
                        "trainer worker response payload missing".to_string(),
                    )
                })?;
                return serde_json::from_value(payload).map_err(json_error);
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        cleanup_rpc_transport_files(&request_path, &response_path).map_err(io_error)?;

        Err(PreferenceRuntimeError::Backend(format!(
            "trainer worker request timed out after {:?}",
            self.control_plane.timeout
        )))
    }
}

fn cleanup_rpc_transport_files(request_path: &Path, response_path: &Path) -> std::io::Result<()> {
    remove_file_if_exists(request_path)?;
    remove_file_if_exists(response_path)?;
    Ok(())
}

fn remove_file_if_exists(path: &Path) -> std::io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

pub fn select_trainer_backend(
    seed: &PreferenceSessionSeed,
    artifact_root: PathBuf,
    control_plane: Option<TrainerWorkerControlPlane>,
) -> Result<SelectedPreferenceBackend, PreferenceRuntimeError> {
    match seed.job.trainer_backend {
        ExternalTrainerBackend::ZipmlNative => Ok(SelectedPreferenceBackend::Native(
            NativePreferenceBackend::new(artifact_root)?,
        )),
        ExternalTrainerBackend::PytorchWorker => {
            Ok(SelectedPreferenceBackend::Pytorch(match control_plane {
                Some(control_plane) => PytorchPreferenceBackend::new(artifact_root, control_plane),
                None => PytorchPreferenceBackend::from_env(artifact_root),
            }?))
        }
        backend => Err(PreferenceRuntimeError::Backend(format!(
            "unsupported preference trainer backend: {backend:?}"
        ))),
    }
}

impl PreferenceTrainerBackend for SelectedPreferenceBackend {
    fn backend_name(&self) -> &'static str {
        match self {
            Self::Native(backend) => backend.backend_name(),
            Self::Pytorch(backend) => backend.backend_name(),
        }
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, PreferenceRuntimeError> {
        match self {
            Self::Native(backend) => backend.start_session(request),
            Self::Pytorch(backend) => backend.start_session(request),
        }
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError> {
        match self {
            Self::Native(backend) => backend.restore_checkpoint(session, checkpoint),
            Self::Pytorch(backend) => backend.restore_checkpoint(session, checkpoint),
        }
    }

    fn run_window(
        &mut self,
        session: &BackendSession,
        request: &BackendWindowRequest,
    ) -> Result<BackendWindowResult, PreferenceRuntimeError> {
        match self {
            Self::Native(backend) => backend.run_window(session, request),
            Self::Pytorch(backend) => backend.run_window(session, request),
        }
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError> {
        match self {
            Self::Native(backend) => backend.write_checkpoint(session, checkpoint),
            Self::Pytorch(backend) => backend.write_checkpoint(session, checkpoint),
        }
    }

    fn publish_metrics(
        &mut self,
        session: &BackendSession,
        publication: &PreferenceMetricPublication,
    ) -> Result<(), PreferenceRuntimeError> {
        match self {
            Self::Native(backend) => backend.publish_metrics(session, publication),
            Self::Pytorch(backend) => backend.publish_metrics(session, publication),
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

impl PreferenceTrainerBackend for PytorchPreferenceBackend {
    fn backend_name(&self) -> &'static str {
        "pytorch_preference"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, PreferenceRuntimeError> {
        let (assets, config) =
            prepare_preference_worker_start_contract(&self.artifact_root, request)?;
        self.rpc(
            TrainerWorkerRpcMethod::StartSession,
            None,
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Preference,
                TrainerWorkerStartPayload {
                    request: request.clone(),
                    assets,
                    config,
                },
            ),
        )
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::RestoreCheckpoint,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Preference,
                TrainerWorkerCheckpointPayload {
                    checkpoint: checkpoint.clone(),
                },
            ),
        )?;
        Ok(())
    }

    fn run_window(
        &mut self,
        session: &BackendSession,
        request: &BackendWindowRequest,
    ) -> Result<BackendWindowResult, PreferenceRuntimeError> {
        self.rpc(
            TrainerWorkerRpcMethod::RunPreferenceWindow,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Preference,
                TrainerWorkerRequestPayload {
                    request: request.clone(),
                },
            ),
        )
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RuntimeCheckpoint,
    ) -> Result<(), PreferenceRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::WriteCheckpoint,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Preference,
                TrainerWorkerCheckpointPayload {
                    checkpoint: checkpoint.clone(),
                },
            ),
        )?;
        Ok(())
    }

    fn publish_metrics(
        &mut self,
        session: &BackendSession,
        publication: &PreferenceMetricPublication,
    ) -> Result<(), PreferenceRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::PublishMetrics,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Preference,
                TrainerWorkerPublicationPayload {
                    publication: publication.clone(),
                },
            ),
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

fn prepare_preference_worker_start_contract(
    artifact_root: &Path,
    request: &BackendStartRequest,
) -> Result<(Value, Value), PreferenceRuntimeError> {
    let asset_root = artifact_root
        .join("assets")
        .join(&request.seed.job.job_id)
        .join(&request.seed.contract.version_binding.binding_id);
    fs::create_dir_all(&asset_root).map_err(io_error)?;

    let config_path = asset_root.join("decoder_config.json");
    let policy_path = asset_root.join("policy_model.json");
    let reference_path = asset_root.join("reference_model.json");
    write_json(
        config_path.clone(),
        &json!({
            "model_family": "decoder_only_transformer_v1",
            "vocab_size": 4,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "max_sequence_length": 16,
            "layer_norm_epsilon": 0.00001,
        }),
    )?;
    let model_state = decoder_only_preference_state();
    write_json(policy_path.clone(), &json!({ "state": model_state }))?;
    write_json(reference_path.clone(), &json!({ "state": model_state }))?;

    let binding = &request.seed.contract.version_binding;
    let assets = json!({
        "tokenizer": {
            "vocab": ["<pad>", "<bos>", "<eos>", "<unk>"],
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "unk_token_id": 3,
        },
        "model_config": {
            "path": config_path,
            "revision_identity": format!("{}:decoder-config", binding.policy_publication_id),
            "tokenizer_revision": format!("{}:tokenizer", binding.policy_publication_id),
        },
        "policy_model": {
            "path": policy_path,
            "revision_identity": binding.policy_publication_id,
            "model_version_id": binding.policy_model_version_id,
        },
        "reference_model": {
            "path": reference_path,
            "revision_identity": binding.reference_publication_id,
            "model_version_id": binding.reference_model_version_id,
        },
    });
    let config = json!({
        "artifact_root": artifact_root,
        "precision": "float32",
        "learning_rate": learning_rate_for_method(request.seed.contract.method),
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "beta": beta_for_method(request.seed.contract.method),
    });
    Ok((assets, config))
}

fn decoder_only_preference_state() -> Value {
    json!({
        "model.embed_tokens.weight": vec![vec![0.0; 8]; 4],
        "model.embed_positions.weight": vec![vec![0.0; 8]; 16],
        "model.norm.weight": vec![1.0; 8],
        "model.layers.0.input_layernorm.weight": vec![1.0; 8],
        "model.layers.0.self_attn.q_proj.weight": vec![vec![0.0; 8]; 8],
        "model.layers.0.self_attn.k_proj.weight": vec![vec![0.0; 8]; 8],
        "model.layers.0.self_attn.v_proj.weight": vec![vec![0.0; 8]; 8],
        "model.layers.0.self_attn.o_proj.weight": vec![vec![0.0; 8]; 8],
        "model.layers.0.post_attention_layernorm.weight": vec![1.0; 8],
        "model.layers.0.mlp.gate_proj.weight": vec![vec![0.0; 8]; 16],
        "model.layers.0.mlp.up_proj.weight": vec![vec![0.0; 8]; 16],
        "model.layers.0.mlp.down_proj.weight": vec![vec![0.0; 16]; 8],
        "lm_head.weight": vec![vec![0.0; 8]; 4],
        "lm_head.bias": vec![0.0; 4],
    })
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
    use std::path::Path;
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::runtime::{demo_window_source, PreferenceWindowSource};
    use crate::{demo_seed, PreferenceSession};
    use shared::{TrainerWorkerRpcRequest, TrainerWorkerRpcResponse, WorkloadKind};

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

    #[test]
    fn pytorch_backend_client_emits_preference_worker_contract() {
        let workspace = tempfile::tempdir().expect("tempdir");
        let requests_dir = workspace.path().join("requests");
        let responses_dir = workspace.path().join("responses");
        fs::create_dir_all(&requests_dir).expect("requests dir");
        fs::create_dir_all(&responses_dir).expect("responses dir");

        let mut backend = PytorchPreferenceBackend::new(
            workspace.path().join("artifacts"),
            TrainerWorkerControlPlane::new(
                requests_dir.clone(),
                responses_dir.clone(),
                Duration::from_secs(2),
                TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
                "runtime-gen-test",
            ),
        )
        .expect("backend");
        let request = BackendStartRequest {
            seed: demo_seed(WorkloadKind::Dpo),
        };

        let responder_requests_dir = requests_dir.clone();
        let responder_responses_dir = responses_dir.clone();
        let responder = thread::spawn(move || {
            let request_path = loop {
                let mut entries = fs::read_dir(&responder_requests_dir)
                    .expect("read request dir")
                    .filter_map(Result::ok)
                    .collect::<Vec<_>>();
                entries.sort_by_key(|entry| entry.file_name());
                if let Some(entry) = entries.into_iter().next() {
                    break entry.path();
                }
                thread::sleep(Duration::from_millis(20));
            };
            let request: TrainerWorkerRpcRequest =
                serde_json::from_str(&fs::read_to_string(&request_path).expect("request body"))
                    .expect("request json");
            assert_eq!(request.method, shared::TrainerWorkerRpcMethod::StartSession);
            assert_eq!(
                request.protocol,
                TrainerWorkerProtocol::ZipmlTrainerWorkerV1
            );
            assert_eq!(request.runtime_generation, "runtime-gen-test");
            assert_eq!(request.payload["trainer_kind"], "preference");
            assert_eq!(
                request.payload["request"]["seed"]["job"]["job_id"],
                "job-pref-demo"
            );
            assert_eq!(
                request.payload["assets"]["policy_model"]["model_version_id"],
                "policy-v2"
            );
            assert_eq!(
                request.payload["assets"]["reference_model"]["model_version_id"],
                "policy-v1"
            );
            assert_eq!(request.payload["config"]["precision"], "float32");
            assert!(request.payload["config"]["artifact_root"]
                .as_str()
                .expect("artifact root string")
                .ends_with("artifacts"));

            let response = TrainerWorkerRpcResponse {
                request_id: request.request_id.clone(),
                protocol: request.protocol,
                runtime_generation: request.runtime_generation.clone(),
                worker_version: "0.1.0".to_string(),
                success: true,
                payload: Some(
                    serde_json::to_value(BackendSession {
                        session_id: "job-pref-demo-binding-demo".to_string(),
                        backend_name: "pytorch_preference".to_string(),
                        method: PreferenceOptimizationMethod::Dpo,
                    })
                    .expect("payload"),
                ),
                error: None,
            };
            fs::write(
                responder_responses_dir.join(format!("{}.json", request.request_id)),
                serde_json::to_vec_pretty(&response).expect("response bytes"),
            )
            .expect("write response");
        });

        let session = backend.start_session(&request).expect("start session");
        assert_eq!(session.backend_name, "pytorch_preference");
        responder.join().expect("responder");
        assert!(fs::read_dir(&requests_dir)
            .expect("requests dir after rpc")
            .next()
            .is_none());
        assert!(fs::read_dir(&responses_dir)
            .expect("responses dir after rpc")
            .next()
            .is_none());
    }

    #[test]
    fn select_trainer_backend_uses_job_backend_kind() {
        let workspace = tempfile::tempdir().expect("tempdir");
        let seed = demo_seed(WorkloadKind::Dpo);
        let native_backend =
            select_trainer_backend(&seed, workspace.path().join("native"), None).expect("native");
        assert_eq!(native_backend.backend_name(), "zipml-native-preference");

        let mut pytorch_seed = seed;
        pytorch_seed.job.trainer_backend = ExternalTrainerBackend::PytorchWorker;
        let backend = select_trainer_backend(
            &pytorch_seed,
            workspace.path().join("pytorch"),
            Some(TrainerWorkerControlPlane::new(
                workspace.path().join("requests"),
                workspace.path().join("responses"),
                Duration::from_secs(2),
                TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
                "runtime-gen-test",
            )),
        )
        .expect("pytorch");
        assert_eq!(backend.backend_name(), "pytorch_preference");
    }

    #[test]
    fn pytorch_backend_runs_against_live_torch_worker() {
        let workspace = tempfile::tempdir().expect("tempdir");
        let requests_dir = workspace.path().join("requests");
        let responses_dir = workspace.path().join("responses");
        let control_dir = workspace.path().join("control");
        let checkpoints_dir = control_dir.join("checkpoints");
        fs::create_dir_all(&requests_dir).expect("requests dir");
        fs::create_dir_all(&responses_dir).expect("responses dir");
        fs::create_dir_all(&checkpoints_dir).expect("checkpoints dir");

        let worker_log = fs::File::create(workspace.path().join("torch-worker.log")).expect("log");
        let worker_err = worker_log.try_clone().expect("log clone");
        let python_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../python")
            .canonicalize()
            .expect("python root");
        let runtime_generation = "runtime-gen-live-test";
        let mut child = Command::new("python3")
            .arg("-m")
            .arg("torch_worker")
            .arg("--poll-interval-ms")
            .arg("20")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .env("PYTHONPATH", &python_root)
            .env("ZIPML_HOME", workspace.path())
            .env("ZIPML_NODE_ID", "node-test")
            .env("ZIPML_INSTALL_ID", "install-test")
            .env("ZIPML_WORKER_ID", "worker-pref-live")
            .env("ZIPML_RUNTIME_FAMILY", "preference")
            .env("ZIPML_TRAINER_PROTOCOL", "zipml_trainer_worker_v1")
            .env("ZIPML_RUNTIME_GENERATION", runtime_generation)
            .env("ZIPML_RUNTIME_VERSION", "0.1.0")
            .env("ZIPML_WORKER_CONTROL_DIR", &control_dir)
            .env("ZIPML_WORKER_REQUESTS_DIR", &requests_dir)
            .env("ZIPML_WORKER_RESPONSES_DIR", &responses_dir)
            .env(
                "ZIPML_WORKER_HEARTBEAT_PATH",
                control_dir.join("heartbeat.json"),
            )
            .env("ZIPML_WORKER_HEALTH_PATH", control_dir.join("health.json"))
            .env(
                "ZIPML_WORKER_METRICS_PATH",
                control_dir.join("metrics.json"),
            )
            .env(
                "ZIPML_WORKER_TERMINAL_STATE_PATH",
                control_dir.join("terminal-state.json"),
            )
            .env("ZIPML_WORKER_CHECKPOINTS_DIR", &checkpoints_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::from(worker_log))
            .stderr(Stdio::from(worker_err))
            .spawn()
            .expect("spawn torch worker");

        let seed = demo_seed(WorkloadKind::Dpo);
        let planner = PreferenceSession::open(seed.clone()).expect("open session");
        let step = planner
            .planned_steps()
            .expect("planned steps")
            .into_iter()
            .next()
            .expect("first step");
        let batch = demo_window_source(WorkloadKind::Dpo)
            .load_window(&step)
            .expect("load window");

        let mut backend = PytorchPreferenceBackend::new(
            workspace.path().join("artifacts"),
            TrainerWorkerControlPlane::new(
                requests_dir,
                responses_dir,
                Duration::from_secs(5),
                TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
                runtime_generation,
            ),
        )
        .expect("backend");
        let session = backend
            .start_session(&BackendStartRequest { seed: seed.clone() })
            .expect("start session");
        let result = backend
            .run_window(
                &session,
                &BackendWindowRequest {
                    step,
                    method: PreferenceOptimizationMethod::Dpo,
                    gradient_accumulation_steps: 2,
                    batch,
                },
            )
            .expect("run window");
        assert_eq!(result.window_result.pair_count, 4);

        let mut checkpoint = planner.checkpoint("pref-live-ckpt", "2026-07-02T00:00:00Z");
        checkpoint.backend_state_reference = Some(result.backend_state_reference.clone());
        backend
            .write_checkpoint(&session, &checkpoint)
            .expect("write checkpoint");

        let publication = PreferenceMetricPublication {
            publication_id: "pref-live-metrics".to_string(),
            job_id: seed.job.job_id.clone(),
            workload_kind: seed.job.workload_kind,
            method: PreferenceOptimizationMethod::Dpo,
            window_id: "window-1".to_string(),
            optimizer_steps_completed: result.optimizer_steps_completed,
            windows_committed: 1,
            mean_loss_micros: result.window_result.loss_micros,
            mean_reward_margin_micros: result.window_result.reward_margin_micros,
            chosen_rate_micros: 1_000_000,
            backend_state_reference: result.backend_state_reference.clone(),
            created_at: "2026-07-02T00:00:00Z".to_string(),
        };
        backend
            .publish_metrics(&session, &publication)
            .expect("publish metrics");

        assert!(workspace
            .path()
            .join("artifacts")
            .join("checkpoints")
            .join("pref-live-ckpt")
            .join("training_state.pt")
            .exists());
        assert!(workspace
            .path()
            .join("artifacts")
            .join("metrics")
            .join("pref-live-metrics.json")
            .exists());

        let _ = child.kill();
        let _ = child.wait();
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

fn env_required(name: &str) -> Result<String, PreferenceRuntimeError> {
    std::env::var(name).map_err(|_| {
        PreferenceRuntimeError::Backend(format!("missing required environment variable {name}"))
    })
}

fn next_request_id() -> String {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or(0);
    format!("preference-{nonce}")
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
