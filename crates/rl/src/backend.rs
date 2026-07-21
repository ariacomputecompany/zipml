use crate::types::{RlLearnerCheckpoint, RlRuntimeConfig, RlRuntimeError, RlRuntimeIdentity};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use shared::{
    ExternalTrainerBackend, ReplayTrace, RlPolicyPublicationRecord, RolloutSampleTrace,
    RolloutTraceEnvelope, TrainerWorkerCheckpointPayload, TrainerWorkerKind, TrainerWorkerPayload,
    TrainerWorkerProtocol, TrainerWorkerPublicationPayload, TrainerWorkerRequestPayload,
    TrainerWorkerRpcMethod, TrainerWorkerRpcRequest, TrainerWorkerRpcResponse,
    TrainerWorkerStartPayload, TrainingJob,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendSession {
    pub session_id: String,
    pub backend_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStartRequest {
    pub identity: RlRuntimeIdentity,
    pub config: RlRuntimeConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendUpdateRequest {
    pub update_id: String,
    pub target_policy_sequence: u64,
    pub admitted_replays: Vec<ReplayTrace>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendUpdateResult {
    pub committed_step: u64,
    pub backend_state_reference: String,
    pub applied_replay_trace_ids: Vec<String>,
}

pub trait RlTrainerBackend {
    fn backend_name(&self) -> &'static str;

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, RlRuntimeError>;

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError>;

    fn run_update(
        &mut self,
        session: &BackendSession,
        request: &BackendUpdateRequest,
    ) -> Result<BackendUpdateResult, RlRuntimeError>;

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError>;

    fn publish_policy(
        &mut self,
        session: &BackendSession,
        publication: &RlPolicyPublicationRecord,
    ) -> Result<(), RlRuntimeError>;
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

    pub fn from_env() -> Result<Self, RlRuntimeError> {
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
pub struct PytorchRlTrainerBackend {
    assets: NativeRlTrainerAssets,
    config: NativeRlConfig,
    control_plane: TrainerWorkerControlPlane,
}

#[derive(Debug, Clone)]
pub enum SelectedRlTrainerBackend {
    Native(NativeRlTrainerBackend),
    Pytorch(PytorchRlTrainerBackend),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NativeRlAlgorithm {
    Ppo,
    Grpo,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeRlTrainerAssets {
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_model_version_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeRlConfig {
    pub algorithm: NativeRlAlgorithm,
    pub learning_rate_micros: u64,
    pub clip_range_micros: u64,
    pub value_loss_coef_micros: u64,
    pub kl_coef_micros: u64,
    pub entropy_coef_micros: u64,
    pub max_grad_norm_micros: u64,
    pub minibatch_target_samples: usize,
    pub gradient_accumulation_steps: u32,
    pub reward_normalization_epsilon_micros: u64,
    pub off_policy_clip_micros: u64,
    pub initial_loss_scale: f64,
    pub artifact_root: PathBuf,
}

impl Default for NativeRlConfig {
    fn default() -> Self {
        Self {
            algorithm: NativeRlAlgorithm::Grpo,
            learning_rate_micros: 50_000,
            clip_range_micros: 200_000,
            value_loss_coef_micros: 500_000,
            kl_coef_micros: 80_000,
            entropy_coef_micros: 10_000,
            max_grad_norm_micros: 1_000_000,
            minibatch_target_samples: 8,
            gradient_accumulation_steps: 4,
            reward_normalization_epsilon_micros: 1_000,
            off_policy_clip_micros: 250_000,
            initial_loss_scale: 128.0,
            artifact_root: std::env::temp_dir().join("zipml-native-rl"),
        }
    }
}

impl NativeRlConfig {
    pub fn validate(self) -> Result<Self, RlRuntimeError> {
        if self.minibatch_target_samples == 0 {
            return Err(RlRuntimeError::Backend(
                "native rl backend requires minibatch_target_samples > 0".to_string(),
            ));
        }
        if self.gradient_accumulation_steps == 0 {
            return Err(RlRuntimeError::Backend(
                "native rl backend requires gradient_accumulation_steps > 0".to_string(),
            ));
        }
        if self.initial_loss_scale <= 0.0 {
            return Err(RlRuntimeError::Backend(
                "native rl backend requires initial_loss_scale > 0".to_string(),
            ));
        }
        fs::create_dir_all(self.artifact_root.join("checkpoints")).map_err(io_error)?;
        fs::create_dir_all(self.artifact_root.join("publications")).map_err(io_error)?;
        Ok(self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeRlUpdateSummary {
    pub update_id: String,
    pub algorithm: NativeRlAlgorithm,
    pub optimizer_step: u64,
    pub optimizer_steps_applied: u64,
    pub admitted_replay_count: usize,
    pub sample_count: usize,
    pub minibatch_count: usize,
    pub effective_learning_rate: f64,
    pub policy_loss: f64,
    pub value_loss: f64,
    pub kl_penalty: f64,
    pub entropy_bonus: f64,
    pub reward_mean: f64,
    pub reward_stddev: f64,
    pub normalized_advantage_mean: f64,
    pub importance_weight_mean: f64,
    pub gradient_norm: f64,
    pub clipped_gradient_norm: f64,
    pub value_bias: f64,
    pub off_policy_corrections: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeRlSessionSnapshot {
    pub session_id: String,
    pub job_id: String,
    pub policy_sequence: u64,
    pub optimizer_step: u64,
    pub published_policy_count: u64,
    pub processed_replay_count: u64,
    pub processed_sample_count: u64,
    pub processed_token_count: u64,
    pub running_reward_mean: f64,
    pub running_reward_variance: f64,
    pub running_kl_mean: f64,
    pub value_bias: f64,
    pub optimizer_momentum: f64,
    pub loss_scale: f64,
    pub last_backend_state_reference: String,
    pub last_checkpoint_id: Option<String>,
    pub last_update: Option<NativeRlUpdateSummary>,
    pub published_policy_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct PersistedNativeRlCheckpointState {
    checkpoint_id: String,
    session_id: String,
    backend_state_reference: String,
    job_id: String,
    model_version_id: String,
    adapter_version_id: Option<String>,
    reference_model_version_id: Option<String>,
    reward_model_version_id: Option<String>,
    verifier_model_version_id: Option<String>,
    policy_sequence: u64,
    optimizer_step: u64,
    snapshot: NativeRlSessionSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct PersistedNativeRlPublicationBundle {
    publication: RlPolicyPublicationRecord,
    backend_name: String,
    session_id: String,
}

#[derive(Debug, Clone)]
struct SurrogateSample {
    replay_trace_id: String,
    reward: f64,
    value_target: f64,
    kl_proxy: f64,
    entropy_proxy: f64,
    importance_weight: f64,
}

#[derive(Debug, Clone)]
pub struct NativeRlTrainerBackend {
    assets: NativeRlTrainerAssets,
    config: NativeRlConfig,
    sessions: BTreeMap<String, NativeRlSessionSnapshot>,
    checkpoints: BTreeMap<String, PersistedNativeRlCheckpointState>,
}

impl Default for NativeRlTrainerBackend {
    fn default() -> Self {
        Self::new(
            NativeRlTrainerAssets {
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                reference_model_version_id: Some("reference-v1".to_string()),
                reward_model_version_id: Some("reward-v1".to_string()),
                verifier_model_version_id: Some("verifier-v1".to_string()),
            },
            NativeRlConfig::default(),
        )
        .expect("default config should be valid")
    }
}

impl NativeRlTrainerBackend {
    pub fn new(
        assets: NativeRlTrainerAssets,
        config: NativeRlConfig,
    ) -> Result<Self, RlRuntimeError> {
        Ok(Self {
            assets,
            config: config.validate()?,
            sessions: BTreeMap::new(),
            checkpoints: BTreeMap::new(),
        })
    }

    pub fn session_snapshot(&self, session_id: &str) -> Option<&NativeRlSessionSnapshot> {
        self.sessions.get(session_id)
    }

    pub fn checkpoint_bundle_path(&self, checkpoint_id: &str) -> PathBuf {
        self.config
            .artifact_root
            .join("checkpoints")
            .join(checkpoint_id)
            .join("state.json")
    }

    pub fn publication_bundle_path(&self, publication_id: &str) -> PathBuf {
        self.config
            .artifact_root
            .join("publications")
            .join(format!("{publication_id}.json"))
    }

    fn session_mut(
        &mut self,
        session: &BackendSession,
    ) -> Result<&mut NativeRlSessionSnapshot, RlRuntimeError> {
        self.sessions.get_mut(&session.session_id).ok_or_else(|| {
            RlRuntimeError::Backend(format!("unknown native rl session {}", session.session_id))
        })
    }

    fn validate_start_request(&self, request: &BackendStartRequest) -> Result<(), RlRuntimeError> {
        if request.identity.job.model_version_id != self.assets.model_version_id {
            return Err(RlRuntimeError::Backend(format!(
                "native rl assets model {} does not match job model {}",
                self.assets.model_version_id, request.identity.job.model_version_id
            )));
        }
        if request.identity.job.adapter_version_id != self.assets.adapter_version_id {
            return Err(RlRuntimeError::Backend(format!(
                "native rl assets adapter {:?} does not match job adapter {:?}",
                self.assets.adapter_version_id, request.identity.job.adapter_version_id
            )));
        }
        Ok(())
    }

    fn validate_replay_versions(&self, replay: &ReplayTrace) -> Result<(), RlRuntimeError> {
        if let Some(expected) = self.assets.reference_model_version_id.as_ref() {
            if replay.reference_model_version_id.as_ref() != Some(expected) {
                return Err(RlRuntimeError::Backend(format!(
                    "replay {} reference model {:?} does not match backend reference {}",
                    replay.replay_trace_id, replay.reference_model_version_id, expected
                )));
            }
        }
        if let Some(expected) = self.assets.reward_model_version_id.as_ref() {
            if replay.reward_model_version_id.as_ref() != Some(expected) {
                return Err(RlRuntimeError::Backend(format!(
                    "replay {} reward model {:?} does not match backend reward {}",
                    replay.replay_trace_id, replay.reward_model_version_id, expected
                )));
            }
        }
        if let Some(expected) = self.assets.verifier_model_version_id.as_ref() {
            if replay.verifier_model_version_id.as_ref() != Some(expected) {
                return Err(RlRuntimeError::Backend(format!(
                    "replay {} verifier model {:?} does not match backend verifier {}",
                    replay.replay_trace_id, replay.verifier_model_version_id, expected
                )));
            }
        }
        Ok(())
    }

    fn checkpoint_directory(&self, checkpoint_id: &str) -> PathBuf {
        self.config
            .artifact_root
            .join("checkpoints")
            .join(checkpoint_id)
    }

    fn write_checkpoint_bundle(
        &mut self,
        checkpoint: &RlLearnerCheckpoint,
        snapshot: &NativeRlSessionSnapshot,
    ) -> Result<PersistedNativeRlCheckpointState, RlRuntimeError> {
        let bundle = PersistedNativeRlCheckpointState {
            checkpoint_id: checkpoint.record.checkpoint_id.clone(),
            session_id: snapshot.session_id.clone(),
            backend_state_reference: checkpoint.backend_state_reference.clone(),
            job_id: snapshot.job_id.clone(),
            model_version_id: self.assets.model_version_id.clone(),
            adapter_version_id: self.assets.adapter_version_id.clone(),
            reference_model_version_id: self.assets.reference_model_version_id.clone(),
            reward_model_version_id: self.assets.reward_model_version_id.clone(),
            verifier_model_version_id: self.assets.verifier_model_version_id.clone(),
            policy_sequence: checkpoint.policy_sequence,
            optimizer_step: checkpoint.committed_step,
            snapshot: snapshot.clone(),
        };
        let directory = self.checkpoint_directory(&checkpoint.record.checkpoint_id);
        fs::create_dir_all(&directory).map_err(io_error)?;
        fs::write(
            directory.join("state.json"),
            serde_json::to_vec_pretty(&bundle).map_err(json_error)?,
        )
        .map_err(io_error)?;
        Ok(bundle)
    }

    fn load_checkpoint_bundle(
        &self,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<PersistedNativeRlCheckpointState, RlRuntimeError> {
        let path = self.checkpoint_bundle_path(&checkpoint.record.checkpoint_id);
        let raw = fs::read_to_string(&path).map_err(io_error)?;
        let bundle: PersistedNativeRlCheckpointState =
            serde_json::from_str(&raw).map_err(json_error)?;
        if bundle.backend_state_reference != checkpoint.backend_state_reference {
            return Err(RlRuntimeError::Backend(format!(
                "checkpoint {} backend reference drifted from {} to {}",
                checkpoint.record.checkpoint_id,
                checkpoint.backend_state_reference,
                bundle.backend_state_reference
            )));
        }
        if bundle.job_id != checkpoint.record.job_id {
            return Err(RlRuntimeError::Backend(format!(
                "checkpoint {} job {} does not match persisted job {}",
                checkpoint.record.checkpoint_id, checkpoint.record.job_id, bundle.job_id
            )));
        }
        if bundle.model_version_id != self.assets.model_version_id
            || bundle.adapter_version_id != self.assets.adapter_version_id
            || bundle.reference_model_version_id != self.assets.reference_model_version_id
            || bundle.reward_model_version_id != self.assets.reward_model_version_id
            || bundle.verifier_model_version_id != self.assets.verifier_model_version_id
        {
            return Err(RlRuntimeError::Backend(format!(
                "checkpoint {} assets do not match current native rl backend assets",
                checkpoint.record.checkpoint_id
            )));
        }
        Ok(bundle)
    }

    fn persist_publication_bundle(
        &self,
        session: &BackendSession,
        publication: &RlPolicyPublicationRecord,
    ) -> Result<(), RlRuntimeError> {
        let bundle = PersistedNativeRlPublicationBundle {
            publication: publication.clone(),
            backend_name: self.backend_name().to_string(),
            session_id: session.session_id.clone(),
        };
        fs::write(
            self.publication_bundle_path(&publication.publication_id),
            serde_json::to_vec_pretty(&bundle).map_err(json_error)?,
        )
        .map_err(io_error)
    }

    fn replays_to_samples(
        &self,
        target_policy_sequence: u64,
        admitted_replays: &[ReplayTrace],
    ) -> Vec<SurrogateSample> {
        let mut samples = Vec::new();
        for replay in admitted_replays {
            if let Some(envelope) = load_rollout_envelope(replay) {
                let mut envelope_samples = samples_from_envelope(
                    replay,
                    &envelope,
                    target_policy_sequence,
                    self.config.off_policy_clip_micros,
                );
                if !envelope_samples.is_empty() {
                    samples.append(&mut envelope_samples);
                    continue;
                }
            }
            samples.extend(samples_from_metadata(
                replay,
                target_policy_sequence,
                self.config.off_policy_clip_micros,
            ));
        }
        samples
    }

    fn summarize_batch(
        &self,
        update_id: &str,
        samples: &[SurrogateSample],
        admitted_replay_count: usize,
        optimizer_step: u64,
        optimizer_steps_applied: u64,
        value_bias: f64,
    ) -> NativeRlUpdateSummary {
        let reward_mean = mean(samples.iter().map(|sample| sample.reward));
        let reward_stddev = stddev(samples.iter().map(|sample| sample.reward), reward_mean);
        let advantage_denominator = reward_stddev.max(micros_to_unit(
            self.config.reward_normalization_epsilon_micros,
        ));
        let minibatch_count = samples
            .len()
            .max(1)
            .div_ceil(self.config.minibatch_target_samples);
        let clip = micros_to_unit(self.config.clip_range_micros);
        let value_coef = micros_to_unit(self.config.value_loss_coef_micros);
        let kl_coef = micros_to_unit(self.config.kl_coef_micros);
        let entropy_coef = micros_to_unit(self.config.entropy_coef_micros);
        let effective_learning_rate = micros_to_unit(self.config.learning_rate_micros)
            / self.config.gradient_accumulation_steps as f64;

        let mut policy_loss = 0.0;
        let mut value_loss = 0.0;
        let mut kl_penalty = 0.0;
        let mut entropy_bonus = 0.0;
        let mut normalized_advantage_mean = 0.0;
        let mut importance_weight_mean = 0.0;
        let mut off_policy_corrections = 0_u64;

        match self.config.algorithm {
            NativeRlAlgorithm::Ppo => {
                for sample in samples {
                    let advantage = (sample.reward - reward_mean) / advantage_denominator;
                    let clipped_weight = sample.importance_weight.clamp(1.0 - clip, 1.0 + clip);
                    policy_loss += -advantage * clipped_weight;
                    value_loss += value_coef * (sample.value_target - value_bias).powi(2);
                    kl_penalty += kl_coef * sample.kl_proxy;
                    entropy_bonus += entropy_coef * sample.entropy_proxy;
                    normalized_advantage_mean += advantage;
                    importance_weight_mean += sample.importance_weight;
                    if (sample.importance_weight - clipped_weight).abs() > f64::EPSILON {
                        off_policy_corrections += 1;
                    }
                }
            }
            NativeRlAlgorithm::Grpo => {
                let grouped = group_mean_rewards(samples);
                for sample in samples {
                    let group_mean = grouped
                        .get(&sample.replay_trace_id)
                        .copied()
                        .unwrap_or(reward_mean);
                    let advantage = (sample.reward - group_mean) / advantage_denominator;
                    let clipped_weight = sample.importance_weight.clamp(1.0 - clip, 1.0 + clip);
                    policy_loss += -advantage * clipped_weight;
                    value_loss += value_coef * 0.5 * (sample.value_target - value_bias).abs();
                    kl_penalty += kl_coef * sample.kl_proxy;
                    entropy_bonus += entropy_coef * sample.entropy_proxy;
                    normalized_advantage_mean += advantage;
                    importance_weight_mean += sample.importance_weight;
                    if (sample.importance_weight - clipped_weight).abs() > f64::EPSILON {
                        off_policy_corrections += 1;
                    }
                }
            }
        }

        let count = samples.len().max(1) as f64;
        policy_loss /= count;
        value_loss /= count;
        kl_penalty /= count;
        entropy_bonus /= count;
        normalized_advantage_mean /= count;
        importance_weight_mean /= count;
        let gradient_norm = (policy_loss.abs() + value_loss + kl_penalty).sqrt();
        let clipped_gradient_norm =
            gradient_norm.min(micros_to_unit(self.config.max_grad_norm_micros));

        NativeRlUpdateSummary {
            update_id: update_id.to_string(),
            algorithm: self.config.algorithm,
            optimizer_step,
            optimizer_steps_applied,
            admitted_replay_count,
            sample_count: samples.len(),
            minibatch_count,
            effective_learning_rate,
            policy_loss,
            value_loss,
            kl_penalty,
            entropy_bonus,
            reward_mean,
            reward_stddev,
            normalized_advantage_mean,
            importance_weight_mean,
            gradient_norm,
            clipped_gradient_norm,
            value_bias,
            off_policy_corrections,
        }
    }
}

impl PytorchRlTrainerBackend {
    pub fn new(
        assets: NativeRlTrainerAssets,
        config: NativeRlConfig,
        control_plane: TrainerWorkerControlPlane,
    ) -> Result<Self, RlRuntimeError> {
        let config = config.validate()?;
        fs::create_dir_all(config.artifact_root.join("checkpoints")).map_err(io_error)?;
        fs::create_dir_all(config.artifact_root.join("publications")).map_err(io_error)?;
        fs::create_dir_all(&control_plane.requests_dir).map_err(io_error)?;
        fs::create_dir_all(&control_plane.responses_dir).map_err(io_error)?;
        Ok(Self {
            assets,
            config,
            control_plane,
        })
    }

    pub fn from_env(
        assets: NativeRlTrainerAssets,
        config: NativeRlConfig,
    ) -> Result<Self, RlRuntimeError> {
        Self::new(assets, config, TrainerWorkerControlPlane::from_env()?)
    }

    fn rpc<T: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        method: TrainerWorkerRpcMethod,
        session_id: Option<&str>,
        payload: &T,
    ) -> Result<R, RlRuntimeError> {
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
        fs::write(
            &request_path,
            serde_json::to_vec_pretty(&request).map_err(json_error)?,
        )
        .map_err(io_error)?;

        let deadline = std::time::Instant::now() + self.control_plane.timeout;
        while std::time::Instant::now() < deadline {
            if response_path.exists() {
                let response_body = fs::read_to_string(&response_path).map_err(io_error)?;
                cleanup_rpc_transport_files(&request_path, &response_path).map_err(io_error)?;
                let response: TrainerWorkerRpcResponse =
                    serde_json::from_str(&response_body).map_err(json_error)?;
                if response.protocol != self.control_plane.protocol {
                    return Err(RlRuntimeError::Backend(format!(
                        "trainer worker protocol mismatch: expected {:?}, got {:?}",
                        self.control_plane.protocol, response.protocol
                    )));
                }
                if response.runtime_generation != self.control_plane.runtime_generation {
                    return Err(RlRuntimeError::Backend(format!(
                        "trainer worker runtime generation mismatch: expected {}, got {}",
                        self.control_plane.runtime_generation, response.runtime_generation
                    )));
                }
                if response.worker_version.trim().is_empty() {
                    return Err(RlRuntimeError::Backend(
                        "trainer worker response missing worker_version".to_string(),
                    ));
                }
                if !response.success {
                    let message = response
                        .error
                        .map(|error| error.message)
                        .unwrap_or_else(|| "trainer worker request failed".to_string());
                    return Err(RlRuntimeError::Backend(message));
                }
                let payload = response.payload.ok_or_else(|| {
                    RlRuntimeError::Backend("trainer worker response payload missing".to_string())
                })?;
                return serde_json::from_value(payload).map_err(json_error);
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        cleanup_rpc_transport_files(&request_path, &response_path).map_err(io_error)?;

        Err(RlRuntimeError::Backend(format!(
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
    job: &TrainingJob,
    assets: NativeRlTrainerAssets,
    config: NativeRlConfig,
    control_plane: Option<TrainerWorkerControlPlane>,
) -> Result<SelectedRlTrainerBackend, RlRuntimeError> {
    match job.trainer_backend {
        ExternalTrainerBackend::ZipmlNative => Ok(SelectedRlTrainerBackend::Native(
            NativeRlTrainerBackend::new(assets, config)?,
        )),
        ExternalTrainerBackend::PytorchWorker => {
            Ok(SelectedRlTrainerBackend::Pytorch(match control_plane {
                Some(control_plane) => PytorchRlTrainerBackend::new(assets, config, control_plane),
                None => PytorchRlTrainerBackend::from_env(assets, config),
            }?))
        }
        backend => Err(RlRuntimeError::Backend(format!(
            "unsupported rl trainer backend: {backend:?}"
        ))),
    }
}

impl RlTrainerBackend for SelectedRlTrainerBackend {
    fn backend_name(&self) -> &'static str {
        match self {
            Self::Native(backend) => backend.backend_name(),
            Self::Pytorch(backend) => backend.backend_name(),
        }
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, RlRuntimeError> {
        match self {
            Self::Native(backend) => backend.start_session(request),
            Self::Pytorch(backend) => backend.start_session(request),
        }
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        match self {
            Self::Native(backend) => backend.restore_checkpoint(session, checkpoint),
            Self::Pytorch(backend) => backend.restore_checkpoint(session, checkpoint),
        }
    }

    fn run_update(
        &mut self,
        session: &BackendSession,
        request: &BackendUpdateRequest,
    ) -> Result<BackendUpdateResult, RlRuntimeError> {
        match self {
            Self::Native(backend) => backend.run_update(session, request),
            Self::Pytorch(backend) => backend.run_update(session, request),
        }
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        match self {
            Self::Native(backend) => backend.write_checkpoint(session, checkpoint),
            Self::Pytorch(backend) => backend.write_checkpoint(session, checkpoint),
        }
    }

    fn publish_policy(
        &mut self,
        session: &BackendSession,
        publication: &RlPolicyPublicationRecord,
    ) -> Result<(), RlRuntimeError> {
        match self {
            Self::Native(backend) => backend.publish_policy(session, publication),
            Self::Pytorch(backend) => backend.publish_policy(session, publication),
        }
    }
}

impl RlTrainerBackend for NativeRlTrainerBackend {
    fn backend_name(&self) -> &'static str {
        "zipml-native-rl"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, RlRuntimeError> {
        self.validate_start_request(request)?;
        let session = BackendSession {
            session_id: format!(
                "native-rl:{}:{}",
                request.identity.job.job_id, request.identity.assignment.device_id
            ),
            backend_name: self.backend_name().to_string(),
        };
        self.sessions
            .entry(session.session_id.clone())
            .or_insert_with(|| NativeRlSessionSnapshot {
                session_id: session.session_id.clone(),
                job_id: request.identity.job.job_id.clone(),
                policy_sequence: 0,
                optimizer_step: 0,
                published_policy_count: 0,
                processed_replay_count: 0,
                processed_sample_count: 0,
                processed_token_count: 0,
                running_reward_mean: 0.0,
                running_reward_variance: 0.0,
                running_kl_mean: 0.0,
                value_bias: 0.0,
                optimizer_momentum: 0.0,
                loss_scale: self.config.initial_loss_scale,
                last_backend_state_reference: format!("native-rl://{}/boot", session.session_id),
                last_checkpoint_id: None,
                last_update: None,
                published_policy_ids: Vec::new(),
            });
        Ok(session)
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        let persisted =
            if let Some(cached) = self.checkpoints.get(&checkpoint.backend_state_reference) {
                cached.clone()
            } else {
                self.load_checkpoint_bundle(checkpoint)?
            };
        self.sessions
            .insert(session.session_id.clone(), persisted.snapshot.clone());
        self.checkpoints
            .insert(checkpoint.backend_state_reference.clone(), persisted);
        Ok(())
    }

    fn run_update(
        &mut self,
        session: &BackendSession,
        request: &BackendUpdateRequest,
    ) -> Result<BackendUpdateResult, RlRuntimeError> {
        for replay in &request.admitted_replays {
            self.validate_replay_versions(replay)?;
        }
        let samples =
            self.replays_to_samples(request.target_policy_sequence, &request.admitted_replays);
        if samples.is_empty() {
            return Err(RlRuntimeError::Backend(format!(
                "native rl backend received no usable samples for {}",
                request.update_id
            )));
        }

        let minibatch_target_samples = self.config.minibatch_target_samples;
        let gradient_accumulation_steps = self.config.gradient_accumulation_steps as u64;
        let (current_optimizer_step, current_value_bias) = {
            let session_state = self.session_mut(session)?;
            (session_state.optimizer_step, session_state.value_bias)
        };
        let minibatch_count = samples.len().max(1).div_ceil(minibatch_target_samples) as u64;
        let optimizer_steps_applied = minibatch_count.div_ceil(gradient_accumulation_steps).max(1);
        let next_optimizer_step = current_optimizer_step.saturating_add(optimizer_steps_applied);
        let mut summary = self.summarize_batch(
            &request.update_id,
            &samples,
            request.admitted_replays.len(),
            next_optimizer_step,
            optimizer_steps_applied,
            current_value_bias,
        );
        let session_state = self.session_mut(session)?;
        let effective_learning_rate = summary.effective_learning_rate;

        session_state.optimizer_momentum = (session_state.optimizer_momentum
            * (1.0 - effective_learning_rate))
            + (summary.clipped_gradient_norm * effective_learning_rate);
        session_state.value_bias = (session_state.value_bias * (1.0 - effective_learning_rate))
            + (summary.reward_mean * effective_learning_rate);
        session_state.running_reward_mean =
            (session_state.running_reward_mean * 0.7) + (summary.reward_mean * 0.3);
        session_state.running_reward_variance =
            (session_state.running_reward_variance * 0.7) + (summary.reward_stddev.powi(2) * 0.3);
        session_state.running_kl_mean =
            (session_state.running_kl_mean * 0.7) + (summary.kl_penalty * 0.3);
        session_state.loss_scale = ((session_state.loss_scale * (1.0 - effective_learning_rate))
            .max(1.0))
            + (summary.entropy_bonus * effective_learning_rate);
        session_state.optimizer_step = next_optimizer_step;
        session_state.policy_sequence = request.target_policy_sequence;
        session_state.processed_replay_count += request.admitted_replays.len() as u64;
        session_state.processed_sample_count += samples.len() as u64;
        session_state.processed_token_count += request
            .admitted_replays
            .iter()
            .map(|trace| trace.token_count)
            .sum::<u64>();
        summary.value_bias = session_state.value_bias;
        session_state.last_backend_state_reference = format!(
            "native-rl://{}/policy-{}/step-{}",
            session.session_id, request.target_policy_sequence, next_optimizer_step
        );
        session_state.last_update = Some(summary);

        Ok(BackendUpdateResult {
            committed_step: next_optimizer_step,
            backend_state_reference: session_state.last_backend_state_reference.clone(),
            applied_replay_trace_ids: request
                .admitted_replays
                .iter()
                .map(|trace| trace.replay_trace_id.clone())
                .collect(),
        })
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        let snapshot = {
            let session_state = self.session_mut(session)?;
            session_state.last_checkpoint_id = Some(checkpoint.record.checkpoint_id.clone());
            session_state.last_backend_state_reference = checkpoint.backend_state_reference.clone();
            session_state.clone()
        };
        let bundle = self.write_checkpoint_bundle(checkpoint, &snapshot)?;
        self.checkpoints
            .insert(checkpoint.backend_state_reference.clone(), bundle);
        Ok(())
    }

    fn publish_policy(
        &mut self,
        session: &BackendSession,
        publication: &RlPolicyPublicationRecord,
    ) -> Result<(), RlRuntimeError> {
        let session_state = self.session_mut(session)?;
        session_state.policy_sequence = publication.policy.sequence;
        session_state.published_policy_count += 1;
        session_state
            .published_policy_ids
            .push(publication.publication_id.clone());
        self.persist_publication_bundle(session, publication)?;
        Ok(())
    }
}

fn prepare_rl_worker_start_contract(
    assets: &NativeRlTrainerAssets,
    config: &NativeRlConfig,
    request: &BackendStartRequest,
) -> Result<(Value, Value, Value), RlRuntimeError> {
    let reference_model_version_id =
        assets.reference_model_version_id.as_ref().ok_or_else(|| {
            RlRuntimeError::Backend(
                "pytorch rl backend requires reference_model_version_id".to_string(),
            )
        })?;
    if assets.model_version_id != request.identity.job.model_version_id {
        return Err(RlRuntimeError::Backend(
            "pytorch rl model asset does not match job model_version_id".to_string(),
        ));
    }

    let asset_root = config
        .artifact_root
        .join("assets")
        .join(&request.identity.job.job_id)
        .join(&assets.model_version_id)
        .join(reference_model_version_id);
    fs::create_dir_all(&asset_root).map_err(io_error)?;
    let config_path = asset_root.join("decoder_config.json");
    let policy_path = asset_root.join("policy_model.json");
    let reference_path = asset_root.join("reference_model.json");
    let revision_identity = format!(
        "{}:{}:{}",
        request.identity.job.job_id, assets.model_version_id, reference_model_version_id
    );
    write_json(
        &config_path,
        &json!({
            "model_family": "decoder_only_transformer_v1",
            "vocab_size": rl_worker_vocab().len(),
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "max_sequence_length": 64,
            "layer_norm_epsilon": 0.00001,
            "scoring_pooling": "last_token",
            "revision_identity": revision_identity,
        }),
    )?;
    let policy_state = decoder_only_rl_state(rl_worker_vocab().len(), 16, 32, 64);
    let reference_state = decoder_only_rl_state(rl_worker_vocab().len(), 16, 32, 64);
    write_json(&policy_path, &json!({ "state": policy_state }))?;
    write_json(&reference_path, &json!({ "state": reference_state }))?;

    let mut worker_request = serde_json::to_value(request).map_err(json_error)?;
    let job = worker_request
        .get_mut("identity")
        .and_then(Value::as_object_mut)
        .and_then(|identity| identity.get_mut("job"))
        .and_then(Value::as_object_mut)
        .ok_or_else(|| {
            RlRuntimeError::Backend("rl worker request missing identity.job".to_string())
        })?;
    job.insert(
        "reference_model_version_id".to_string(),
        Value::String(reference_model_version_id.clone()),
    );
    if let Some(reward_model_version_id) = &assets.reward_model_version_id {
        job.insert(
            "reward_model_version_id".to_string(),
            Value::String(reward_model_version_id.clone()),
        );
    }
    if let Some(verifier_model_version_id) = &assets.verifier_model_version_id {
        job.insert(
            "verifier_model_version_id".to_string(),
            Value::String(verifier_model_version_id.clone()),
        );
    }

    let worker_assets = json!({
        "tokenizer": {
            "vocab": rl_worker_vocab(),
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "unk_token_id": 3,
        },
        "model_config": {
            "path": config_path,
            "revision_identity": revision_identity,
            "tokenizer_revision": revision_identity,
        },
        "policy_model": {
            "path": policy_path,
            "revision_identity": revision_identity,
            "model_version_id": assets.model_version_id,
        },
        "reference_model": {
            "path": reference_path,
            "revision_identity": revision_identity,
            "model_version_id": reference_model_version_id,
        },
    });
    let mut worker_config = serde_json::to_value(config).map_err(json_error)?;
    let worker_config_object = worker_config
        .as_object_mut()
        .ok_or_else(|| RlRuntimeError::Backend("rl worker config must be an object".to_string()))?;
    worker_config_object.insert(
        "precision".to_string(),
        Value::String("float32".to_string()),
    );
    worker_config_object.insert(
        "weight_decay".to_string(),
        Value::Number(serde_json::Number::from(0)),
    );

    Ok((worker_request, worker_assets, worker_config))
}

fn rl_worker_vocab() -> Vec<&'static str> {
    vec![
        "<pad>",
        "<bos>",
        "<eos>",
        "<unk>",
        "first",
        "second",
        "prompt",
        "completion",
        "hello",
        "world",
        "unsafe",
        "sample",
        "response",
        "verified",
        "approved",
        "blocked",
    ]
}

fn decoder_only_rl_state(
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    max_sequence_length: usize,
) -> Value {
    json!({
        "model.embed_tokens.weight": matrix(vocab_size, hidden_size, 0.0),
        "model.embed_positions.weight": matrix(max_sequence_length, hidden_size, 0.0),
        "model.norm.weight": vector(hidden_size, 1.0),
        "model.layers.0.input_layernorm.weight": vector(hidden_size, 1.0),
        "model.layers.0.self_attn.q_proj.weight": matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.self_attn.k_proj.weight": matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.self_attn.v_proj.weight": matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.self_attn.o_proj.weight": matrix(hidden_size, hidden_size, 0.0),
        "model.layers.0.post_attention_layernorm.weight": vector(hidden_size, 1.0),
        "model.layers.0.mlp.gate_proj.weight": matrix(intermediate_size, hidden_size, 0.0),
        "model.layers.0.mlp.up_proj.weight": matrix(intermediate_size, hidden_size, 0.0),
        "model.layers.0.mlp.down_proj.weight": matrix(hidden_size, intermediate_size, 0.0),
        "lm_head.weight": matrix(vocab_size, hidden_size, 0.0),
        "lm_head.bias": vector(vocab_size, 0.0),
    })
}

fn matrix(rows: usize, cols: usize, value: f32) -> Vec<Vec<f32>> {
    vec![vec![value; cols]; rows]
}

fn vector(len: usize, value: f32) -> Vec<f32> {
    vec![value; len]
}

fn write_json(path: &Path, value: &Value) -> Result<(), RlRuntimeError> {
    fs::write(path, serde_json::to_vec_pretty(value).map_err(json_error)?).map_err(io_error)
}

fn prepare_rl_worker_update_request(
    request: &BackendUpdateRequest,
) -> Result<Value, RlRuntimeError> {
    let mut admitted_replays = Vec::new();
    for replay in &request.admitted_replays {
        let envelope = load_rollout_envelope(replay).ok_or_else(|| {
            RlRuntimeError::Backend(format!(
                "pytorch rl update requires canonical rollout trace envelope for replay {}",
                replay.replay_trace_id
            ))
        })?;
        let mut rollout_samples = Vec::new();
        for sample in &envelope.samples {
            let reward_score_micros = sample
                .reward
                .as_ref()
                .ok_or_else(|| {
                    RlRuntimeError::Backend(format!(
                        "pytorch rl replay {} sample {} missing reward attachment",
                        replay.replay_trace_id, sample.prompt_id
                    ))
                })?
                .score_micros;
            let verifier_verdict = sample
                .verifier
                .as_ref()
                .ok_or_else(|| {
                    RlRuntimeError::Backend(format!(
                        "pytorch rl replay {} sample {} missing verifier attachment",
                        replay.replay_trace_id, sample.prompt_id
                    ))
                })?
                .verdict
                .clone();
            let policy_logprob_micros = sample.policy_logprob_micros.ok_or_else(|| {
                RlRuntimeError::Backend(format!(
                    "pytorch rl replay {} sample {} missing policy_logprob_micros",
                    replay.replay_trace_id, sample.prompt_id
                ))
            })?;
            rollout_samples.push(json!({
                "prompt_id": sample.prompt_id,
                "prompt_text": sample.prompt_text,
                "completion_text": sample.completion_text,
                "completion_token_ids": sample.completion_token_ids,
                "output_token_count": sample.output_token_count,
                "policy_logprob_micros": policy_logprob_micros,
                "reference_logprob_micros": sample.reference_logprob_micros,
                "reward_score_micros": reward_score_micros,
                "verifier_verdict": verifier_verdict,
                "route_instability_event": false,
            }));
        }
        admitted_replays.push(json!({
            "replay_trace_id": envelope.replay_trace_id,
            "rollout_session_id": replay.rollout_session_id,
            "sample_count": envelope.sample_count,
            "token_count": envelope.token_count,
            "target_policy_sequence": request.target_policy_sequence,
            "rollout_samples": rollout_samples,
        }));
    }
    Ok(json!({
        "update_id": request.update_id,
        "target_policy_sequence": request.target_policy_sequence,
        "admitted_replays": admitted_replays,
    }))
}

impl RlTrainerBackend for PytorchRlTrainerBackend {
    fn backend_name(&self) -> &'static str {
        "pytorch_rl"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, RlRuntimeError> {
        let (worker_request, assets, config) =
            prepare_rl_worker_start_contract(&self.assets, &self.config, request)?;
        self.rpc(
            TrainerWorkerRpcMethod::StartSession,
            None,
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rl,
                TrainerWorkerStartPayload {
                    request: worker_request,
                    assets,
                    config,
                },
            ),
        )
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::RestoreCheckpoint,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rl,
                TrainerWorkerCheckpointPayload {
                    checkpoint: checkpoint.clone(),
                },
            ),
        )?;
        Ok(())
    }

    fn run_update(
        &mut self,
        session: &BackendSession,
        request: &BackendUpdateRequest,
    ) -> Result<BackendUpdateResult, RlRuntimeError> {
        let worker_request = prepare_rl_worker_update_request(request)?;
        self.rpc(
            TrainerWorkerRpcMethod::RunRlUpdate,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rl,
                TrainerWorkerRequestPayload {
                    request: worker_request,
                },
            ),
        )
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<(), RlRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::WriteCheckpoint,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rl,
                TrainerWorkerCheckpointPayload {
                    checkpoint: checkpoint.clone(),
                },
            ),
        )?;
        Ok(())
    }

    fn publish_policy(
        &mut self,
        session: &BackendSession,
        publication: &RlPolicyPublicationRecord,
    ) -> Result<(), RlRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::PublishPolicy,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rl,
                TrainerWorkerPublicationPayload {
                    publication: publication.clone(),
                },
            ),
        )?;
        Ok(())
    }
}

fn load_rollout_envelope(replay: &ReplayTrace) -> Option<RolloutTraceEnvelope> {
    let path = storage_uri_to_local_path(&replay.storage_uri)?;
    let raw = fs::read_to_string(path).ok()?;
    let envelope: RolloutTraceEnvelope = serde_json::from_str(&raw).ok()?;
    if envelope.replay_trace_id == replay.replay_trace_id {
        Some(envelope)
    } else {
        None
    }
}

fn storage_uri_to_local_path(storage_uri: &str) -> Option<&str> {
    if storage_uri.starts_with('/') {
        Some(storage_uri)
    } else {
        storage_uri
            .strip_prefix("file://")
            .or_else(|| storage_uri.strip_prefix("path://"))
    }
}

fn samples_from_envelope(
    replay: &ReplayTrace,
    envelope: &RolloutTraceEnvelope,
    target_policy_sequence: u64,
    off_policy_clip_micros: u64,
) -> Vec<SurrogateSample> {
    if envelope.samples.is_empty() {
        return samples_from_metadata(replay, target_policy_sequence, off_policy_clip_micros);
    }

    envelope
        .samples
        .iter()
        .map(|sample| SurrogateSample {
            replay_trace_id: replay.replay_trace_id.clone(),
            reward: reward_from_rollout_sample(sample),
            value_target: value_target_from_rollout_sample(sample),
            kl_proxy: kl_proxy_from_rollout_sample(sample, replay, target_policy_sequence),
            entropy_proxy: entropy_proxy_from_rollout_sample(sample),
            importance_weight: importance_weight_from_rollout_sample(
                sample,
                replay,
                off_policy_clip_micros,
            ),
        })
        .collect()
}

fn samples_from_metadata(
    replay: &ReplayTrace,
    target_policy_sequence: u64,
    off_policy_clip_micros: u64,
) -> Vec<SurrogateSample> {
    let synthetic_count = replay.sample_count.clamp(1, 8) as usize;
    let reward_seed = stable_fraction(&replay.content_hash);
    let base_reward =
        ((reward_seed * 2.0) - 1.0) + replay.reward_model_version_id.is_some() as u8 as f64;
    let value_target = (replay.token_count as f64 / replay.sample_count.max(1) as f64) / 128.0;
    let kl_proxy = (replay.max_logprob_drift_micros as f64 / 1_000_000.0)
        + (target_policy_sequence as f64 * 0.0);
    let off_policy_clip = micros_to_unit(off_policy_clip_micros);
    let importance_weight =
        (1.0 - (kl_proxy * 0.1)).clamp(1.0 - off_policy_clip, 1.0 + off_policy_clip);

    (0..synthetic_count)
        .map(|index| {
            let jitter = stable_fraction(&format!("{}:{index}", replay.replay_trace_id)) - 0.5;
            SurrogateSample {
                replay_trace_id: replay.replay_trace_id.clone(),
                reward: base_reward + jitter,
                value_target: value_target + (jitter * 0.1),
                kl_proxy,
                entropy_proxy: 0.15 + ((replay.sample_count as f64 % 5.0) * 0.01),
                importance_weight,
            }
        })
        .collect()
}

fn reward_from_rollout_sample(sample: &RolloutSampleTrace) -> f64 {
    let reward_score = sample
        .reward
        .as_ref()
        .map(|reward| reward.score_micros as f64 / 1_000_000.0)
        .unwrap_or_else(|| {
            verifier_reward(
                sample
                    .verifier
                    .as_ref()
                    .map(|verifier| verifier.verdict.as_str()),
            )
        });
    let length_bonus = sample.output_token_count as f64 / 512.0;
    reward_score + length_bonus
}

fn value_target_from_rollout_sample(sample: &RolloutSampleTrace) -> f64 {
    (sample.total_token_count as f64 / 256.0)
        + sample
            .observed_logprob_drift_micros
            .map(|drift| drift as f64 / 5_000_000.0)
            .unwrap_or(0.0)
}

fn kl_proxy_from_rollout_sample(
    sample: &RolloutSampleTrace,
    replay: &ReplayTrace,
    target_policy_sequence: u64,
) -> f64 {
    let explicit_kl = match (
        sample.policy_logprob_micros,
        sample.reference_logprob_micros,
    ) {
        (Some(policy), Some(reference)) => {
            ((policy - reference).unsigned_abs() as f64 / 1_000_000.0).max(0.0)
        }
        _ => 0.0,
    };
    let drift = sample
        .observed_logprob_drift_micros
        .unwrap_or(replay.max_logprob_drift_micros) as f64
        / 1_000_000.0;
    let sequence_gap = target_policy_sequence.saturating_sub(sample.policy_sequence) as f64 * 0.05;
    explicit_kl + drift + sequence_gap
}

fn entropy_proxy_from_rollout_sample(sample: &RolloutSampleTrace) -> f64 {
    let length_ratio = sample.output_token_count as f64 / (sample.total_token_count.max(1) as f64);
    (0.1 + length_ratio).min(1.0)
}

fn importance_weight_from_rollout_sample(
    sample: &RolloutSampleTrace,
    replay: &ReplayTrace,
    off_policy_clip_micros: u64,
) -> f64 {
    let off_policy_clip = micros_to_unit(off_policy_clip_micros);
    if let (Some(policy), Some(reference)) = (
        sample.policy_logprob_micros,
        sample.reference_logprob_micros,
    ) {
        let ratio = ((policy - reference) as f64 / 1_000_000.0).exp();
        return ratio.clamp(1.0 - off_policy_clip, 1.0 + off_policy_clip);
    }
    let drift = sample
        .observed_logprob_drift_micros
        .unwrap_or(replay.max_logprob_drift_micros) as f64
        / 1_000_000.0;
    let raw = 1.0 - drift.min(0.5);
    raw.clamp(1.0 - off_policy_clip, 1.0 + off_policy_clip)
}

fn verifier_reward(verdict: Option<&str>) -> f64 {
    match verdict {
        Some("pass") | Some("accepted") => 1.0,
        Some("retry") => -0.25,
        Some("fail") | Some("rejected") => -1.0,
        Some(_) | None => 0.0,
    }
}

fn stable_fraction(value: &str) -> f64 {
    let hash = value.bytes().fold(0_u64, |acc, byte| {
        acc.wrapping_mul(131).wrapping_add(u64::from(byte) + 17)
    });
    (hash % 10_000) as f64 / 10_000.0
}

fn micros_to_unit(micros: u64) -> f64 {
    micros as f64 / 1_000_000.0
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0_u64), |(sum, count), value| (sum + value, count + 1));
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

fn stddev(values: impl Iterator<Item = f64>, mean: f64) -> f64 {
    let (sum_sq, count) = values.fold((0.0, 0_u64), |(sum_sq, count), value| {
        (sum_sq + (value - mean).powi(2), count + 1)
    });
    if count <= 1 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    }
}

fn group_mean_rewards(samples: &[SurrogateSample]) -> BTreeMap<String, f64> {
    let mut grouped: BTreeMap<String, (f64, u64)> = BTreeMap::new();
    for sample in samples {
        let entry = grouped
            .entry(sample.replay_trace_id.clone())
            .or_insert((0.0, 0));
        entry.0 += sample.reward;
        entry.1 += 1;
    }
    grouped
        .into_iter()
        .map(|(replay_trace_id, (sum, count))| (replay_trace_id, sum / count as f64))
        .collect()
}

fn io_error(error: std::io::Error) -> RlRuntimeError {
    RlRuntimeError::Backend(error.to_string())
}

fn json_error(error: serde_json::Error) -> RlRuntimeError {
    RlRuntimeError::Backend(error.to_string())
}

fn env_required(name: &str) -> Result<String, RlRuntimeError> {
    std::env::var(name).map_err(|_| {
        RlRuntimeError::Backend(format!("missing required environment variable {name}"))
    })
}

fn next_request_id() -> String {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or(0);
    format!("rl-{nonce}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{RlLearnerCheckpoint, RlRuntimeConfig, RlRuntimeIdentity};
    use shared::{
        CheckpointPublicationRecord, ExternalTrainerBackend, PersistedCheckpointRecord,
        RlPolicyVersion, RoleAssignment, RoleGroup, RoleKind, RolloutDeterminismMode,
        RolloutParityMitigation, RolloutRoutingProvenance, RuntimeFamily, RuntimeOwnershipMode,
        TrainingJob, WorkSegment, WorkloadKind,
    };
    use std::env;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::Duration;
    use time::OffsetDateTime;

    #[test]
    fn native_backend_runs_update_writes_checkpoint_and_restores() {
        let root = artifact_root("restore");
        let mut backend = build_backend(&root).expect("backend");
        let session = backend
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("session should start");
        let replay = replay_with_trace_file("replay-a", 7, 220_000, "pass");

        let result = backend
            .run_update(
                &session,
                &BackendUpdateRequest {
                    update_id: "update-1".to_string(),
                    target_policy_sequence: 7,
                    admitted_replays: vec![replay.clone()],
                },
            )
            .expect("update should run");
        let checkpoint = checkpoint(
            "ckpt-1",
            &result.backend_state_reference,
            result.committed_step,
        );
        backend
            .write_checkpoint(&session, &checkpoint)
            .expect("checkpoint should persist");
        assert!(backend.checkpoint_bundle_path("ckpt-1").exists());

        let before_restore = backend
            .session_snapshot(&session.session_id)
            .expect("session snapshot")
            .clone();
        assert_eq!(before_restore.optimizer_step, result.committed_step);
        assert_eq!(before_restore.policy_sequence, 7);
        assert_eq!(before_restore.processed_replay_count, 1);
        assert_eq!(before_restore.last_checkpoint_id.as_deref(), Some("ckpt-1"));

        let mut resumed_backend = build_backend(&root).expect("resumed backend");
        let next_session = resumed_backend
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("session should restart");
        resumed_backend
            .restore_checkpoint(&next_session, &checkpoint)
            .expect("restore should succeed");
        let restored = resumed_backend
            .session_snapshot(&next_session.session_id)
            .expect("restored snapshot");
        assert_eq!(restored.optimizer_step, before_restore.optimizer_step);
        assert_eq!(
            restored.processed_sample_count,
            before_restore.processed_sample_count
        );
        assert_eq!(restored.last_checkpoint_id.as_deref(), Some("ckpt-1"));
    }

    #[test]
    fn native_backend_tracks_publications() {
        let root = artifact_root("publication");
        let mut backend = NativeRlTrainerBackend::new(
            trainer_assets(),
            NativeRlConfig {
                algorithm: NativeRlAlgorithm::Grpo,
                artifact_root: root.clone(),
                ..NativeRlConfig::default()
            },
        )
        .expect("config valid");
        let session = backend
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("session should start");
        let replay = replay_from_metadata("replay-grpo");
        let result = backend
            .run_update(
                &session,
                &BackendUpdateRequest {
                    update_id: "update-grpo".to_string(),
                    target_policy_sequence: 9,
                    admitted_replays: vec![replay],
                },
            )
            .expect("update should run");
        let checkpoint = checkpoint(
            "ckpt-grpo",
            &result.backend_state_reference,
            result.committed_step,
        );
        backend
            .write_checkpoint(&session, &checkpoint)
            .expect("checkpoint should persist");
        backend
            .publish_policy(
                &session,
                &RlPolicyPublicationRecord {
                    publication_id: "pub-9".to_string(),
                    commit_id: "commit-9".to_string(),
                    job_id: "job-rl-1".to_string(),
                    checkpoint_id: "ckpt-grpo".to_string(),
                    policy: RlPolicyVersion {
                        publication_id: "pub-9".to_string(),
                        model_version_id: "model-v1".to_string(),
                        adapter_version_id: Some("adapter-v1".to_string()),
                        sequence: 9,
                        published_at: "2026-07-01T00:02:00Z".to_string(),
                    },
                    replay_trace_ids: vec!["replay-grpo".to_string()],
                    published_at: "2026-07-01T00:02:00Z".to_string(),
                },
            )
            .expect("publish should succeed");

        let snapshot = backend
            .session_snapshot(&session.session_id)
            .expect("snapshot should exist");
        assert_eq!(snapshot.policy_sequence, 9);
        assert_eq!(snapshot.published_policy_count, 1);
        assert_eq!(snapshot.published_policy_ids, vec!["pub-9".to_string()]);
        assert_eq!(
            snapshot.last_update.as_ref().map(|update| update.algorithm),
            Some(NativeRlAlgorithm::Grpo)
        );
        let publication_path = backend.publication_bundle_path("pub-9");
        assert!(publication_path.exists());
        let persisted = fs::read_to_string(publication_path).expect("publication bundle");
        assert!(persisted.contains("\"publication_id\": \"pub-9\""));
        assert!(persisted.contains("\"checkpoint_id\": \"ckpt-grpo\""));
    }

    #[test]
    fn native_backend_rejects_model_identity_drift() {
        let root = artifact_root("identity");
        let backend = NativeRlTrainerBackend::new(
            NativeRlTrainerAssets {
                model_version_id: "other-model".to_string(),
                ..trainer_assets()
            },
            NativeRlConfig {
                artifact_root: root,
                ..NativeRlConfig::default()
            },
        )
        .expect("config valid");
        let mut backend = backend;
        let error = backend
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect_err("mismatched model should fail");
        assert!(error.to_string().contains("does not match job model"));
    }

    #[test]
    fn native_backend_rejects_restore_when_assets_drift() {
        let root = artifact_root("restore-drift");
        let mut writer = build_backend(&root).expect("writer backend");
        let session = writer
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("session");
        let replay = replay_with_trace_file("replay-restore-drift", 7, 240_000, "pass");
        let result = writer
            .run_update(
                &session,
                &BackendUpdateRequest {
                    update_id: "update-restore-drift".to_string(),
                    target_policy_sequence: 7,
                    admitted_replays: vec![replay],
                },
            )
            .expect("update");
        let checkpoint = checkpoint(
            "ckpt-restore-drift",
            &result.backend_state_reference,
            result.committed_step,
        );
        writer
            .write_checkpoint(&session, &checkpoint)
            .expect("checkpoint");

        let mut reader = NativeRlTrainerBackend::new(
            NativeRlTrainerAssets {
                reward_model_version_id: Some("reward-v2".to_string()),
                ..trainer_assets()
            },
            NativeRlConfig {
                artifact_root: root,
                ..NativeRlConfig::default()
            },
        )
        .expect("reader backend");
        let resumed = reader
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("resumed session");
        let error = reader
            .restore_checkpoint(&resumed, &checkpoint)
            .expect_err("asset drift should fail");
        assert!(error
            .to_string()
            .contains("assets do not match current native rl backend assets"));
    }

    #[test]
    fn native_backend_applies_gradient_accumulation_and_off_policy_clipping() {
        let root = artifact_root("config-driven");
        let mut backend = NativeRlTrainerBackend::new(
            trainer_assets(),
            NativeRlConfig {
                algorithm: NativeRlAlgorithm::Ppo,
                minibatch_target_samples: 1,
                gradient_accumulation_steps: 4,
                off_policy_clip_micros: 50_000,
                artifact_root: root,
                ..NativeRlConfig::default()
            },
        )
        .expect("config valid");
        let session = backend
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("session");
        let replay = replay_with_trace_file("replay-config", 7, 300_000, "pass");

        let result = backend
            .run_update(
                &session,
                &BackendUpdateRequest {
                    update_id: "update-config".to_string(),
                    target_policy_sequence: 7,
                    admitted_replays: vec![replay],
                },
            )
            .expect("update");

        assert_eq!(result.committed_step, 1);
        let snapshot = backend
            .session_snapshot(&session.session_id)
            .expect("snapshot");
        let update = snapshot.last_update.as_ref().expect("update summary");
        assert_eq!(update.minibatch_count, 2);
        assert_eq!(update.optimizer_steps_applied, 1);
        assert!(update.effective_learning_rate > 0.0);
        assert!(update.importance_weight_mean <= 1.05);
        assert!(update.importance_weight_mean >= 0.95);
    }

    #[test]
    fn pytorch_backend_client_emits_rl_worker_contract() {
        let root = artifact_root("pytorch-contract");
        let requests_dir = root.join("requests");
        let responses_dir = root.join("responses");
        fs::create_dir_all(&requests_dir).expect("requests dir");
        fs::create_dir_all(&responses_dir).expect("responses dir");

        let mut backend = PytorchRlTrainerBackend::new(
            trainer_assets(),
            NativeRlConfig {
                artifact_root: root.clone(),
                ..NativeRlConfig::default()
            },
            TrainerWorkerControlPlane::new(
                requests_dir.clone(),
                responses_dir.clone(),
                Duration::from_secs(2),
                TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
                "runtime-gen-test",
            ),
        )
        .expect("backend");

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
            assert_eq!(request.payload["trainer_kind"], "rl");
            assert_eq!(
                request.payload["request"]["identity"]["job"]["job_id"],
                "job-rl-1"
            );

            let response = TrainerWorkerRpcResponse {
                request_id: request.request_id.clone(),
                protocol: request.protocol,
                runtime_generation: request.runtime_generation.clone(),
                worker_version: "0.1.0".to_string(),
                success: true,
                payload: Some(
                    serde_json::to_value(BackendSession {
                        session_id: "native-rl:job-rl-1:device-1".to_string(),
                        backend_name: "pytorch_rl".to_string(),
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

        let session = backend
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("start session");
        assert_eq!(session.backend_name, "pytorch_rl");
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
        let root = artifact_root("select-backend");
        let native_job = identity().job;
        let native_backend = select_trainer_backend(
            &native_job,
            trainer_assets(),
            NativeRlConfig {
                artifact_root: root.join("native"),
                ..NativeRlConfig::default()
            },
            None,
        )
        .expect("native backend");
        assert_eq!(native_backend.backend_name(), "zipml-native-rl");

        let mut pytorch_job = native_job;
        pytorch_job.trainer_backend = ExternalTrainerBackend::PytorchWorker;
        let pytorch_backend = select_trainer_backend(
            &pytorch_job,
            trainer_assets(),
            NativeRlConfig {
                artifact_root: root.join("pytorch"),
                ..NativeRlConfig::default()
            },
            Some(TrainerWorkerControlPlane::new(
                root.join("requests"),
                root.join("responses"),
                Duration::from_secs(2),
                TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
                "runtime-gen-test",
            )),
        )
        .expect("pytorch backend");
        assert_eq!(pytorch_backend.backend_name(), "pytorch_rl");
    }

    #[test]
    fn pytorch_backend_runs_against_live_torch_worker() {
        let root = artifact_root("pytorch-live");
        let requests_dir = root.join("requests");
        let responses_dir = root.join("responses");
        let control_dir = root.join("control");
        let checkpoints_dir = control_dir.join("checkpoints");
        fs::create_dir_all(&requests_dir).expect("requests dir");
        fs::create_dir_all(&responses_dir).expect("responses dir");
        fs::create_dir_all(&checkpoints_dir).expect("checkpoints dir");

        let worker_log = fs::File::create(root.join("torch-worker.log")).expect("log");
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
            .env("ZIPML_HOME", &root)
            .env("ZIPML_NODE_ID", "node-test")
            .env("ZIPML_INSTALL_ID", "install-test")
            .env("ZIPML_WORKER_ID", "worker-rl-live")
            .env("ZIPML_RUNTIME_FAMILY", "rl")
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

        let mut backend = PytorchRlTrainerBackend::new(
            trainer_assets(),
            NativeRlConfig {
                artifact_root: root.clone(),
                ..NativeRlConfig::default()
            },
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
            .start_session(&BackendStartRequest {
                identity: identity(),
                config: RlRuntimeConfig::default(),
            })
            .expect("start session");
        let replay = replay_with_trace_file("replay-live", 7, 220_000, "pass");
        let result = backend
            .run_update(
                &session,
                &BackendUpdateRequest {
                    update_id: "update-live".to_string(),
                    target_policy_sequence: 7,
                    admitted_replays: vec![replay.clone()],
                },
            )
            .expect("run update");
        assert_eq!(result.committed_step, 1);

        let checkpoint = checkpoint(
            "ckpt-live",
            &result.backend_state_reference,
            result.committed_step,
        );
        backend
            .write_checkpoint(&session, &checkpoint)
            .expect("write checkpoint");
        backend
            .publish_policy(
                &session,
                &RlPolicyPublicationRecord {
                    publication_id: "pub-live".to_string(),
                    commit_id: "commit-live".to_string(),
                    job_id: "job-rl-1".to_string(),
                    checkpoint_id: "ckpt-live".to_string(),
                    policy: RlPolicyVersion {
                        publication_id: "pub-live".to_string(),
                        model_version_id: "model-v1".to_string(),
                        adapter_version_id: Some("adapter-v1".to_string()),
                        sequence: 7,
                        published_at: "2026-07-02T00:00:00Z".to_string(),
                    },
                    replay_trace_ids: vec!["replay-live".to_string()],
                    published_at: "2026-07-02T00:00:00Z".to_string(),
                },
            )
            .expect("publish policy");

        assert!(root
            .join("checkpoints")
            .join("ckpt-live")
            .join("training_state.pt")
            .exists());
        assert!(root.join("publications").join("pub-live.json").exists());

        let _ = child.kill();
        let _ = child.wait();
    }

    fn build_backend(root: &Path) -> Result<NativeRlTrainerBackend, RlRuntimeError> {
        NativeRlTrainerBackend::new(
            trainer_assets(),
            NativeRlConfig {
                artifact_root: root.to_path_buf(),
                ..NativeRlConfig::default()
            },
        )
    }

    fn trainer_assets() -> NativeRlTrainerAssets {
        NativeRlTrainerAssets {
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            reference_model_version_id: Some("reference-v1".to_string()),
            reward_model_version_id: Some("reward-v1".to_string()),
            verifier_model_version_id: Some("verifier-v1".to_string()),
        }
    }

    fn artifact_root(scope: &str) -> PathBuf {
        env::temp_dir().join(format!(
            "zipml-native-rl-tests-{scope}-{}",
            OffsetDateTime::now_utc().unix_timestamp_nanos()
        ))
    }

    fn identity() -> RlRuntimeIdentity {
        RlRuntimeIdentity {
            job: TrainingJob {
                job_id: "job-rl-1".to_string(),
                network_id: "net-1".to_string(),
                workload_kind: WorkloadKind::RlLearn,
                runtime_family: RuntimeFamily::Rl,
                runtime_mode: shared::RuntimeMode::AsyncTrain,
                ownership_mode: RuntimeOwnershipMode::ZipmlOwnsLoop,
                trainer_backend: ExternalTrainerBackend::ZipmlNative,
                status: "queued".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                dataset_shard_ids: Vec::new(),
                replay_trace_ids: vec!["replay-a".to_string()],
                required_roles: vec![RoleKind::Learner],
                target_global_batch_size: 8,
                target_micro_batch_size: 2,
                gradient_accumulation_steps: 4,
                max_steps: None,
                max_samples: None,
                created_at: "2026-07-01T00:00:00Z".to_string(),
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            },
            assignment: RoleAssignment {
                assignment_id: "assign-1".to_string(),
                job_id: "job-rl-1".to_string(),
                network_id: "net-1".to_string(),
                device_id: "device-1".to_string(),
                workload_kind: WorkloadKind::RlLearn,
                role: RoleKind::Learner,
                execution_plan: shared::ExecutionPlan {
                    plan_id: "plan-1".to_string(),
                    runtime_mode: shared::RuntimeMode::AsyncTrain,
                    role_groups: vec![RoleGroup {
                        group_id: "learner-group".to_string(),
                        execution_island_id: "island-1".to_string(),
                        workload_kind: WorkloadKind::RlLearn,
                        role: RoleKind::Learner,
                        model_family: "llm".to_string(),
                        compatibility_class:
                            shared::ProviderCompatibilityClass::HeterogeneousPortable,
                        backend_contract_hash: None,
                        fast_path_eligible: true,
                        protocol_class:
                            shared::ExecutionProtocolClass::ProviderHeterogeneousPortableRing,
                        island_class:
                            shared::ExecutionIslandClass::ProviderHeterogeneousPortablePod,
                        transport_tier: shared::TransportCapabilityTier::DirectPreferred,
                        total_capacity_units: 1,
                        members: Vec::new(),
                        peer_punch_plans: Vec::new(),
                    }],
                    auxiliary_groups: Vec::new(),
                    segments: vec![WorkSegment {
                        segment_id: "seg-1".to_string(),
                        session_id: "session-1".to_string(),
                        role_group_id: "learner-group".to_string(),
                        execution_island_id: "island-1".to_string(),
                        workload_kind: WorkloadKind::RlLearn,
                        role: RoleKind::Learner,
                        model_version_id: "model-v1".to_string(),
                        dataset_shard_ids: Vec::new(),
                        replay_trace_ids: vec!["replay-a".to_string()],
                        participant_device_ids: vec!["device-1".to_string()],
                    }],
                    initial_segment_id: "seg-1".to_string(),
                },
                active_segment: WorkSegment {
                    segment_id: "seg-1".to_string(),
                    session_id: "session-1".to_string(),
                    role_group_id: "learner-group".to_string(),
                    execution_island_id: "island-1".to_string(),
                    workload_kind: WorkloadKind::RlLearn,
                    role: RoleKind::Learner,
                    model_version_id: "model-v1".to_string(),
                    dataset_shard_ids: Vec::new(),
                    replay_trace_ids: vec!["replay-a".to_string()],
                    participant_device_ids: vec!["device-1".to_string()],
                },
            },
        }
    }

    fn checkpoint(
        checkpoint_id: &str,
        backend_state_reference: &str,
        committed_step: u64,
    ) -> RlLearnerCheckpoint {
        RlLearnerCheckpoint {
            record: PersistedCheckpointRecord {
                checkpoint_id: checkpoint_id.to_string(),
                job_id: "job-rl-1".to_string(),
                session_id: "session-1".to_string(),
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                workload_kind: WorkloadKind::RlLearn,
                role: RoleKind::Learner,
                state_sequence_position: Some(7),
                size_bytes: 1024,
                content_hash: "sha256:checkpoint".to_string(),
                storage_uri: "checkpoint://net-1/ckpt-1".to_string(),
                artifact_manifest_id: None,
                storage_tier: Some("hot".to_string()),
                checksum_algorithm: Some("sha256".to_string()),
                parallelism_layout: None,
                restore_compatibility: None,
                created_at: "2026-07-01T00:01:00Z".to_string(),
            },
            publication: CheckpointPublicationRecord {
                publication_id: format!("{checkpoint_id}-pub"),
                checkpoint_id: checkpoint_id.to_string(),
                device_id: "device-1".to_string(),
                network_id: "net-1".to_string(),
                status: "published".to_string(),
                publication_uri: Some(format!("checkpoint-publication://{checkpoint_id}")),
                publication_tier: Some("hot".to_string()),
                created_at: "2026-07-01T00:01:00Z".to_string(),
            },
            artifact_manifest: shared::ArtifactManifestRecord {
                manifest_id: format!("{checkpoint_id}-manifest"),
                artifact_id: checkpoint_id.to_string(),
                artifact_kind: shared::ArtifactKind::ModelCheckpoint,
                format: shared::ArtifactFormat::Safetensors,
                job_id: "job-rl-1".to_string(),
                workload_kind: WorkloadKind::RlLearn,
                role: RoleKind::Learner,
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                created_by_device_id: "device-1".to_string(),
                size_bytes: 1024,
                chunk_size_bytes: 1024,
                checksum: shared::ArtifactChecksum {
                    algorithm: shared::IntegrityAlgorithm::Sha256,
                    value: "sha256:checkpoint".to_string(),
                },
                components: Vec::new(),
                chunks: Vec::new(),
                tiers: Vec::new(),
                parallelism_layout: None,
                checkpoint_restore_compatibility: None,
                created_at: "2026-07-01T00:01:00Z".to_string(),
            },
            tier_locations: Vec::new(),
            optimizer_state_shards: Vec::new(),
            backend_state_reference: backend_state_reference.to_string(),
            committed_step,
            policy_sequence: 7,
            admitted_replay_trace_ids: vec!["replay-a".to_string()],
            applied_replay_trace_ids: vec!["replay-a".to_string()],
        }
    }

    fn replay_from_metadata(replay_trace_id: &str) -> ReplayTrace {
        ReplayTrace {
            replay_trace_id: replay_trace_id.to_string(),
            job_id: "job-rl-1".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_model_version_id: "actor-model-v1".to_string(),
            reference_model_version_id: Some("reference-v1".to_string()),
            reward_model_version_id: Some("reward-v1".to_string()),
            verifier_model_version_id: Some("verifier-v1".to_string()),
            rollout_engine_id: "engine-1".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 20_000,
            parity_mitigation: RolloutParityMitigation::MaskedImportanceSampling,
            routing_provenance: RolloutRoutingProvenance::default(),
            sample_count: 4,
            token_count: 128,
            storage_uri: "checkpoint://unavailable".to_string(),
            content_hash: format!("sha256:{replay_trace_id}"),
            created_at: "2026-07-01T00:00:30Z".to_string(),
        }
    }

    fn replay_with_trace_file(
        replay_trace_id: &str,
        policy_sequence: u64,
        reward_micros: i64,
        verdict: &str,
    ) -> ReplayTrace {
        let mut replay = replay_from_metadata(replay_trace_id);
        let envelope = RolloutTraceEnvelope {
            replay_trace_id: replay_trace_id.to_string(),
            rollout_shard_id: "shard-1".to_string(),
            job_id: "job-rl-1".to_string(),
            rollout_session_id: "rollout-1".to_string(),
            actor_device_id: "device-actor-1".to_string(),
            actor_mode: shared::ActorMode::Training,
            actor_model_version_id: "actor-model-v1".to_string(),
            policy_sequence,
            reference_model_version_id: Some("reference-v1".to_string()),
            reward_model_version_id: Some("reward-v1".to_string()),
            verifier_model_version_id: Some("verifier-v1".to_string()),
            rollout_engine_id: "engine-1".to_string(),
            rollout_backend: "zipml-rollout-test-fixture".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 20_000,
            parity_mitigation: RolloutParityMitigation::MaskedImportanceSampling,
            routing_provenance: RolloutRoutingProvenance::default(),
            sample_count: 2,
            token_count: 96,
            started_at: "2026-07-01T00:00:00Z".to_string(),
            completed_at: "2026-07-01T00:00:05Z".to_string(),
            samples: vec![
                RolloutSampleTrace {
                    prompt_id: "p1".to_string(),
                    prompt_text: "first prompt".to_string(),
                    completion_token_ids: vec![101, 102, 103, 104],
                    input_token_count: 12,
                    output_token_count: 20,
                    total_token_count: 32,
                    completion_text: "first completion".to_string(),
                    actor_model_version_id: "actor-model-v1".to_string(),
                    policy_sequence,
                    reference_model_version_id: Some("reference-v1".to_string()),
                    policy_logprob_micros: Some(-220_000),
                    reference_logprob_micros: Some(-245_000),
                    reward: Some(shared::RewardAttachment {
                        reward_model_version_id: "reward-v1".to_string(),
                        score_micros: reward_micros,
                        latency_ms: 12,
                    }),
                    verifier: Some(shared::VerifierAttachment {
                        verifier_model_version_id: "verifier-v1".to_string(),
                        verdict: verdict.to_string(),
                        latency_ms: 8,
                    }),
                    observed_logprob_drift_micros: Some(10_000),
                },
                RolloutSampleTrace {
                    prompt_id: "p2".to_string(),
                    prompt_text: "second prompt".to_string(),
                    completion_token_ids: vec![201, 202, 203, 204],
                    input_token_count: 10,
                    output_token_count: 18,
                    total_token_count: 28,
                    completion_text: "second completion".to_string(),
                    actor_model_version_id: "actor-model-v1".to_string(),
                    policy_sequence,
                    reference_model_version_id: Some("reference-v1".to_string()),
                    policy_logprob_micros: Some(-200_000),
                    reference_logprob_micros: Some(-235_000),
                    reward: Some(shared::RewardAttachment {
                        reward_model_version_id: "reward-v1".to_string(),
                        score_micros: reward_micros / 2,
                        latency_ms: 10,
                    }),
                    verifier: Some(shared::VerifierAttachment {
                        verifier_model_version_id: "verifier-v1".to_string(),
                        verdict: verdict.to_string(),
                        latency_ms: 9,
                    }),
                    observed_logprob_drift_micros: Some(18_000),
                },
            ],
        };
        let path = write_envelope_to_temp_file(replay_trace_id, &envelope);
        replay.storage_uri = format!("file://{}", path.display());
        replay.sample_count = envelope.sample_count;
        replay.token_count = envelope.token_count;
        replay
    }

    fn write_envelope_to_temp_file(
        replay_trace_id: &str,
        envelope: &RolloutTraceEnvelope,
    ) -> PathBuf {
        let file = env::temp_dir().join(format!(
            "zipml-native-rl-{}-{}.json",
            replay_trace_id,
            OffsetDateTime::now_utc().unix_timestamp_nanos()
        ));
        fs::write(
            &file,
            serde_json::to_vec(envelope).expect("serialize envelope"),
        )
        .expect("write envelope");
        file
    }
}
