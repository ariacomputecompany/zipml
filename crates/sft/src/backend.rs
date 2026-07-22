use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use shared::{
    ExternalTrainerBackend, RoleAssignment, TrainerWorkerCheckpointPayload,
    TrainerWorkerExportPayload, TrainerWorkerFinishOptimizerStepPayload, TrainerWorkerKind,
    TrainerWorkerPayload, TrainerWorkerProtocol, TrainerWorkerRpcMethod, TrainerWorkerRpcRequest,
    TrainerWorkerRpcResponse, TrainerWorkerSlicePayload, TrainerWorkerStartPayload, TrainingJob,
};

use crate::types::{
    ExportArtifact, LearnerCheckpoint, LearnerUpdateMode, MicroBatchSlice, RuntimeIdentity,
    SftRuntimeError,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendSession {
    pub session_id: String,
    pub backend_name: String,
    pub update_mode: LearnerUpdateMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStartRequest {
    pub identity: RuntimeIdentity,
    pub assignment: RoleAssignment,
    pub samples_per_window: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendMicroBatchResult {
    pub samples_processed: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendUpdateResult {
    pub optimizer_step_completed: u64,
    pub backend_state_reference: String,
    pub durable_state_size_bytes: u64,
}

pub trait LocalTrainerBackend {
    fn backend_name(&self) -> &'static str;

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, SftRuntimeError>;

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError>;

    fn run_micro_batch(
        &mut self,
        session: &BackendSession,
        slice: &MicroBatchSlice,
    ) -> Result<BackendMicroBatchResult, SftRuntimeError>;

    fn finish_optimizer_step(
        &mut self,
        session: &BackendSession,
        window_id: &str,
        optimizer_step: u64,
    ) -> Result<BackendUpdateResult, SftRuntimeError>;

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError>;

    fn publish_export(
        &mut self,
        session: &BackendSession,
        export: &ExportArtifact,
    ) -> Result<(), SftRuntimeError>;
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

    pub fn from_env() -> Result<Self, SftRuntimeError> {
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
pub struct PytorchSftTrainerBackend {
    assets: PytorchTrainerAssets,
    config: NativeTrainerConfig,
    control_plane: TrainerWorkerControlPlane,
}

pub enum SelectedSftTrainerBackend {
    Native(NativeSftTrainerBackend),
    Pytorch(PytorchSftTrainerBackend),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SimpleTokenizer {
    pub vocab: Vec<String>,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub unk_token_id: u32,
}

impl SimpleTokenizer {
    fn validate(&self, label: &str) -> Result<(), SftRuntimeError> {
        if self.vocab.is_empty() {
            return Err(SftRuntimeError::Backend(format!(
                "{label} vocab must be non-empty"
            )));
        }
        let mut seen = HashSet::new();
        for token in &self.vocab {
            require_non_empty(&format!("{label} token"), token)?;
            if !seen.insert(token) {
                return Err(SftRuntimeError::Backend(format!(
                    "{label} vocab contains duplicate token {token:?}"
                )));
            }
        }
        let vocab_size = self.vocab.len() as u32;
        for (field, token_id) in [
            ("pad_token_id", self.pad_token_id),
            ("bos_token_id", self.bos_token_id),
            ("eos_token_id", self.eos_token_id),
            ("unk_token_id", self.unk_token_id),
        ] {
            if token_id >= vocab_size {
                return Err(SftRuntimeError::Backend(format!(
                    "{label} {field} must be within vocab range"
                )));
            }
        }
        Ok(())
    }

    fn token_id_map(&self) -> HashMap<&str, u32> {
        self.vocab
            .iter()
            .enumerate()
            .map(|(index, token)| (token.as_str(), index as u32))
            .collect()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let token_ids = self.token_id_map();
        text.split_whitespace()
            .map(|token| token_ids.get(token).copied().unwrap_or(self.unk_token_id))
            .collect()
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeTrainingSample {
    pub prompt: String,
    pub response: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeModelAsset {
    pub model_version_id: String,
    pub tokenizer_revision: String,
    pub sequence_length: u32,
    pub base_weights: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeAdapterAsset {
    pub adapter_version_id: String,
    pub rank: u32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeTrainerAssets {
    pub tokenizer: SimpleTokenizer,
    pub model: NativeModelAsset,
    pub adapter: Option<NativeAdapterAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum PytorchTrainerAssets {
    DecoderOnly(PytorchDecoderOnlyTrainerAssets),
    HfCausalLm(HfCausalLmTrainerAssets),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PytorchDecoderOnlyTrainerAssets {
    pub tokenizer: SimpleTokenizer,
    pub model_config: DecoderOnlyModelConfigAsset,
    pub policy_model: DecoderOnlyPolicyModelAsset,
    pub adapter: HfLoraAdapterAsset,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DecoderOnlyModelConfigAsset {
    pub path: PathBuf,
    pub revision_identity: String,
    pub tokenizer_revision: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DecoderOnlyPolicyModelAsset {
    pub path: PathBuf,
    pub revision_identity: String,
    pub model_version_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HfCausalLmTrainerAssets {
    pub hf_model: HfCausalLmModelAsset,
    pub adapter: HfLoraAdapterAsset,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HfCausalLmModelAsset {
    pub model_family: HfCausalLmModelFamily,
    pub model_version_id: String,
    pub pretrained_model_name_or_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer_revision: Option<String>,
    pub parameter_count: u64,
    pub max_sequence_length: u32,
    pub local_files_only: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<HfQuantizationAsset>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HfCausalLmModelFamily {
    HfCausalLm,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HfQuantizationAsset {
    pub scheme: HfQuantizationScheme,
    pub bits: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_dtype: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub double_quant: Option<bool>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HfQuantizationScheme {
    Bitsandbytes4bit,
    Bitsandbytes8bit,
    Gptq,
    Awq,
    Fp8,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HfLoraAdapterAsset {
    pub adapter_version_id: String,
    pub adapter_kind: HfAdapterKind,
    pub rank: u32,
    pub alpha: f32,
    pub target_modules: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HfAdapterKind {
    Lora,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NativePrecisionRecipe {
    Bf16,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeTrainerConfig {
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub warmup_steps: u32,
    pub precision: NativePrecisionRecipe,
    pub artifact_root: PathBuf,
}

impl PytorchTrainerAssets {
    fn validate_for_config(&self, config: &NativeTrainerConfig) -> Result<(), SftRuntimeError> {
        validate_trainer_config(config)?;
        match self {
            Self::DecoderOnly(assets) => assets.validate()?,
            Self::HfCausalLm(assets) => {
                assets.validate()?;
                fs::create_dir_all(&config.artifact_root).map_err(io_error)?;
            }
        }
        Ok(())
    }

    fn validate_start_request(&self, request: &BackendStartRequest) -> Result<(), SftRuntimeError> {
        match self {
            Self::DecoderOnly(assets) => assets.validate_start_request(request),
            Self::HfCausalLm(assets) => assets.validate_start_request(request),
        }
    }
}

impl PytorchDecoderOnlyTrainerAssets {
    fn validate(&self) -> Result<(), SftRuntimeError> {
        self.tokenizer.validate("sft tokenizer")?;
        require_existing_file("decoder-only model_config path", &self.model_config.path)?;
        require_existing_file("decoder-only policy_model path", &self.policy_model.path)?;
        require_non_empty(
            "decoder-only model_config revision_identity",
            &self.model_config.revision_identity,
        )?;
        require_non_empty(
            "decoder-only model_config tokenizer_revision",
            &self.model_config.tokenizer_revision,
        )?;
        require_non_empty(
            "decoder-only policy_model revision_identity",
            &self.policy_model.revision_identity,
        )?;
        require_non_empty(
            "decoder-only policy_model model_version_id",
            &self.policy_model.model_version_id,
        )?;
        self.adapter.validate()?;
        Ok(())
    }

    fn validate_start_request(&self, request: &BackendStartRequest) -> Result<(), SftRuntimeError> {
        if request.identity.update_mode != LearnerUpdateMode::Adapter {
            return Err(SftRuntimeError::Backend(
                "decoder-only PyTorch SFT requires adapter update mode".to_string(),
            ));
        }
        if request.identity.job.model_version_id != self.policy_model.model_version_id {
            return Err(SftRuntimeError::Backend(format!(
                "decoder-only policy model asset {} does not match job model {}",
                self.policy_model.model_version_id, request.identity.job.model_version_id
            )));
        }
        let adapter_id = request
            .identity
            .job
            .adapter_version_id
            .as_ref()
            .ok_or_else(|| SftRuntimeError::Backend("adapter job missing adapter id".to_string()))?;
        if adapter_id != &self.adapter.adapter_version_id {
            return Err(SftRuntimeError::Backend(format!(
                "decoder-only adapter asset {} does not match job adapter {}",
                self.adapter.adapter_version_id, adapter_id
            )));
        }
        Ok(())
    }
}

impl HfCausalLmTrainerAssets {
    fn validate(&self) -> Result<(), SftRuntimeError> {
        self.hf_model.validate()?;
        self.adapter.validate()?;
        Ok(())
    }

    fn validate_start_request(&self, request: &BackendStartRequest) -> Result<(), SftRuntimeError> {
        if request.identity.update_mode != LearnerUpdateMode::Adapter {
            return Err(SftRuntimeError::Backend(
                "HF causal-LM PyTorch SFT requires adapter update mode".to_string(),
            ));
        }
        if request.identity.job.model_version_id != self.hf_model.model_version_id {
            return Err(SftRuntimeError::Backend(format!(
                "HF model asset {} does not match job model {}",
                self.hf_model.model_version_id, request.identity.job.model_version_id
            )));
        }
        let adapter_id = request
            .identity
            .job
            .adapter_version_id
            .as_ref()
            .ok_or_else(|| {
                SftRuntimeError::Backend("adapter job missing adapter id".to_string())
            })?;
        if adapter_id != &self.adapter.adapter_version_id {
            return Err(SftRuntimeError::Backend(format!(
                "HF adapter asset {} does not match job adapter {}",
                self.adapter.adapter_version_id, adapter_id
            )));
        }
        Ok(())
    }
}

impl HfCausalLmModelAsset {
    fn validate(&self) -> Result<(), SftRuntimeError> {
        require_non_empty(
            "pretrained_model_name_or_path",
            &self.pretrained_model_name_or_path,
        )?;
        require_non_empty("model_version_id", &self.model_version_id)?;
        if let Some(revision) = &self.revision {
            require_non_empty("revision", revision)?;
        }
        if let Some(tokenizer_revision) = &self.tokenizer_revision {
            require_non_empty("tokenizer_revision", tokenizer_revision)?;
        }
        if self.parameter_count == 0 {
            return Err(SftRuntimeError::Backend(
                "HF model parameter_count must be positive".to_string(),
            ));
        }
        if self.max_sequence_length < 2 {
            return Err(SftRuntimeError::Backend(
                "HF model max_sequence_length must be at least two tokens".to_string(),
            ));
        }
        if let Some(quantization) = &self.quantization {
            quantization.validate()?;
        }
        Ok(())
    }
}

impl HfQuantizationAsset {
    fn validate(&self) -> Result<(), SftRuntimeError> {
        match self.scheme {
            HfQuantizationScheme::Bitsandbytes4bit if self.bits != 4 => {
                return Err(SftRuntimeError::Backend(
                    "bitsandbytes_4bit quantization must declare bits=4".to_string(),
                ));
            }
            HfQuantizationScheme::Bitsandbytes8bit if self.bits != 8 => {
                return Err(SftRuntimeError::Backend(
                    "bitsandbytes_8bit quantization must declare bits=8".to_string(),
                ));
            }
            HfQuantizationScheme::Fp8 if self.bits != 8 => {
                return Err(SftRuntimeError::Backend(
                    "fp8 quantization must declare bits=8".to_string(),
                ));
            }
            HfQuantizationScheme::Gptq | HfQuantizationScheme::Awq => {
                if self.bits == 0 || self.bits > 8 {
                    return Err(SftRuntimeError::Backend(
                        "GPTQ/AWQ quantization bits must be in 1..=8".to_string(),
                    ));
                }
            }
            _ => {}
        }
        if let Some(group_size) = self.group_size {
            if group_size == 0 {
                return Err(SftRuntimeError::Backend(
                    "quantization group_size must be positive when provided".to_string(),
                ));
            }
        }
        if let Some(compute_dtype) = &self.compute_dtype {
            require_non_empty("quantization compute_dtype", compute_dtype)?;
        }
        if let Some(quant_type) = &self.quant_type {
            require_non_empty("quantization quant_type", quant_type)?;
        }
        Ok(())
    }
}

impl HfLoraAdapterAsset {
    fn validate(&self) -> Result<(), SftRuntimeError> {
        require_non_empty("adapter_version_id", &self.adapter_version_id)?;
        if self.rank == 0 {
            return Err(SftRuntimeError::Backend(
                "LoRA adapter rank must be positive".to_string(),
            ));
        }
        if self.alpha <= 0.0 {
            return Err(SftRuntimeError::Backend(
                "LoRA adapter alpha must be positive".to_string(),
            ));
        }
        if self.target_modules.is_empty() {
            return Err(SftRuntimeError::Backend(
                "LoRA adapter target_modules cannot be empty".to_string(),
            ));
        }
        for target in &self.target_modules {
            require_non_empty("LoRA adapter target module", target)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PackedSequenceBatch {
    pub input_token_ids: Vec<u32>,
    pub label_token_ids: Vec<Option<u32>>,
    pub response_mask: Vec<bool>,
    pub sample_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct AdapterState {
    rank: usize,
    alpha: f32,
    left: Vec<Vec<f32>>,
    right: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct AdamMatrixState {
    first_moment: Vec<Vec<f32>>,
    second_moment: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct OptimizerState {
    step: u64,
    full_weight: Option<AdamMatrixState>,
    adapter_left: Option<AdamMatrixState>,
    adapter_right: Option<AdamMatrixState>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct TrainerState {
    update_mode: LearnerUpdateMode,
    full_weights: Option<Vec<Vec<f32>>>,
    adapter: Option<AdapterState>,
    optimizer: OptimizerState,
}

#[derive(Debug, Clone, PartialEq)]
struct GradientAccumulator {
    full_weight: Option<Vec<Vec<f32>>>,
    adapter_left: Option<Vec<Vec<f32>>>,
    adapter_right: Option<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct PersistedCheckpointState {
    session_id: String,
    state: TrainerState,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct PersistedExportBundle {
    publication_id: String,
    artifact_id: String,
    artifact_kind: String,
    model_version_id: String,
    adapter_version_id: Option<String>,
    checkpoint_id: String,
    precision: NativePrecisionRecipe,
    merged_weights: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct ActiveSessionState {
    state: TrainerState,
    gradients: GradientAccumulator,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct NativeCheckpointEnvelope {
    checkpoint_id: String,
    manifest_id: String,
    transfer_session_id: String,
    retention_policy_id: String,
    lineage_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct NativeExportEnvelope {
    artifact_id: String,
    merged_export_version_id: String,
    repo_id: String,
    revision: String,
}

pub struct NativeSftTrainerBackend {
    assets: NativeTrainerAssets,
    config: NativeTrainerConfig,
    datasets: HashMap<PathBuf, Vec<NativeTrainingSample>>,
    sessions: HashMap<String, ActiveSessionState>,
}

impl NativeSftTrainerBackend {
    pub fn new(
        assets: NativeTrainerAssets,
        config: NativeTrainerConfig,
    ) -> Result<Self, SftRuntimeError> {
        let vocab_size = assets.tokenizer.vocab_size();
        if vocab_size == 0 {
            return Err(SftRuntimeError::Backend(
                "tokenizer vocabulary cannot be empty".to_string(),
            ));
        }
        if assets.model.base_weights.len() != vocab_size
            || assets
                .model
                .base_weights
                .iter()
                .any(|row| row.len() != vocab_size)
        {
            return Err(SftRuntimeError::Backend(format!(
                "model weight matrix must be square with vocab size {vocab_size}"
            )));
        }
        if config.learning_rate <= 0.0 {
            return Err(SftRuntimeError::Backend(
                "learning rate must be positive".to_string(),
            ));
        }
        if config.max_grad_norm <= 0.0 {
            return Err(SftRuntimeError::Backend(
                "max_grad_norm must be positive".to_string(),
            ));
        }
        fs::create_dir_all(&config.artifact_root).map_err(io_error)?;
        Ok(Self {
            assets,
            config,
            datasets: HashMap::new(),
            sessions: HashMap::new(),
        })
    }

    pub fn prepare_packed_batch(
        &self,
        samples: &[NativeTrainingSample],
    ) -> Result<PackedSequenceBatch, SftRuntimeError> {
        let max_sequence_length: usize = self
            .assets
            .model
            .sequence_length
            .try_into()
            .map_err(|_| SftRuntimeError::Backend("sequence length overflow".to_string()))?;
        if max_sequence_length < 2 {
            return Err(SftRuntimeError::Backend(
                "sequence length must be at least two tokens".to_string(),
            ));
        }

        let mut input_token_ids = Vec::new();
        let mut label_token_ids = Vec::new();
        let mut response_mask = Vec::new();
        let mut current_pack_len = 0usize;

        for sample in samples {
            let prompt_tokens = self.assets.tokenizer.encode(&sample.prompt);
            let response_tokens = self.assets.tokenizer.encode(&sample.response);
            let mut sequence = Vec::with_capacity(prompt_tokens.len() + response_tokens.len() + 2);
            sequence.push(self.assets.tokenizer.bos_token_id);
            sequence.extend(prompt_tokens.iter().copied());
            let response_start = sequence.len();
            sequence.extend(response_tokens.iter().copied());
            sequence.push(self.assets.tokenizer.eos_token_id);

            if sequence.len() < 2 {
                continue;
            }

            let sample_pairs = sequence.len() - 1;
            let sample_response_mask = (0..sample_pairs)
                .map(|index| index + 1 >= response_start)
                .collect::<Vec<_>>();

            if current_pack_len > 0 && current_pack_len + sample_pairs > max_sequence_length - 1 {
                current_pack_len = 0;
            }

            for (index, include_loss) in sample_response_mask.into_iter().enumerate() {
                input_token_ids.push(sequence[index]);
                label_token_ids.push(Some(sequence[index + 1]));
                response_mask.push(include_loss);
            }
            current_pack_len += sample_pairs;
        }

        Ok(PackedSequenceBatch {
            input_token_ids,
            label_token_ids,
            response_mask,
            sample_count: samples.len() as u32,
        })
    }

    fn initial_state(
        &self,
        update_mode: LearnerUpdateMode,
    ) -> Result<TrainerState, SftRuntimeError> {
        match update_mode {
            LearnerUpdateMode::Adapter => {
                let asset = self.assets.adapter.as_ref().ok_or_else(|| {
                    SftRuntimeError::Backend(
                        "adapter update mode requires adapter asset configuration".to_string(),
                    )
                })?;
                let vocab_size = self.assets.tokenizer.vocab_size();
                let rank = usize::try_from(asset.rank)
                    .map_err(|_| SftRuntimeError::Backend("adapter rank overflow".to_string()))?;
                Ok(TrainerState {
                    update_mode,
                    full_weights: None,
                    adapter: Some(AdapterState {
                        rank,
                        alpha: asset.alpha,
                        left: vec![vec![0.0; rank]; vocab_size],
                        right: vec![vec![0.0; vocab_size]; rank],
                    }),
                    optimizer: OptimizerState {
                        step: 0,
                        full_weight: None,
                        adapter_left: Some(zero_adam_state(vocab_size, rank)),
                        adapter_right: Some(zero_adam_state(rank, vocab_size)),
                    },
                })
            }
            LearnerUpdateMode::FullWeight => {
                let vocab_size = self.assets.tokenizer.vocab_size();
                Ok(TrainerState {
                    update_mode,
                    full_weights: Some(self.assets.model.base_weights.clone()),
                    adapter: None,
                    optimizer: OptimizerState {
                        step: 0,
                        full_weight: Some(zero_adam_state(vocab_size, vocab_size)),
                        adapter_left: None,
                        adapter_right: None,
                    },
                })
            }
        }
    }

    fn empty_gradients(&self, state: &TrainerState) -> GradientAccumulator {
        empty_gradients_for_state(self.assets.tokenizer.vocab_size(), state)
    }

    fn session_state_mut(
        &mut self,
        session_id: &str,
    ) -> Result<&mut ActiveSessionState, SftRuntimeError> {
        self.sessions
            .get_mut(session_id)
            .ok_or_else(|| SftRuntimeError::Backend(format!("session {session_id} is not active")))
    }

    fn load_dataset(
        &mut self,
        storage_uri: &str,
    ) -> Result<&[NativeTrainingSample], SftRuntimeError> {
        let path = resolve_storage_path(storage_uri)?;
        if !self.datasets.contains_key(&path) {
            let contents = fs::read_to_string(&path).map_err(io_error)?;
            let samples = contents
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| serde_json::from_str::<NativeTrainingSample>(line).map_err(json_error))
                .collect::<Result<Vec<_>, _>>()?;
            self.datasets.insert(path.clone(), samples);
        }
        Ok(self
            .datasets
            .get(&path)
            .map(Vec::as_slice)
            .expect("dataset cache entry"))
    }

    fn merged_weights_for_state(base_weights: &[Vec<f32>], state: &TrainerState) -> Vec<Vec<f32>> {
        match state.update_mode {
            LearnerUpdateMode::FullWeight => state
                .full_weights
                .clone()
                .expect("full-weight state must carry model"),
            LearnerUpdateMode::Adapter => {
                let adapter = state.adapter.as_ref().expect("adapter state");
                let mut merged = base_weights.to_vec();
                let scale = if adapter.rank == 0 {
                    0.0
                } else {
                    adapter.alpha / adapter.rank as f32
                };
                for (token_index, row) in merged.iter_mut().enumerate() {
                    for (target_index, value) in row.iter_mut().enumerate() {
                        let mut delta = 0.0;
                        for rank_index in 0..adapter.rank {
                            delta += adapter.left[token_index][rank_index]
                                * adapter.right[rank_index][target_index];
                        }
                        *value += delta * scale;
                    }
                }
                merged
            }
        }
    }

    fn accumulate_batch_gradients(
        base_weights: &[Vec<f32>],
        vocab_size: usize,
        state: &TrainerState,
        gradients: &mut GradientAccumulator,
        packed: &PackedSequenceBatch,
    ) -> Result<(), SftRuntimeError> {
        let supervised_positions = packed
            .response_mask
            .iter()
            .filter(|&&masked| masked)
            .count();
        if supervised_positions == 0 {
            return Ok(());
        }

        let merged_weights = Self::merged_weights_for_state(base_weights, state);
        for index in 0..packed.input_token_ids.len() {
            if !packed.response_mask[index] {
                continue;
            }
            let input_id: usize = usize::try_from(packed.input_token_ids[index])
                .map_err(|_| SftRuntimeError::Backend("input token id overflow".to_string()))?;
            let target_id: usize =
                usize::try_from(packed.label_token_ids[index].ok_or_else(|| {
                    SftRuntimeError::Backend("missing training label".to_string())
                })?)
                .map_err(|_| SftRuntimeError::Backend("target token id overflow".to_string()))?;
            let logits = merged_weights
                .get(input_id)
                .ok_or_else(|| SftRuntimeError::Backend("input token out of range".to_string()))?;
            let probabilities = stable_softmax(logits);
            let scale = 1.0 / supervised_positions as f32;

            match state.update_mode {
                LearnerUpdateMode::FullWeight => {
                    let full_weight = gradients
                        .full_weight
                        .as_mut()
                        .expect("full-weight gradients");
                    for token_index in 0..vocab_size {
                        let mut gradient = probabilities[token_index];
                        if token_index == target_id {
                            gradient -= 1.0;
                        }
                        full_weight[input_id][token_index] += gradient * scale;
                    }
                }
                LearnerUpdateMode::Adapter => {
                    let adapter = state.adapter.as_ref().expect("adapter state");
                    let left_gradients = gradients
                        .adapter_left
                        .as_mut()
                        .expect("adapter-left gradients");
                    let right_gradients = gradients
                        .adapter_right
                        .as_mut()
                        .expect("adapter-right gradients");
                    let scale_factor = if adapter.rank == 0 {
                        0.0
                    } else {
                        adapter.alpha / adapter.rank as f32
                    };
                    for token_index in 0..vocab_size {
                        let mut gradient = probabilities[token_index];
                        if token_index == target_id {
                            gradient -= 1.0;
                        }
                        gradient *= scale;
                        for rank_index in 0..adapter.rank {
                            left_gradients[input_id][rank_index] +=
                                gradient * adapter.right[rank_index][token_index] * scale_factor;
                            right_gradients[rank_index][token_index] +=
                                gradient * adapter.left[input_id][rank_index] * scale_factor;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn apply_optimizer_step(
        config: &NativeTrainerConfig,
        state: &mut TrainerState,
        gradients: &GradientAccumulator,
    ) -> Result<(), SftRuntimeError> {
        let grad_norm = gradients.global_norm();
        let clip_scale = if grad_norm > config.max_grad_norm {
            config.max_grad_norm / grad_norm
        } else {
            1.0
        };
        let step = state.optimizer.step + 1;
        let learning_rate =
            scheduled_learning_rate(config.learning_rate, config.warmup_steps, step);

        match state.update_mode {
            LearnerUpdateMode::FullWeight => {
                let params = state.full_weights.as_mut().expect("full weights");
                let grads = gradients.full_weight.as_ref().expect("full gradients");
                let optimizer = state
                    .optimizer
                    .full_weight
                    .as_mut()
                    .expect("full-weight optimizer");
                adamw_update(
                    params,
                    grads,
                    optimizer,
                    learning_rate,
                    config.weight_decay,
                    clip_scale,
                    step,
                );
            }
            LearnerUpdateMode::Adapter => {
                let adapter = state.adapter.as_mut().expect("adapter state");
                let left_grads = gradients
                    .adapter_left
                    .as_ref()
                    .expect("adapter-left gradients");
                let right_grads = gradients
                    .adapter_right
                    .as_ref()
                    .expect("adapter-right gradients");
                let left_optimizer = state
                    .optimizer
                    .adapter_left
                    .as_mut()
                    .expect("adapter-left optimizer");
                let right_optimizer = state
                    .optimizer
                    .adapter_right
                    .as_mut()
                    .expect("adapter-right optimizer");
                adamw_update(
                    &mut adapter.left,
                    left_grads,
                    left_optimizer,
                    learning_rate,
                    config.weight_decay,
                    clip_scale,
                    step,
                );
                adamw_update(
                    &mut adapter.right,
                    right_grads,
                    right_optimizer,
                    learning_rate,
                    config.weight_decay,
                    clip_scale,
                    step,
                );
            }
        }
        state.optimizer.step = step;
        Ok(())
    }

    fn write_checkpoint_artifacts(
        &self,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        let directory = self
            .config
            .artifact_root
            .join("checkpoints")
            .join(&checkpoint.record.checkpoint_id);
        fs::create_dir_all(&directory).map_err(io_error)?;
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
            directory.join("transfer_session.json"),
            &checkpoint.transfer_session,
        )?;
        write_json(
            directory.join("retention_policy.json"),
            &checkpoint.retention_policy,
        )?;
        write_json(
            directory.join("artifact_lineage.json"),
            &checkpoint.artifact_lineage,
        )?;
        write_json(
            directory.join("checkpoint_envelope.json"),
            &NativeCheckpointEnvelope {
                checkpoint_id: checkpoint.record.checkpoint_id.clone(),
                manifest_id: checkpoint.artifact_manifest.manifest_id.clone(),
                transfer_session_id: checkpoint.transfer_session.transfer_session_id.clone(),
                retention_policy_id: checkpoint.retention_policy.policy_id.clone(),
                lineage_id: checkpoint.artifact_lineage.lineage_id.clone(),
            },
        )?;
        Ok(())
    }

    fn write_export_artifacts(&self, export: &ExportArtifact) -> Result<(), SftRuntimeError> {
        let directory = self
            .config
            .artifact_root
            .join("exports")
            .join(&export.artifact_id);
        fs::create_dir_all(&directory).map_err(io_error)?;
        if let Some(repo) = &export.publication_repo {
            write_json(directory.join("publication_repo.json"), repo)?;
            write_json(
                directory.join("export_envelope.json"),
                &NativeExportEnvelope {
                    artifact_id: export.artifact_id.clone(),
                    merged_export_version_id: export
                        .merged_model_version_id
                        .clone()
                        .unwrap_or_else(|| export.artifact_id.clone()),
                    repo_id: repo.repo_id.clone(),
                    revision: repo.revision.clone(),
                },
            )?;
        }
        write_json(
            directory.join("publication_assets.json"),
            &export.publication_assets,
        )?;
        Ok(())
    }
}

impl PytorchSftTrainerBackend {
    pub fn new(
        assets: PytorchTrainerAssets,
        config: NativeTrainerConfig,
        control_plane: TrainerWorkerControlPlane,
    ) -> Result<Self, SftRuntimeError> {
        Self::new_with_assets(assets, config, control_plane)
    }

    pub fn new_with_assets(
        assets: PytorchTrainerAssets,
        config: NativeTrainerConfig,
        control_plane: TrainerWorkerControlPlane,
    ) -> Result<Self, SftRuntimeError> {
        assets.validate_for_config(&config)?;
        fs::create_dir_all(&control_plane.requests_dir).map_err(io_error)?;
        fs::create_dir_all(&control_plane.responses_dir).map_err(io_error)?;
        Ok(Self {
            assets,
            config,
            control_plane,
        })
    }

    pub fn from_env(
        assets: PytorchTrainerAssets,
        config: NativeTrainerConfig,
    ) -> Result<Self, SftRuntimeError> {
        Self::new(assets, config, TrainerWorkerControlPlane::from_env()?)
    }

    pub fn from_env_with_assets(
        assets: PytorchTrainerAssets,
        config: NativeTrainerConfig,
    ) -> Result<Self, SftRuntimeError> {
        Self::new_with_assets(assets, config, TrainerWorkerControlPlane::from_env()?)
    }

    fn rpc<T: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        method: TrainerWorkerRpcMethod,
        session_id: Option<&str>,
        payload: &T,
    ) -> Result<R, SftRuntimeError> {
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
                    return Err(SftRuntimeError::Backend(format!(
                        "trainer worker protocol mismatch: expected {:?}, got {:?}",
                        self.control_plane.protocol, response.protocol
                    )));
                }
                if response.runtime_generation != self.control_plane.runtime_generation {
                    return Err(SftRuntimeError::Backend(format!(
                        "trainer worker runtime generation mismatch: expected {}, got {}",
                        self.control_plane.runtime_generation, response.runtime_generation
                    )));
                }
                if response.worker_version.trim().is_empty() {
                    return Err(SftRuntimeError::Backend(
                        "trainer worker response missing worker_version".to_string(),
                    ));
                }
                if !response.success {
                    let message = response
                        .error
                        .map(|error| error.message)
                        .unwrap_or_else(|| "trainer worker request failed".to_string());
                    return Err(SftRuntimeError::Backend(message));
                }
                let payload = response.payload.ok_or_else(|| {
                    SftRuntimeError::Backend("trainer worker response payload missing".to_string())
                })?;
                return serde_json::from_value(payload).map_err(json_error);
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        cleanup_rpc_transport_files(&request_path, &response_path).map_err(io_error)?;

        Err(SftRuntimeError::Backend(format!(
            "trainer worker request timed out after {:?}",
            self.control_plane.timeout
        )))
    }
}

pub fn select_trainer_backend(
    job: &TrainingJob,
    assets: NativeTrainerAssets,
    config: NativeTrainerConfig,
    control_plane: Option<TrainerWorkerControlPlane>,
) -> Result<SelectedSftTrainerBackend, SftRuntimeError> {
    match job.trainer_backend {
        ExternalTrainerBackend::ZipmlNative => Ok(SelectedSftTrainerBackend::Native(
            NativeSftTrainerBackend::new(assets, config)?,
        )),
        ExternalTrainerBackend::PytorchWorker => {
            let _ = (assets, config, control_plane);
            Err(SftRuntimeError::Backend(
                "pytorch trainer selection requires explicit PyTorch assets".to_string(),
            ))
        }
        backend => Err(SftRuntimeError::Backend(format!(
            "unsupported sft trainer backend: {backend:?}"
        ))),
    }
}

pub fn select_pytorch_trainer_backend(
    job: &TrainingJob,
    assets: PytorchTrainerAssets,
    config: NativeTrainerConfig,
    control_plane: Option<TrainerWorkerControlPlane>,
) -> Result<PytorchSftTrainerBackend, SftRuntimeError> {
    if job.trainer_backend != ExternalTrainerBackend::PytorchWorker {
        return Err(SftRuntimeError::Backend(format!(
            "pytorch trainer selection requires PytorchWorker backend, got {:?}",
            job.trainer_backend
        )));
    }
    match control_plane {
        Some(control_plane) => {
            PytorchSftTrainerBackend::new_with_assets(assets, config, control_plane)
        }
        None => PytorchSftTrainerBackend::from_env_with_assets(assets, config),
    }
}

impl LocalTrainerBackend for SelectedSftTrainerBackend {
    fn backend_name(&self) -> &'static str {
        match self {
            Self::Native(backend) => backend.backend_name(),
            Self::Pytorch(backend) => backend.backend_name(),
        }
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, SftRuntimeError> {
        match self {
            Self::Native(backend) => backend.start_session(request),
            Self::Pytorch(backend) => backend.start_session(request),
        }
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        match self {
            Self::Native(backend) => backend.restore_checkpoint(session, checkpoint),
            Self::Pytorch(backend) => backend.restore_checkpoint(session, checkpoint),
        }
    }

    fn run_micro_batch(
        &mut self,
        session: &BackendSession,
        slice: &MicroBatchSlice,
    ) -> Result<BackendMicroBatchResult, SftRuntimeError> {
        match self {
            Self::Native(backend) => backend.run_micro_batch(session, slice),
            Self::Pytorch(backend) => backend.run_micro_batch(session, slice),
        }
    }

    fn finish_optimizer_step(
        &mut self,
        session: &BackendSession,
        window_id: &str,
        optimizer_step: u64,
    ) -> Result<BackendUpdateResult, SftRuntimeError> {
        match self {
            Self::Native(backend) => {
                backend.finish_optimizer_step(session, window_id, optimizer_step)
            }
            Self::Pytorch(backend) => {
                backend.finish_optimizer_step(session, window_id, optimizer_step)
            }
        }
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        match self {
            Self::Native(backend) => backend.write_checkpoint(session, checkpoint),
            Self::Pytorch(backend) => backend.write_checkpoint(session, checkpoint),
        }
    }

    fn publish_export(
        &mut self,
        session: &BackendSession,
        export: &ExportArtifact,
    ) -> Result<(), SftRuntimeError> {
        match self {
            Self::Native(backend) => backend.publish_export(session, export),
            Self::Pytorch(backend) => backend.publish_export(session, export),
        }
    }
}

impl LocalTrainerBackend for PytorchSftTrainerBackend {
    fn backend_name(&self) -> &'static str {
        "pytorch_sft"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, SftRuntimeError> {
        self.assets.validate_start_request(request)?;
        self.rpc(
            TrainerWorkerRpcMethod::StartSession,
            None,
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Sft,
                TrainerWorkerStartPayload {
                    request: request.clone(),
                    assets: self.assets.clone(),
                    config: self.config.clone(),
                },
            ),
        )
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::RestoreCheckpoint,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Sft,
                TrainerWorkerCheckpointPayload {
                    checkpoint: checkpoint.clone(),
                },
            ),
        )?;
        Ok(())
    }

    fn run_micro_batch(
        &mut self,
        session: &BackendSession,
        slice: &MicroBatchSlice,
    ) -> Result<BackendMicroBatchResult, SftRuntimeError> {
        self.rpc(
            TrainerWorkerRpcMethod::RunMicroBatch,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Sft,
                TrainerWorkerSlicePayload {
                    slice: slice.clone(),
                },
            ),
        )
    }

    fn finish_optimizer_step(
        &mut self,
        session: &BackendSession,
        window_id: &str,
        optimizer_step: u64,
    ) -> Result<BackendUpdateResult, SftRuntimeError> {
        self.rpc(
            TrainerWorkerRpcMethod::FinishOptimizerStep,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Sft,
                TrainerWorkerFinishOptimizerStepPayload {
                    window_id: window_id.to_string(),
                    optimizer_step,
                },
            ),
        )
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::WriteCheckpoint,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Sft,
                TrainerWorkerCheckpointPayload {
                    checkpoint: checkpoint.clone(),
                },
            ),
        )?;
        Ok(())
    }

    fn publish_export(
        &mut self,
        session: &BackendSession,
        export: &ExportArtifact,
    ) -> Result<(), SftRuntimeError> {
        let _: serde_json::Value = self.rpc(
            TrainerWorkerRpcMethod::PublishExport,
            Some(&session.session_id),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Sft,
                TrainerWorkerExportPayload {
                    export: export.clone(),
                },
            ),
        )?;
        Ok(())
    }
}

fn empty_gradients_for_state(vocab_size: usize, state: &TrainerState) -> GradientAccumulator {
    match state.update_mode {
        LearnerUpdateMode::Adapter => {
            let adapter = state.adapter.as_ref().expect("adapter state");
            GradientAccumulator {
                full_weight: None,
                adapter_left: Some(zero_matrix(vocab_size, adapter.rank)),
                adapter_right: Some(zero_matrix(adapter.rank, vocab_size)),
            }
        }
        LearnerUpdateMode::FullWeight => GradientAccumulator {
            full_weight: Some(zero_matrix(vocab_size, vocab_size)),
            adapter_left: None,
            adapter_right: None,
        },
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

fn validate_trainer_config(config: &NativeTrainerConfig) -> Result<(), SftRuntimeError> {
    if config.learning_rate <= 0.0 {
        return Err(SftRuntimeError::Backend(
            "learning rate must be positive".to_string(),
        ));
    }
    if config.max_grad_norm <= 0.0 {
        return Err(SftRuntimeError::Backend(
            "max_grad_norm must be positive".to_string(),
        ));
    }
    Ok(())
}

fn validate_native_start_assets(
    assets: &NativeTrainerAssets,
    request: &BackendStartRequest,
) -> Result<(), SftRuntimeError> {
    if request.identity.job.model_version_id != assets.model.model_version_id {
        return Err(SftRuntimeError::Backend(format!(
            "model asset {} does not match job model {}",
            assets.model.model_version_id, request.identity.job.model_version_id
        )));
    }
    if request.identity.update_mode == LearnerUpdateMode::Adapter {
        let adapter_id = request
            .identity
            .job
            .adapter_version_id
            .as_ref()
            .ok_or_else(|| {
                SftRuntimeError::Backend("adapter job missing adapter id".to_string())
            })?;
        let configured = assets
            .adapter
            .as_ref()
            .ok_or_else(|| SftRuntimeError::Backend("adapter asset not configured".to_string()))?;
        if &configured.adapter_version_id != adapter_id {
            return Err(SftRuntimeError::Backend(format!(
                "adapter asset {} does not match job adapter {}",
                configured.adapter_version_id, adapter_id
            )));
        }
    }
    Ok(())
}

fn require_non_empty(field: &str, value: &str) -> Result<(), SftRuntimeError> {
    if value.trim().is_empty() {
        return Err(SftRuntimeError::Backend(format!("{field} cannot be empty")));
    }
    Ok(())
}

fn require_existing_file(field: &str, path: &Path) -> Result<(), SftRuntimeError> {
    if !path.is_file() {
        return Err(SftRuntimeError::Backend(format!(
            "{field} must reference an existing file"
        )));
    }
    Ok(())
}

impl LocalTrainerBackend for NativeSftTrainerBackend {
    fn backend_name(&self) -> &'static str {
        "native_sft"
    }

    fn start_session(
        &mut self,
        request: &BackendStartRequest,
    ) -> Result<BackendSession, SftRuntimeError> {
        validate_native_start_assets(&self.assets, request)?;

        let session = BackendSession {
            session_id: format!("{}:{}", request.identity.job.job_id, self.backend_name()),
            backend_name: self.backend_name().to_string(),
            update_mode: request.identity.update_mode,
        };
        let state = self.initial_state(request.identity.update_mode)?;
        let gradients = self.empty_gradients(&state);
        self.sessions.insert(
            session.session_id.clone(),
            ActiveSessionState { state, gradients },
        );
        Ok(session)
    }

    fn restore_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        let checkpoint_path = self
            .config
            .artifact_root
            .join("checkpoints")
            .join(&checkpoint.record.checkpoint_id)
            .join("state.json");
        let persisted: PersistedCheckpointState =
            serde_json::from_str(&fs::read_to_string(&checkpoint_path).map_err(io_error)?)
                .map_err(json_error)?;
        let vocab_size = self.assets.tokenizer.vocab_size();
        let active = self.session_state_mut(&session.session_id)?;
        active.state = persisted.state;
        active.gradients = empty_gradients_for_state(vocab_size, &active.state);
        Ok(())
    }

    fn run_micro_batch(
        &mut self,
        session: &BackendSession,
        slice: &MicroBatchSlice,
    ) -> Result<BackendMicroBatchResult, SftRuntimeError> {
        let start = usize::try_from(slice.start_sample)
            .map_err(|_| SftRuntimeError::Backend("start_sample overflow".to_string()))?;
        let count = usize::try_from(slice.sample_count)
            .map_err(|_| SftRuntimeError::Backend("sample_count overflow".to_string()))?;
        let end = start + count;
        let samples = {
            let dataset = self.load_dataset(&slice.storage_uri)?;
            let dataset_slice = dataset.get(start..end).ok_or_else(|| {
                SftRuntimeError::Backend(format!(
                    "dataset slice {}..{} is out of range for {}",
                    start, end, slice.storage_uri
                ))
            })?;
            dataset_slice.to_vec()
        };
        let packed = self.prepare_packed_batch(&samples)?;
        let base_weights = self.assets.model.base_weights.clone();
        let vocab_size = self.assets.tokenizer.vocab_size();
        let active = self.session_state_mut(&session.session_id)?;
        Self::accumulate_batch_gradients(
            &base_weights,
            vocab_size,
            &active.state,
            &mut active.gradients,
            &packed,
        )?;
        Ok(BackendMicroBatchResult {
            samples_processed: slice.sample_count,
        })
    }

    fn finish_optimizer_step(
        &mut self,
        session: &BackendSession,
        window_id: &str,
        optimizer_step: u64,
    ) -> Result<BackendUpdateResult, SftRuntimeError> {
        let config = self.config.clone();
        let vocab_size = self.assets.tokenizer.vocab_size();
        let active = self.session_state_mut(&session.session_id)?;
        Self::apply_optimizer_step(&config, &mut active.state, &active.gradients)?;
        let durable_state_size_bytes =
            serde_json::to_vec(&active.state).map_err(json_error)?.len() as u64;
        active.gradients = empty_gradients_for_state(vocab_size, &active.state);
        Ok(BackendUpdateResult {
            optimizer_step_completed: optimizer_step,
            backend_state_reference: format!("{window_id}:optimizer_step:{optimizer_step}"),
            durable_state_size_bytes,
        })
    }

    fn write_checkpoint(
        &mut self,
        session: &BackendSession,
        checkpoint: &LearnerCheckpoint,
    ) -> Result<(), SftRuntimeError> {
        let artifact_root = self.config.artifact_root.clone();
        let active = self.session_state_mut(&session.session_id)?;
        let directory = artifact_root
            .join("checkpoints")
            .join(&checkpoint.record.checkpoint_id);
        fs::create_dir_all(&directory).map_err(io_error)?;
        let persisted = PersistedCheckpointState {
            session_id: session.session_id.clone(),
            state: active.state.clone(),
        };
        fs::write(
            directory.join("state.json"),
            serde_json::to_vec_pretty(&persisted).map_err(json_error)?,
        )
        .map_err(io_error)?;
        write_json(directory.join("checkpoint.json"), &checkpoint.record)?;
        write_json(
            directory.join("checkpoint_publication.json"),
            &checkpoint.publication,
        )?;
        write_json(
            directory.join("resume_cursor.json"),
            &checkpoint.resume_cursor,
        )?;
        self.write_checkpoint_artifacts(checkpoint)?;
        Ok(())
    }

    fn publish_export(
        &mut self,
        session: &BackendSession,
        export: &ExportArtifact,
    ) -> Result<(), SftRuntimeError> {
        let artifact_root = self.config.artifact_root.clone();
        let precision = self.config.precision;
        let base_weights = self.assets.model.base_weights.clone();
        let active = self.session_state_mut(&session.session_id)?;
        let merged_weights = Self::merged_weights_for_state(&base_weights, &active.state);
        let directory = artifact_root.join("exports").join(&export.artifact_id);
        fs::create_dir_all(&directory).map_err(io_error)?;
        let bundle = PersistedExportBundle {
            publication_id: export.publication_id.clone(),
            artifact_id: export.artifact_id.clone(),
            artifact_kind: export.artifact_kind.clone(),
            model_version_id: export.model_version_id.clone(),
            adapter_version_id: export.adapter_version_id.clone(),
            checkpoint_id: export.checkpoint_id.clone(),
            precision,
            merged_weights,
        };
        fs::write(
            directory.join("export.json"),
            serde_json::to_vec_pretty(&bundle).map_err(json_error)?,
        )
        .map_err(io_error)?;
        self.write_export_artifacts(export)?;
        Ok(())
    }
}

impl GradientAccumulator {
    fn global_norm(&self) -> f32 {
        let mut sum = 0.0f32;
        for matrix in [
            self.full_weight.as_ref(),
            self.adapter_left.as_ref(),
            self.adapter_right.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            for row in matrix {
                for value in row {
                    sum += value * value;
                }
            }
        }
        sum.sqrt().max(1e-12)
    }
}

fn zero_matrix(rows: usize, cols: usize) -> Vec<Vec<f32>> {
    vec![vec![0.0; cols]; rows]
}

fn zero_adam_state(rows: usize, cols: usize) -> AdamMatrixState {
    AdamMatrixState {
        first_moment: zero_matrix(rows, cols),
        second_moment: zero_matrix(rows, cols),
    }
}

fn scheduled_learning_rate(base_lr: f32, warmup_steps: u32, step: u64) -> f32 {
    if warmup_steps == 0 || step as u32 > warmup_steps {
        return base_lr;
    }
    base_lr * (step as f32 / warmup_steps as f32)
}

fn adamw_update(
    params: &mut [Vec<f32>],
    grads: &[Vec<f32>],
    optimizer: &mut AdamMatrixState,
    learning_rate: f32,
    weight_decay: f32,
    clip_scale: f32,
    step: u64,
) {
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let epsilon = 1e-8f32;
    let bias_correction1 = 1.0 - beta1.powi(step as i32);
    let bias_correction2 = 1.0 - beta2.powi(step as i32);

    for row_index in 0..params.len() {
        for col_index in 0..params[row_index].len() {
            let gradient = grads[row_index][col_index] * clip_scale
                + weight_decay * params[row_index][col_index];
            optimizer.first_moment[row_index][col_index] =
                beta1 * optimizer.first_moment[row_index][col_index] + (1.0 - beta1) * gradient;
            optimizer.second_moment[row_index][col_index] = beta2
                * optimizer.second_moment[row_index][col_index]
                + (1.0 - beta2) * gradient * gradient;

            let m_hat = optimizer.first_moment[row_index][col_index] / bias_correction1.max(1e-12);
            let v_hat = optimizer.second_moment[row_index][col_index] / bias_correction2.max(1e-12);
            params[row_index][col_index] -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
        }
    }
}

fn stable_softmax(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps = logits
        .iter()
        .map(|logit| (logit - max_logit).exp())
        .collect::<Vec<_>>();
    let sum = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|value| value / sum).collect()
}

fn resolve_storage_path(storage_uri: &str) -> Result<PathBuf, SftRuntimeError> {
    if let Some(path) = storage_uri.strip_prefix("file://") {
        return Ok(PathBuf::from(path));
    }
    let candidate = Path::new(storage_uri);
    if candidate.is_absolute() || candidate.exists() {
        return Ok(candidate.to_path_buf());
    }
    Err(SftRuntimeError::Backend(format!(
        "unsupported dataset storage uri {storage_uri}"
    )))
}

fn io_error(error: std::io::Error) -> SftRuntimeError {
    SftRuntimeError::Backend(error.to_string())
}

fn json_error(error: serde_json::Error) -> SftRuntimeError {
    SftRuntimeError::Backend(error.to_string())
}

fn write_json<T: Serialize>(path: PathBuf, value: &T) -> Result<(), SftRuntimeError> {
    fs::write(path, serde_json::to_vec_pretty(value).map_err(json_error)?).map_err(io_error)
}

fn env_required(name: &str) -> Result<String, SftRuntimeError> {
    std::env::var(name).map_err(|_| {
        SftRuntimeError::Backend(format!("missing required environment variable {name}"))
    })
}

fn next_request_id() -> String {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or(0);
    format!("sft-{nonce}")
}
