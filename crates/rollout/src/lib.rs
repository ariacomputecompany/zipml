use std::collections::{hash_map::DefaultHasher, BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use shared::{
    authorize_runtime_request, ActorLifecycleState, ActorMode, AuthorizationDeniedReason,
    AuthorizationRequest, AuthorizationStatus, DistributedRolloutWeightRefitOutcome,
    FailoverDecision, ModelSyncPhase, ModelSyncSourceKind, ModelSyncStatus, PolicyPublication,
    ReplayTrace, ResumeMode, RewardAttachment, RoleKind, RolloutEngineMemoryRegionStatus,
    RolloutEngineStatus, RolloutMemoryRegion, RolloutParityMeasurement, RolloutPrompt,
    RolloutRecoveryPoint, RolloutRefitStepKind, RolloutRefitStepPublication,
    RolloutRoutingProvenance, RolloutSampleTrace, RolloutShardSpec, RolloutTelemetry,
    RolloutTraceEnvelope, RolloutWeightRefitMethod, RolloutWeightRefitOutcome,
    RolloutWeightRefitRequest, RolloutWeightRefitSource, RuntimeSecuritySnapshot,
    SecuredResourceKind, SensitiveActionAuditEvent, SensitiveActionKind, TrainerWorkerKind,
    TrainerWorkerPayload, TrainerWorkerProtocol, TrainerWorkerRequestPayload,
    TrainerWorkerRpcMethod, TrainerWorkerRpcRequest, TrainerWorkerRpcResponse,
    TrainerWorkerStartPayload, VerifierAttachment, WorkloadKind,
};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionDisposition {
    Completed,
    InterruptedForRecovery,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RolloutError {
    SecurityDenied {
        action: SensitiveActionKind,
        reason: AuthorizationDeniedReason,
    },
    UnsupportedActorMode {
        actor_device_id: String,
        actor_mode: ActorMode,
        shard_mode: ActorMode,
    },
    PolicyNotActivated {
        actor_device_id: String,
        required_policy_sequence: u64,
    },
    StalePolicy {
        actor_device_id: String,
        active_policy_sequence: u64,
        required_policy_sequence: u64,
    },
    VersionSkew {
        actor_device_id: String,
        active_policy_sequence: u64,
        shard_policy_sequence: u64,
    },
    PolicyMismatchOnRecovery {
        rollout_shard_id: String,
        recovery_policy_sequence: u64,
        shard_policy_sequence: u64,
    },
    ActorDeviceMismatch {
        runtime_actor_device_id: String,
        shard_actor_device_id: String,
    },
    MissingRewardVersion {
        rollout_shard_id: String,
    },
    MissingVerifierVersion {
        rollout_shard_id: String,
    },
    UnknownActor {
        actor_device_id: String,
    },
    UnsupportedFailoverRole {
        role: RoleKind,
    },
    MissingRecoveryPoint {
        rollout_shard_id: String,
    },
    MissingReplacementActor {
        role: RoleKind,
    },
    UnsupportedResumeMode {
        role: RoleKind,
        resume_mode: ResumeMode,
    },
    UnsupportedEngineControl {
        actor_device_id: String,
        operation: &'static str,
    },
    EngineNotIdle {
        actor_device_id: String,
        operation: &'static str,
        lifecycle_state: ActorLifecycleState,
    },
    MissingPausedContinuation {
        rollout_shard_id: String,
    },
    RefitPolicySequenceMismatch {
        actor_device_id: String,
        active_policy_sequence: u64,
        requested_policy_sequence: u64,
    },
    RefitMissingUpdateBackend {
        actor_device_id: String,
        method: RolloutWeightRefitMethod,
    },
    RefitBackendMismatch {
        actor_device_id: String,
        expected_backend: String,
        requested_backend: String,
    },
    DistributedRefitRequiresMultipleActors {
        refit_id: String,
    },
    DistributedRefitFailed {
        refit_id: String,
        failed_actor_device_id: String,
        rolled_back_actor_device_ids: Vec<String>,
        reason: String,
    },
    MissingParityMeasurement {
        rollout_shard_id: String,
        prompt_id: String,
    },
    ParityDriftExceeded {
        actor_device_id: String,
        prompt_id: String,
        observed_logprob_drift_micros: u64,
        max_logprob_drift_micros: u64,
    },
    Backend(String),
}

impl fmt::Display for RolloutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SecurityDenied { action, reason } => {
                write!(f, "rollout security denied {:?}: {:?}", action, reason)
            }
            Self::UnsupportedActorMode {
                actor_device_id,
                actor_mode,
                shard_mode,
            } => write!(
                f,
                "actor {} in mode {:?} cannot execute shard mode {:?}",
                actor_device_id, actor_mode, shard_mode
            ),
            Self::PolicyNotActivated {
                actor_device_id,
                required_policy_sequence,
            } => write!(
                f,
                "actor {} has not activated required policy sequence {}",
                actor_device_id, required_policy_sequence
            ),
            Self::StalePolicy {
                actor_device_id,
                active_policy_sequence,
                required_policy_sequence,
            } => write!(
                f,
                "actor {} is stale at policy sequence {} and requires {}",
                actor_device_id, active_policy_sequence, required_policy_sequence
            ),
            Self::VersionSkew {
                actor_device_id,
                active_policy_sequence,
                shard_policy_sequence,
            } => write!(
                f,
                "actor {} is ahead at policy sequence {} for shard sequence {}",
                actor_device_id, active_policy_sequence, shard_policy_sequence
            ),
            Self::PolicyMismatchOnRecovery {
                rollout_shard_id,
                recovery_policy_sequence,
                shard_policy_sequence,
            } => write!(
                f,
                "recovery point for shard {} used policy {} but shard requires {}",
                rollout_shard_id, recovery_policy_sequence, shard_policy_sequence
            ),
            Self::ActorDeviceMismatch {
                runtime_actor_device_id,
                shard_actor_device_id,
            } => write!(
                f,
                "runtime actor {} cannot execute shard assigned to {}",
                runtime_actor_device_id, shard_actor_device_id
            ),
            Self::MissingRewardVersion { rollout_shard_id } => {
                write!(
                    f,
                    "rollout shard {} is missing reward version",
                    rollout_shard_id
                )
            }
            Self::MissingVerifierVersion { rollout_shard_id } => {
                write!(
                    f,
                    "rollout shard {} is missing verifier version",
                    rollout_shard_id
                )
            }
            Self::UnknownActor { actor_device_id } => {
                write!(f, "unknown actor {}", actor_device_id)
            }
            Self::UnsupportedFailoverRole { role } => {
                write!(
                    f,
                    "rollout failover does not support runtime role {:?}",
                    role
                )
            }
            Self::MissingRecoveryPoint { rollout_shard_id } => write!(
                f,
                "rollout shard {} cannot resume without a recovery point",
                rollout_shard_id
            ),
            Self::MissingReplacementActor { role } => {
                write!(f, "missing replacement actor for failover role {:?}", role)
            }
            Self::UnsupportedResumeMode { role, resume_mode } => write!(
                f,
                "unsupported resume mode {:?} for rollout failover role {:?}",
                resume_mode, role
            ),
            Self::UnsupportedEngineControl {
                actor_device_id,
                operation,
            } => write!(
                f,
                "actor {} does not support rollout engine operation {}",
                actor_device_id, operation
            ),
            Self::EngineNotIdle {
                actor_device_id,
                operation,
                lifecycle_state,
            } => write!(
                f,
                "actor {} is not idle for {} while in lifecycle state {:?}",
                actor_device_id, operation, lifecycle_state
            ),
            Self::MissingPausedContinuation { rollout_shard_id } => write!(
                f,
                "rollout shard {} has no paused continuation to resume",
                rollout_shard_id
            ),
            Self::RefitPolicySequenceMismatch {
                actor_device_id,
                active_policy_sequence,
                requested_policy_sequence,
            } => write!(
                f,
                "actor {} has policy sequence {} but refit requested {}",
                actor_device_id, active_policy_sequence, requested_policy_sequence
            ),
            Self::RefitMissingUpdateBackend {
                actor_device_id,
                method,
            } => write!(
                f,
                "actor {} missing update backend for refit method {:?}",
                actor_device_id, method
            ),
            Self::RefitBackendMismatch {
                actor_device_id,
                expected_backend,
                requested_backend,
            } => write!(
                f,
                "actor {} expected refit backend {} but received {}",
                actor_device_id, expected_backend, requested_backend
            ),
            Self::DistributedRefitRequiresMultipleActors { refit_id } => {
                write!(f, "distributed refit {} requires multiple actors", refit_id)
            }
            Self::DistributedRefitFailed {
                refit_id,
                failed_actor_device_id,
                rolled_back_actor_device_ids,
                reason,
            } => write!(
                f,
                "distributed refit {} failed on actor {} after rollback of [{}]: {}",
                refit_id,
                failed_actor_device_id,
                rolled_back_actor_device_ids.join(","),
                reason
            ),
            Self::MissingParityMeasurement {
                rollout_shard_id,
                prompt_id,
            } => write!(
                f,
                "rollout shard {} missing parity measurement for prompt {}",
                rollout_shard_id, prompt_id
            ),
            Self::ParityDriftExceeded {
                actor_device_id,
                prompt_id,
                observed_logprob_drift_micros,
                max_logprob_drift_micros,
            } => write!(
                f,
                "actor {} observed parity drift {} micros for prompt {} above {}",
                actor_device_id, observed_logprob_drift_micros, prompt_id, max_logprob_drift_micros
            ),
            Self::Backend(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for RolloutError {}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BatchExecutionPolicy {
    pub max_batch_size: usize,
    pub slow_verifier_threshold_ms: u64,
}

impl Default for BatchExecutionPolicy {
    fn default() -> Self {
        Self {
            max_batch_size: 4,
            slow_verifier_threshold_ms: 250,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActorRuntimeConfig {
    pub actor_device_id: String,
    pub actor_mode: ActorMode,
    pub tokens_per_second: u32,
    pub fixed_overhead_ms_per_batch: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RewardResult {
    pub prompt_id: String,
    pub score_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerifierResult {
    pub prompt_id: String,
    pub verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendRewardResult {
    pub prompt_id: String,
    pub score_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendVerifierResult {
    pub prompt_id: String,
    pub verdict: String,
}

pub trait RewardModelClient {
    fn score_batch(
        &self,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<RewardResult>, u64), RolloutError>;
}

pub trait VerifierClient {
    fn verify_batch(
        &self,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<VerifierResult>, u64), RolloutError>;
}

pub trait ParityProbeClient {
    fn measure_batch(
        &self,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<RolloutParityMeasurement>, u64), RolloutError>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GenerationBackendBinding {
    pub binding_id: String,
    pub tokenizer_id: String,
    pub runtime_family: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GeneratedPrompt {
    pub prompt_id: String,
    pub completion_text: String,
    #[serde(default)]
    pub completion_token_ids: Vec<u32>,
    pub output_token_count: u32,
    pub policy_logprob_micros: i64,
    pub reference_logprob_micros: Option<i64>,
    pub route_instability_event: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GeneratedBatch {
    pub prompts: Vec<GeneratedPrompt>,
    pub actor_compute_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightRefreshResult {
    pub backend_version: String,
    pub refreshed_weight_label: String,
    pub routing_cache_resident: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutRuntimeStateRequest {
    pub regions: Vec<RolloutMemoryRegion>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendRuntimeState {
    pub lifecycle_state: ActorLifecycleState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_weight_version_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_routing_artifact_id: Option<String>,
    pub active_batch_count: u32,
    pub pending_prompt_count: u32,
    pub draining: bool,
    pub memory_regions: Vec<RolloutEngineMemoryRegionStatus>,
}

pub trait RolloutGenerationBackend {
    fn backend_name(&self) -> &'static str;

    fn backend_version(&self) -> &'static str;

    fn bind_runtime(
        &mut self,
        identity: &RolloutRuntimeIdentity,
        config: &ActorRuntimeConfig,
    ) -> GenerationBackendBinding;

    fn activate_policy(
        &mut self,
        binding: &GenerationBackendBinding,
        publication: &PolicyPublication,
        routing: &RolloutRoutingProvenance,
    );

    fn refresh_weights(
        &mut self,
        binding: &GenerationBackendBinding,
        request: &RolloutWeightRefitRequest,
    ) -> WeightRefreshResult;

    fn plan_batch_size(
        &self,
        binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
        batch_policy: &BatchExecutionPolicy,
    ) -> usize;

    fn generate_batch(
        &mut self,
        binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<GeneratedBatch, RolloutError>;

    fn score_reward_batch(
        &mut self,
        binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<BackendRewardResult>, u64), RolloutError>;

    fn verify_batch(
        &mut self,
        binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<BackendVerifierResult>, u64), RolloutError>;

    fn inspect_runtime_state(
        &mut self,
        _binding: &GenerationBackendBinding,
    ) -> Result<Option<BackendRuntimeState>, RolloutError> {
        Ok(None)
    }

    fn release_memory(
        &mut self,
        _binding: &GenerationBackendBinding,
        _regions: &[RolloutMemoryRegion],
    ) -> Result<Option<BackendRuntimeState>, RolloutError> {
        Ok(None)
    }

    fn resume_memory(
        &mut self,
        _binding: &GenerationBackendBinding,
        _regions: &[RolloutMemoryRegion],
    ) -> Result<Option<BackendRuntimeState>, RolloutError> {
        Ok(None)
    }
}

#[derive(Debug, Clone)]
pub struct RolloutTestFixtureBackend {
    tokenizer_namespace: String,
    runtime_family: String,
    active_weight_version_label: Option<String>,
}

impl Default for RolloutTestFixtureBackend {
    fn default() -> Self {
        Self {
            tokenizer_namespace: "zipml-test-fixture".to_string(),
            runtime_family: "rollout-test-fixture".to_string(),
            active_weight_version_label: None,
        }
    }
}

impl RolloutGenerationBackend for RolloutTestFixtureBackend {
    fn backend_name(&self) -> &'static str {
        "zipml-rollout-test-fixture"
    }

    fn backend_version(&self) -> &'static str {
        "0.2.0"
    }

    fn bind_runtime(
        &mut self,
        identity: &RolloutRuntimeIdentity,
        config: &ActorRuntimeConfig,
    ) -> GenerationBackendBinding {
        GenerationBackendBinding {
            binding_id: format!("binding-{}", identity.actor_device_id),
            tokenizer_id: format!(
                "{}:{}:{}",
                self.tokenizer_namespace, identity.workload_kind as u8, config.actor_mode as u8
            ),
            runtime_family: self.runtime_family.clone(),
        }
    }

    fn activate_policy(
        &mut self,
        _binding: &GenerationBackendBinding,
        publication: &PolicyPublication,
        _routing: &RolloutRoutingProvenance,
    ) {
        self.active_weight_version_label = publication.weight_version_label.clone();
    }

    fn refresh_weights(
        &mut self,
        _binding: &GenerationBackendBinding,
        request: &RolloutWeightRefitRequest,
    ) -> WeightRefreshResult {
        self.active_weight_version_label = Some(request.target_weight_version_label.clone());
        WeightRefreshResult {
            backend_version: self.backend_version().to_string(),
            refreshed_weight_label: request.target_weight_version_label.clone(),
            routing_cache_resident: matches!(
                request.source,
                RolloutWeightRefitSource::FromDistributed { .. }
            ),
        }
    }

    fn plan_batch_size(
        &self,
        _binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
        batch_policy: &BatchExecutionPolicy,
    ) -> usize {
        match shard.routing_provenance.expert_count {
            Some(expert_count) if expert_count > 1 => {
                let routing_width = expert_count as usize;
                let target = if prompts.len() >= routing_width * 2 {
                    batch_policy.max_batch_size.min(routing_width * 2)
                } else {
                    prompts.len().min(batch_policy.max_batch_size)
                };
                target.max(1)
            }
            _ => prompts.len().min(batch_policy.max_batch_size).max(1),
        }
    }

    fn generate_batch(
        &mut self,
        binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<GeneratedBatch, RolloutError> {
        let generated_prompts = prompts
            .iter()
            .enumerate()
            .map(|(index, prompt)| {
                let output_token_count = prompt.max_output_tokens;
                let base_logprob =
                    -((prompt.input_token_count as i64 * 137) + (output_token_count as i64 * 97));
                let route_bias = shard
                    .routing_provenance
                    .expert_count
                    .map(|count| count as i64 * 11)
                    .unwrap_or(0);
                let policy_logprob_micros = base_logprob - route_bias - index as i64;
                let reference_logprob_micros = shard
                    .reference_model_version_id
                    .as_ref()
                    .map(|_| policy_logprob_micros - 23);
                let route_instability_event = shard
                    .routing_provenance
                    .expert_count
                    .map(|count| count > 1 && index + 1 == prompts.len() && prompts.len() % 2 == 1)
                    .unwrap_or(false);
                GeneratedPrompt {
                    prompt_id: prompt.prompt_id.clone(),
                    completion_text: format!(
                        "[{}:{}] {} => {} tokens @policy {}",
                        binding.runtime_family,
                        binding.tokenizer_id,
                        prompt.prompt_text,
                        output_token_count,
                        shard.policy.policy_sequence
                    ),
                    completion_token_ids: vec![1; output_token_count as usize],
                    output_token_count,
                    policy_logprob_micros,
                    reference_logprob_micros,
                    route_instability_event,
                }
            })
            .collect::<Vec<_>>();

        let token_count: u64 = prompts
            .iter()
            .map(|prompt| u64::from(prompt.input_token_count + prompt.max_output_tokens))
            .sum();
        let routing_penalty_ms = u64::from(shard.routing_provenance.expert_count.unwrap_or(1));

        Ok(GeneratedBatch {
            prompts: generated_prompts,
            actor_compute_ms: ceil_div(token_count * 1_000, 1_500) + routing_penalty_ms,
        })
    }

    fn score_reward_batch(
        &mut self,
        _binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<BackendRewardResult>, u64), RolloutError> {
        let results = prompts
            .iter()
            .map(|prompt| BackendRewardResult {
                prompt_id: prompt.prompt_id.clone(),
                score_micros: i64::from(prompt.input_token_count) * 1_000
                    + i64::from(prompt.max_output_tokens) * 250
                    + i64::from(shard.routing_provenance.expert_count.unwrap_or(1)) * 100,
            })
            .collect();
        Ok((results, 9))
    }

    fn verify_batch(
        &mut self,
        _binding: &GenerationBackendBinding,
        _shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<BackendVerifierResult>, u64), RolloutError> {
        let results = prompts
            .iter()
            .map(|prompt| BackendVerifierResult {
                prompt_id: prompt.prompt_id.clone(),
                verdict: if prompt.prompt_text.contains("unsafe") {
                    "reject".to_string()
                } else {
                    "pass".to_string()
                },
            })
            .collect();
        Ok((results, 11))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutAssetFileSpec {
    pub path: String,
    pub revision_identity: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutAssetManifest {
    pub revision_identity: String,
    pub tokenizer: RolloutAssetFileSpec,
    pub model_config: RolloutAssetFileSpec,
    pub policy_model: RolloutAssetFileSpec,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<RolloutAssetFileSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_model: Option<RolloutAssetFileSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_model: Option<RolloutAssetFileSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_model: Option<RolloutAssetFileSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PytorchRolloutAssets {
    pub framework: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest: Option<RolloutAssetManifest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution: Option<PytorchRolloutExecutionConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PytorchRolloutExecutionConfig {
    pub target: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    pub dtype: String,
    pub max_sequence_length: u32,
    pub allow_cpu_fallback: bool,
}

impl Default for PytorchRolloutAssets {
    fn default() -> Self {
        Self {
            framework: "pytorch".to_string(),
            manifest: None,
            execution: Some(PytorchRolloutExecutionConfig::default()),
        }
    }
}

impl Default for PytorchRolloutExecutionConfig {
    fn default() -> Self {
        Self {
            target: "cpu".to_string(),
            device_id: None,
            dtype: "float32".to_string(),
            max_sequence_length: 64,
            allow_cpu_fallback: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PytorchRolloutConfig {
    pub artifact_root: PathBuf,
}

impl Default for PytorchRolloutConfig {
    fn default() -> Self {
        Self {
            artifact_root: std::env::temp_dir().join("zipml-pytorch-rollout"),
        }
    }
}

impl PytorchRolloutConfig {
    pub fn validate(self) -> Result<Self, RolloutError> {
        fs::create_dir_all(self.artifact_root.join("sessions")).map_err(|error| {
            RolloutError::Backend(format!("failed to prepare rollout artifacts: {error}"))
        })?;
        Ok(self)
    }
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

    pub fn from_env() -> Result<Self, RolloutError> {
        Ok(Self {
            requests_dir: PathBuf::from(env_required("ZIPML_WORKER_REQUESTS_DIR")?),
            responses_dir: PathBuf::from(env_required("ZIPML_WORKER_RESPONSES_DIR")?),
            timeout: Duration::from_secs(5),
            protocol: TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            runtime_generation: env_required("ZIPML_RUNTIME_GENERATION")?,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutBackendStartRequest {
    pub identity: RolloutRuntimeIdentity,
    pub config: ActorRuntimeConfig,
    pub started_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutPolicyActivationRequest {
    pub publication: PolicyPublication,
    pub routing: RolloutRoutingProvenance,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutBatchRequest {
    pub shard: RolloutShardSpec,
    pub prompts: Vec<RolloutPrompt>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutRewardBatchResponse {
    pub results: Vec<BackendRewardResult>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutVerifyBatchResponse {
    pub results: Vec<BackendVerifierResult>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerGeneratedBatch {
    pub prompts: Vec<GeneratedPrompt>,
    pub actor_compute_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutRuntimeStateResponse {
    pub binding: GenerationBackendBinding,
    pub lifecycle_state: ActorLifecycleState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_weight_version_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_routing_artifact_id: Option<String>,
    pub active_batch_count: u32,
    pub pending_prompt_count: u32,
    pub draining: bool,
    pub memory_regions: Vec<RolloutEngineMemoryRegionStatus>,
}

#[derive(Debug, Clone)]
pub struct PytorchRolloutBackend {
    assets: PytorchRolloutAssets,
    config: PytorchRolloutConfig,
    control_plane: TrainerWorkerControlPlane,
    session_id: Option<String>,
    active_weight_version_label: Option<String>,
}

impl PytorchRolloutBackend {
    pub fn new(
        assets: PytorchRolloutAssets,
        config: PytorchRolloutConfig,
        control_plane: TrainerWorkerControlPlane,
    ) -> Result<Self, RolloutError> {
        let config = config.validate()?;
        fs::create_dir_all(&control_plane.requests_dir).map_err(io_error)?;
        fs::create_dir_all(&control_plane.responses_dir).map_err(io_error)?;
        Ok(Self {
            assets,
            config,
            control_plane,
            session_id: None,
            active_weight_version_label: None,
        })
    }

    pub fn from_env(
        assets: PytorchRolloutAssets,
        config: PytorchRolloutConfig,
    ) -> Result<Self, RolloutError> {
        Self::new(assets, config, TrainerWorkerControlPlane::from_env()?)
    }

    pub fn start_worker_session(
        &mut self,
        identity: &RolloutRuntimeIdentity,
        config: &ActorRuntimeConfig,
    ) -> Result<GenerationBackendBinding, RolloutError> {
        let response: Value = self.rpc(
            TrainerWorkerRpcMethod::StartSession,
            None,
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rollout,
                TrainerWorkerStartPayload {
                    request: RolloutBackendStartRequest {
                        identity: identity.clone(),
                        config: config.clone(),
                        started_at: now_rfc3339(),
                    },
                    assets: self.assets.clone(),
                    config: self.config.clone(),
                },
            ),
        )?;
        let session_id = response
            .get("session_id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                RolloutError::Backend("rollout worker session_id should be present".to_string())
            })?
            .to_string();
        let binding = response.get("binding").cloned().ok_or_else(|| {
            RolloutError::Backend("rollout worker binding should be present".to_string())
        })?;
        let binding: GenerationBackendBinding =
            serde_json::from_value(binding).map_err(json_error)?;
        self.session_id = Some(session_id);
        Ok(binding)
    }

    fn rpc<T: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        method: TrainerWorkerRpcMethod,
        session_id: Option<&str>,
        payload: &T,
    ) -> Result<R, RolloutError> {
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
                    return Err(RolloutError::Backend(format!(
                        "trainer worker protocol mismatch: expected {:?}, got {:?}",
                        self.control_plane.protocol, response.protocol
                    )));
                }
                if response.runtime_generation != self.control_plane.runtime_generation {
                    return Err(RolloutError::Backend(format!(
                        "trainer worker runtime generation mismatch: expected {}, got {}",
                        self.control_plane.runtime_generation, response.runtime_generation
                    )));
                }
                if response.worker_version.trim().is_empty() {
                    return Err(RolloutError::Backend(
                        "trainer worker response missing worker_version".to_string(),
                    ));
                }
                if !response.success {
                    let message = response
                        .error
                        .map(|error| error.message)
                        .unwrap_or_else(|| "trainer worker request failed".to_string());
                    return Err(RolloutError::Backend(message));
                }
                let payload = response.payload.ok_or_else(|| {
                    RolloutError::Backend("trainer worker response payload missing".to_string())
                })?;
                return serde_json::from_value(payload).map_err(json_error);
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        cleanup_rpc_transport_files(&request_path, &response_path).map_err(io_error)?;
        Err(RolloutError::Backend(format!(
            "trainer worker request timed out after {:?}",
            self.control_plane.timeout
        )))
    }

    fn require_session_id(&self) -> Result<&str, RolloutError> {
        self.session_id.as_deref().ok_or_else(|| {
            RolloutError::Backend("rollout worker session has not been started".to_string())
        })
    }

    fn fetch_runtime_state(&self) -> Result<BackendRuntimeState, RolloutError> {
        let response: RolloutRuntimeStateResponse = self.rpc(
            TrainerWorkerRpcMethod::InspectRolloutRuntime,
            Some(self.require_session_id()?),
            &TrainerWorkerPayload::new(TrainerWorkerKind::Rollout, serde_json::json!({})),
        )?;
        Ok(BackendRuntimeState {
            lifecycle_state: response.lifecycle_state,
            active_weight_version_label: response.active_weight_version_label,
            active_routing_artifact_id: response.active_routing_artifact_id,
            active_batch_count: response.active_batch_count,
            pending_prompt_count: response.pending_prompt_count,
            draining: response.draining,
            memory_regions: response.memory_regions,
        })
    }
}

impl RolloutGenerationBackend for PytorchRolloutBackend {
    fn backend_name(&self) -> &'static str {
        "pytorch_rollout"
    }

    fn backend_version(&self) -> &'static str {
        "0.2.0"
    }

    fn bind_runtime(
        &mut self,
        identity: &RolloutRuntimeIdentity,
        config: &ActorRuntimeConfig,
    ) -> GenerationBackendBinding {
        self.start_worker_session(identity, config)
            .expect("rollout worker start_session should succeed")
    }

    fn activate_policy(
        &mut self,
        _binding: &GenerationBackendBinding,
        publication: &PolicyPublication,
        routing: &RolloutRoutingProvenance,
    ) {
        let _: Value = self
            .rpc(
                TrainerWorkerRpcMethod::ActivateRolloutPolicy,
                Some(
                    self.require_session_id()
                        .expect("rollout worker session must be active"),
                ),
                &TrainerWorkerPayload::new(
                    TrainerWorkerKind::Rollout,
                    RolloutPolicyActivationRequest {
                        publication: publication.clone(),
                        routing: routing.clone(),
                    },
                ),
            )
            .expect("rollout worker activate_policy should succeed");
        self.active_weight_version_label = publication.weight_version_label.clone();
    }

    fn refresh_weights(
        &mut self,
        _binding: &GenerationBackendBinding,
        request: &RolloutWeightRefitRequest,
    ) -> WeightRefreshResult {
        let result: WeightRefreshResult = self
            .rpc(
                TrainerWorkerRpcMethod::RefreshRolloutWeights,
                Some(
                    self.require_session_id()
                        .expect("rollout worker session must be active"),
                ),
                &TrainerWorkerPayload::new(
                    TrainerWorkerKind::Rollout,
                    TrainerWorkerRequestPayload {
                        request: request.clone(),
                    },
                ),
            )
            .expect("rollout worker refresh_weights should succeed");
        self.active_weight_version_label = Some(result.refreshed_weight_label.clone());
        result
    }

    fn plan_batch_size(
        &self,
        _binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
        batch_policy: &BatchExecutionPolicy,
    ) -> usize {
        match shard.routing_provenance.expert_count {
            Some(expert_count) if expert_count > 1 => {
                let routing_width = expert_count as usize;
                let target = if prompts.len() >= routing_width * 2 {
                    batch_policy.max_batch_size.min(routing_width * 2)
                } else {
                    prompts.len().min(batch_policy.max_batch_size)
                };
                target.max(1)
            }
            _ => prompts.len().min(batch_policy.max_batch_size).max(1),
        }
    }

    fn generate_batch(
        &mut self,
        _binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<GeneratedBatch, RolloutError> {
        let response: WorkerGeneratedBatch = self.rpc(
            TrainerWorkerRpcMethod::GenerateRolloutBatch,
            Some(self.require_session_id()?),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rollout,
                RolloutBatchRequest {
                    shard: shard.clone(),
                    prompts: prompts.to_vec(),
                },
            ),
        )?;
        Ok(GeneratedBatch {
            prompts: response.prompts,
            actor_compute_ms: response.actor_compute_ms,
        })
    }

    fn score_reward_batch(
        &mut self,
        _binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<BackendRewardResult>, u64), RolloutError> {
        let response: RolloutRewardBatchResponse = self.rpc(
            TrainerWorkerRpcMethod::ScoreRolloutRewards,
            Some(self.require_session_id()?),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rollout,
                RolloutBatchRequest {
                    shard: shard.clone(),
                    prompts: prompts.to_vec(),
                },
            ),
        )?;
        Ok((response.results, response.latency_ms))
    }

    fn verify_batch(
        &mut self,
        _binding: &GenerationBackendBinding,
        shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<BackendVerifierResult>, u64), RolloutError> {
        let response: RolloutVerifyBatchResponse = self.rpc(
            TrainerWorkerRpcMethod::VerifyRolloutBatch,
            Some(self.require_session_id()?),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rollout,
                RolloutBatchRequest {
                    shard: shard.clone(),
                    prompts: prompts.to_vec(),
                },
            ),
        )?;
        Ok((response.results, response.latency_ms))
    }

    fn inspect_runtime_state(
        &mut self,
        _binding: &GenerationBackendBinding,
    ) -> Result<Option<BackendRuntimeState>, RolloutError> {
        Ok(Some(self.fetch_runtime_state()?))
    }

    fn release_memory(
        &mut self,
        _binding: &GenerationBackendBinding,
        regions: &[RolloutMemoryRegion],
    ) -> Result<Option<BackendRuntimeState>, RolloutError> {
        let response: RolloutRuntimeStateResponse = self.rpc(
            TrainerWorkerRpcMethod::ReleaseRolloutMemory,
            Some(self.require_session_id()?),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rollout,
                RolloutRuntimeStateRequest {
                    regions: regions.to_vec(),
                },
            ),
        )?;
        Ok(Some(BackendRuntimeState {
            lifecycle_state: response.lifecycle_state,
            active_weight_version_label: response.active_weight_version_label,
            active_routing_artifact_id: response.active_routing_artifact_id,
            active_batch_count: response.active_batch_count,
            pending_prompt_count: response.pending_prompt_count,
            draining: response.draining,
            memory_regions: response.memory_regions,
        }))
    }

    fn resume_memory(
        &mut self,
        _binding: &GenerationBackendBinding,
        regions: &[RolloutMemoryRegion],
    ) -> Result<Option<BackendRuntimeState>, RolloutError> {
        let response: RolloutRuntimeStateResponse = self.rpc(
            TrainerWorkerRpcMethod::ResumeRolloutMemory,
            Some(self.require_session_id()?),
            &TrainerWorkerPayload::new(
                TrainerWorkerKind::Rollout,
                RolloutRuntimeStateRequest {
                    regions: regions.to_vec(),
                },
            ),
        )?;
        Ok(Some(BackendRuntimeState {
            lifecycle_state: response.lifecycle_state,
            active_weight_version_label: response.active_weight_version_label,
            active_routing_artifact_id: response.active_routing_artifact_id,
            active_batch_count: response.active_batch_count,
            pending_prompt_count: response.pending_prompt_count,
            draining: response.draining,
            memory_regions: response.memory_regions,
        }))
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

fn io_error(error: std::io::Error) -> RolloutError {
    RolloutError::Backend(error.to_string())
}

fn json_error(error: serde_json::Error) -> RolloutError {
    RolloutError::Backend(error.to_string())
}

fn env_required(name: &str) -> Result<String, RolloutError> {
    std::env::var(name)
        .map_err(|_| RolloutError::Backend(format!("missing required environment variable {name}")))
        .map(|value| value.trim().to_string())
        .and_then(|value| {
            if value.is_empty() {
                Err(RolloutError::Backend(format!(
                    "missing required environment variable {name}"
                )))
            } else {
                Ok(value)
            }
        })
}

fn next_request_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    format!("rollout-rpc-{nanos}")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutionControl {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_batches: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutExecutionOutcome {
    pub disposition: ExecutionDisposition,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_trace: Option<ReplayTrace>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_envelope: Option<RolloutTraceEnvelope>,
    pub recovery_point: RolloutRecoveryPoint,
    pub telemetry: RolloutTelemetry,
    #[serde(default)]
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CoordinatorTelemetry {
    pub actor_count: u32,
    pub shard_count: u32,
    pub total_samples: u64,
    pub total_tokens: u64,
    pub total_batches: u32,
    pub total_wall_time_ms: u64,
    pub aggregate_samples_per_second_micros: u64,
    pub aggregate_tokens_per_second_micros: u64,
    pub stale_policy_events: u32,
    pub version_skew_events: u32,
    #[serde(default)]
    pub per_actor: Vec<RolloutTelemetry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutRuntimeIdentity {
    pub network_id: String,
    pub actor_device_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RolloutRuntimeSecurity {
    pub snapshot: RuntimeSecuritySnapshot,
}

pub struct ActorRuntime {
    config: ActorRuntimeConfig,
    identity: RolloutRuntimeIdentity,
    security: RolloutRuntimeSecurity,
    backend: Box<dyn RolloutGenerationBackend>,
    backend_binding: GenerationBackendBinding,
    lifecycle_state: ActorLifecycleState,
    active_routing_artifact_id: Option<String>,
    active_policy: Option<PolicyPublication>,
    paused_recovery_points: BTreeMap<String, RolloutRecoveryPoint>,
    memory_regions: BTreeMap<RolloutMemoryRegion, RolloutEngineMemoryRegionStatus>,
    total_paused_requests: u32,
    total_resumed_requests: u32,
    model_sync_status: Option<ModelSyncStatus>,
    refit_publications: Vec<RolloutRefitStepPublication>,
    active_batch_count: u32,
    pending_prompt_count: u32,
    draining: bool,
    last_error: Option<String>,
    security_audits: Vec<SensitiveActionAuditEvent>,
}

#[derive(Debug, Clone)]
struct RefitRollbackSnapshot {
    lifecycle_state: ActorLifecycleState,
    model_sync_status: Option<ModelSyncStatus>,
    paused_recovery_points: BTreeMap<String, RolloutRecoveryPoint>,
    memory_regions: BTreeMap<RolloutMemoryRegion, RolloutEngineMemoryRegionStatus>,
    total_paused_requests: u32,
    total_resumed_requests: u32,
}

impl ActorRuntime {
    pub fn test_fixture(
        config: ActorRuntimeConfig,
        identity: RolloutRuntimeIdentity,
        security: RolloutRuntimeSecurity,
    ) -> Self {
        Self::with_backend(
            config,
            identity,
            security,
            Box::<RolloutTestFixtureBackend>::default(),
        )
    }

    pub fn with_backend(
        config: ActorRuntimeConfig,
        identity: RolloutRuntimeIdentity,
        security: RolloutRuntimeSecurity,
        mut backend: Box<dyn RolloutGenerationBackend>,
    ) -> Self {
        let backend_binding = backend.bind_runtime(&identity, &config);
        Self {
            config,
            identity,
            security,
            backend,
            backend_binding,
            lifecycle_state: ActorLifecycleState::Registering,
            active_routing_artifact_id: None,
            active_policy: None,
            paused_recovery_points: BTreeMap::new(),
            memory_regions: default_memory_regions(),
            total_paused_requests: 0,
            total_resumed_requests: 0,
            model_sync_status: None,
            refit_publications: Vec::new(),
            active_batch_count: 0,
            pending_prompt_count: 0,
            draining: false,
            last_error: None,
            security_audits: Vec::new(),
        }
    }

    pub fn activate_policy(&mut self, publication: PolicyPublication) {
        let activated_weight_version_label = publication.weight_version_label.clone();
        self.lifecycle_state = ActorLifecycleState::ActivatingPolicy;
        self.model_sync_status = Some(ModelSyncStatus {
            source_kind: ModelSyncSourceKind::PolicyActivation,
            publication_id: Some(publication.publication_id.clone()),
            refit_id: None,
            policy_sequence: publication.policy_sequence,
            method: None,
            target_weight_version_label: activated_weight_version_label.clone(),
            active_weight_version_label: None,
            phase: ModelSyncPhase::Applying,
            requested_at: publication.created_at.clone(),
            started_at: Some(now_rfc3339()),
            completed_at: None,
            propagation_lag_ms: None,
            last_error: None,
        });
        self.backend.activate_policy(
            &self.backend_binding,
            &publication,
            &RolloutRoutingProvenance::default(),
        );
        self.active_policy = Some(publication);
        self.active_routing_artifact_id = None;
        self.memory_regions = default_memory_regions();
        self.set_memory_region_resident(RolloutMemoryRegion::Weights, true);
        self.last_error = None;
        self.active_batch_count = 0;
        self.pending_prompt_count = 0;
        self.draining = false;
        self.lifecycle_state = ActorLifecycleState::Ready;
        if let Some(model_sync) = self.model_sync_status.as_mut() {
            model_sync.phase = ModelSyncPhase::Active;
            model_sync.active_weight_version_label = activated_weight_version_label;
            model_sync.completed_at = Some(now_rfc3339());
        }
        if let Ok(Some(state)) = self.backend.inspect_runtime_state(&self.backend_binding) {
            self.apply_backend_runtime_state(state);
        }
    }

    pub fn mark_failed(&mut self, error: impl Into<String>) {
        let error = error.into();
        self.last_error = Some(error.clone());
        if let Some(model_sync) = self.model_sync_status.as_mut() {
            model_sync.phase = ModelSyncPhase::Failed;
            model_sync.last_error = Some(error);
        }
        self.lifecycle_state = ActorLifecycleState::Failed;
    }

    pub fn recover(&mut self) {
        self.lifecycle_state = ActorLifecycleState::Recovering;
        self.lifecycle_state = if self.active_policy.is_some() {
            ActorLifecycleState::Ready
        } else {
            ActorLifecycleState::WaitingForPolicy
        };
        if self.active_policy.is_some() {
            self.last_error = None;
        }
    }

    pub fn pause_generation(
        &mut self,
        shard: &RolloutShardSpec,
        reward_model: Option<&dyn RewardModelClient>,
        verifier: Option<&dyn VerifierClient>,
        parity_probe: Option<&dyn ParityProbeClient>,
        recovery_point: Option<&RolloutRecoveryPoint>,
        batch_policy: &BatchExecutionPolicy,
    ) -> Result<RolloutExecutionOutcome, RolloutError> {
        if !shard.engine_control.pause_generation_supported {
            return Err(RolloutError::UnsupportedEngineControl {
                actor_device_id: self.config.actor_device_id.clone(),
                operation: "pause_generation",
            });
        }
        self.authorize(
            SensitiveActionKind::InterruptRollout,
            Some(SecuredResourceKind::RolloutSession),
            Some(shard.rollout_session_id.clone()),
            None,
        )?;
        self.execute_shard(
            shard,
            reward_model,
            verifier,
            parity_probe,
            recovery_point,
            batch_policy,
            &ExecutionControl {
                max_batches: Some(1),
            },
        )
    }

    pub fn continue_generation(
        &mut self,
        shard: &RolloutShardSpec,
        reward_model: Option<&dyn RewardModelClient>,
        verifier: Option<&dyn VerifierClient>,
        parity_probe: Option<&dyn ParityProbeClient>,
        batch_policy: &BatchExecutionPolicy,
    ) -> Result<RolloutExecutionOutcome, RolloutError> {
        if !shard.engine_control.continue_generation_supported {
            return Err(RolloutError::UnsupportedEngineControl {
                actor_device_id: self.config.actor_device_id.clone(),
                operation: "continue_generation",
            });
        }
        let recovery_point = self
            .paused_recovery_points
            .get(&shard.rollout_shard_id)
            .cloned()
            .ok_or_else(|| RolloutError::MissingPausedContinuation {
                rollout_shard_id: shard.rollout_shard_id.clone(),
            })?;
        self.execute_shard(
            shard,
            reward_model,
            verifier,
            parity_probe,
            Some(&recovery_point),
            batch_policy,
            &ExecutionControl { max_batches: None },
        )
    }

    pub fn release_memory(
        &mut self,
        shard: &RolloutShardSpec,
        regions: &[RolloutMemoryRegion],
    ) -> Result<(), RolloutError> {
        if !shard.engine_control.release_memory_supported {
            return Err(RolloutError::UnsupportedEngineControl {
                actor_device_id: self.config.actor_device_id.clone(),
                operation: "release_memory",
            });
        }
        if shard.engine_control.requires_idle_for_release && !self.ready_for_idle_handoff() {
            return Err(RolloutError::EngineNotIdle {
                actor_device_id: self.config.actor_device_id.clone(),
                operation: "release_memory",
                lifecycle_state: self.lifecycle_state,
            });
        }
        self.authorize(
            SensitiveActionKind::InterruptRollout,
            Some(SecuredResourceKind::RolloutSession),
            Some(shard.rollout_session_id.clone()),
            None,
        )?;
        for region in regions {
            self.set_memory_region_resident(*region, false);
        }
        if let Some(state) = self
            .backend
            .release_memory(&self.backend_binding, regions)?
        {
            self.apply_backend_runtime_state(state);
        }
        Ok(())
    }

    pub fn resume_memory(
        &mut self,
        shard: &RolloutShardSpec,
        regions: &[RolloutMemoryRegion],
    ) -> Result<(), RolloutError> {
        if !shard.engine_control.resume_memory_supported {
            return Err(RolloutError::UnsupportedEngineControl {
                actor_device_id: self.config.actor_device_id.clone(),
                operation: "resume_memory",
            });
        }
        for region in regions {
            self.set_memory_region_resident(*region, true);
        }
        if let Some(state) = self.backend.resume_memory(&self.backend_binding, regions)? {
            self.apply_backend_runtime_state(state);
        }
        Ok(())
    }

    pub fn ready_for_idle_handoff(&self) -> bool {
        matches!(
            self.lifecycle_state,
            ActorLifecycleState::Ready | ActorLifecycleState::WaitingForPolicy
        )
    }

    pub fn rollout_engine_status(&self) -> RolloutEngineStatus {
        let determinism_mode = self
            .active_policy
            .as_ref()
            .map(|policy| policy.parity_policy.determinism_mode)
            .unwrap_or(shared::RolloutDeterminismMode::Deterministic);
        RolloutEngineStatus {
            engine_id: self.identity.actor_device_id.clone(),
            backend: self.backend.backend_name().to_string(),
            backend_version: self.backend.backend_version().to_string(),
            model_sync: self.model_sync_status.clone(),
            bound_tokenizer_id: Some(self.backend_binding.tokenizer_id.clone()),
            active_routing_artifact_id: self.active_routing_artifact_id.clone(),
            determinism_mode,
            paused_request_count: self.total_paused_requests,
            resumed_request_count: self.total_resumed_requests,
            active_batch_count: self.active_batch_count,
            pending_prompt_count: self.pending_prompt_count,
            draining: self.draining,
            memory_regions: self.memory_regions.values().cloned().collect(),
        }
    }

    pub fn refit_publications(&self) -> &[RolloutRefitStepPublication] {
        &self.refit_publications
    }

    pub fn security_audits(&self) -> &[SensitiveActionAuditEvent] {
        &self.security_audits
    }

    pub fn paused_recovery_point_count(&self) -> usize {
        self.paused_recovery_points.len()
    }

    fn capture_refit_snapshot(&self) -> RefitRollbackSnapshot {
        RefitRollbackSnapshot {
            lifecycle_state: self.lifecycle_state,
            model_sync_status: self.model_sync_status.clone(),
            paused_recovery_points: self.paused_recovery_points.clone(),
            memory_regions: self.memory_regions.clone(),
            total_paused_requests: self.total_paused_requests,
            total_resumed_requests: self.total_resumed_requests,
        }
    }

    pub fn apply_weight_refit(
        &mut self,
        shard: &RolloutShardSpec,
        request: &RolloutWeightRefitRequest,
        propagation_lag_ms: u64,
    ) -> Result<RolloutWeightRefitOutcome, RolloutError> {
        self.authorize(
            SensitiveActionKind::ApplyWeightRefit,
            Some(SecuredResourceKind::RolloutSession),
            Some(request.rollout_session_id.clone()),
            None,
        )?;
        let active_policy_sequence = self
            .active_policy
            .as_ref()
            .map(|policy| policy.policy_sequence)
            .ok_or_else(|| RolloutError::PolicyNotActivated {
                actor_device_id: self.config.actor_device_id.clone(),
                required_policy_sequence: request.policy_sequence,
            })?;
        if active_policy_sequence != request.policy_sequence {
            return Err(RolloutError::RefitPolicySequenceMismatch {
                actor_device_id: self.config.actor_device_id.clone(),
                active_policy_sequence,
                requested_policy_sequence: request.policy_sequence,
            });
        }
        if shard.engine_control.requires_idle_for_refit
            && !request.policy.abort_all_requests
            && !self.ready_for_idle_handoff()
        {
            return Err(RolloutError::EngineNotIdle {
                actor_device_id: self.config.actor_device_id.clone(),
                operation: "apply_weight_refit",
                lifecycle_state: self.lifecycle_state,
            });
        }
        if matches!(
            request.policy.method,
            RolloutWeightRefitMethod::FromDistributed
        ) && !matches!(
            request.source,
            RolloutWeightRefitSource::FromDistributed { .. }
        ) {
            return Err(RolloutError::UnsupportedEngineControl {
                actor_device_id: self.config.actor_device_id.clone(),
                operation: "distributed_refit_source_mismatch",
            });
        }
        let requested_backend = request.policy.update_group_backend.clone().ok_or_else(|| {
            RolloutError::RefitMissingUpdateBackend {
                actor_device_id: self.config.actor_device_id.clone(),
                method: request.policy.method,
            }
        })?;
        let expected_backend = self.backend.backend_name().to_string();
        if requested_backend != expected_backend {
            return Err(RolloutError::RefitBackendMismatch {
                actor_device_id: self.config.actor_device_id.clone(),
                expected_backend,
                requested_backend,
            });
        }
        if let RolloutWeightRefitSource::FromDistributed {
            update_group_id, ..
        } = &request.source
        {
            self.authorize(
                SensitiveActionKind::ApplyWeightRefit,
                Some(SecuredResourceKind::UpdateGroup),
                Some(update_group_id.clone()),
                None,
            )?;
        }

        self.model_sync_status = Some(ModelSyncStatus {
            source_kind: ModelSyncSourceKind::WeightRefit,
            publication_id: self
                .active_policy
                .as_ref()
                .map(|policy| policy.publication_id.clone()),
            refit_id: Some(request.refit_id.clone()),
            policy_sequence: request.policy_sequence,
            method: Some(request.policy.method),
            target_weight_version_label: Some(request.target_weight_version_label.clone()),
            active_weight_version_label: self
                .active_policy
                .as_ref()
                .and_then(|policy| policy.weight_version_label.clone()),
            phase: ModelSyncPhase::Applying,
            requested_at: request.requested_at.clone(),
            started_at: Some(now_rfc3339()),
            completed_at: None,
            propagation_lag_ms: Some(propagation_lag_ms),
            last_error: None,
        });
        let mut publications = Vec::new();
        let source_descriptor = refit_source_descriptor(&request.source);
        self.publish_refit_step(
            &mut publications,
            request,
            RolloutRefitStepKind::Requested,
            0,
            false,
            false,
            source_descriptor.clone(),
        );

        let aborted_requests = if request.policy.abort_all_requests {
            let count = self.paused_recovery_points.len() as u32;
            self.paused_recovery_points.clear();
            self.lifecycle_state = ActorLifecycleState::Ready;
            self.set_memory_region_resident(RolloutMemoryRegion::KvCache, false);
            self.set_memory_region_resident(RolloutMemoryRegion::Activations, false);
            self.publish_refit_step(
                &mut publications,
                request,
                RolloutRefitStepKind::RequestsAborted,
                count,
                false,
                false,
                source_descriptor.clone(),
            );
            count
        } else {
            0
        };

        let cache_invalidated = request.policy.flush_cache;
        if cache_invalidated {
            self.set_memory_region_resident(RolloutMemoryRegion::KvCache, false);
            self.set_memory_region_resident(RolloutMemoryRegion::Activations, false);
            self.set_memory_region_resident(RolloutMemoryRegion::RoutingCache, false);
            self.publish_refit_step(
                &mut publications,
                request,
                RolloutRefitStepKind::CacheInvalidated,
                aborted_requests,
                true,
                false,
                source_descriptor.clone(),
            );
        }

        let refresh = self.backend.refresh_weights(&self.backend_binding, request);
        self.set_memory_region_resident(RolloutMemoryRegion::Weights, true);
        self.set_memory_region_resident(
            RolloutMemoryRegion::RoutingCache,
            refresh.routing_cache_resident,
        );
        if let Some(active_policy) = self.active_policy.as_mut() {
            active_policy.weight_version_label = Some(refresh.refreshed_weight_label.clone());
        }
        self.publish_refit_step(
            &mut publications,
            request,
            RolloutRefitStepKind::WeightsLoaded,
            aborted_requests,
            cache_invalidated,
            false,
            source_descriptor.clone(),
        );

        if request.policy.recapture_execution_graph {
            self.set_memory_region_resident(RolloutMemoryRegion::Activations, true);
            self.publish_refit_step(
                &mut publications,
                request,
                RolloutRefitStepKind::ExecutionGraphRecaptured,
                aborted_requests,
                cache_invalidated,
                true,
                source_descriptor.clone(),
            );
        }

        if !request.policy.keep_paused {
            self.lifecycle_state = ActorLifecycleState::Ready;
        }
        if let Ok(Some(state)) = self.backend.inspect_runtime_state(&self.backend_binding) {
            self.apply_backend_runtime_state(state);
        }
        if let Some(model_sync) = self.model_sync_status.as_mut() {
            model_sync.phase = ModelSyncPhase::Active;
            model_sync.active_weight_version_label = Some(refresh.refreshed_weight_label.clone());
            model_sync.completed_at = Some(now_rfc3339());
        }
        self.publish_refit_step(
            &mut publications,
            request,
            RolloutRefitStepKind::Completed,
            aborted_requests,
            cache_invalidated,
            request.policy.recapture_execution_graph,
            source_descriptor,
        );
        self.refit_publications.extend(publications.clone());
        Ok(RolloutWeightRefitOutcome {
            refit_id: request.refit_id.clone(),
            rollout_session_id: request.rollout_session_id.clone(),
            actor_device_id: self.identity.actor_device_id.clone(),
            weight_version_label: request.target_weight_version_label.clone(),
            method: request.policy.method,
            requests_aborted: aborted_requests,
            cache_invalidated,
            recaptured_execution_graph: request.policy.recapture_execution_graph,
            refit_propagation_lag_ms: propagation_lag_ms,
            publications,
        })
    }

    fn rollback_weight_refit(
        &mut self,
        request: &RolloutWeightRefitRequest,
        snapshot: &RefitRollbackSnapshot,
        source_descriptor: Option<String>,
    ) -> RolloutWeightRefitOutcome {
        let mut publications = Vec::new();
        self.publish_refit_step(
            &mut publications,
            request,
            RolloutRefitStepKind::RollbackStarted,
            snapshot.paused_recovery_points.len() as u32,
            false,
            false,
            source_descriptor.clone(),
        );
        self.lifecycle_state = snapshot.lifecycle_state;
        self.paused_recovery_points = snapshot.paused_recovery_points.clone();
        self.memory_regions = snapshot.memory_regions.clone();
        self.total_paused_requests = snapshot.total_paused_requests;
        self.total_resumed_requests = snapshot.total_resumed_requests;
        self.model_sync_status = snapshot.model_sync_status.clone();
        if let Some(active_policy) = self.active_policy.as_mut() {
            active_policy.weight_version_label = snapshot
                .model_sync_status
                .as_ref()
                .and_then(|status| status.active_weight_version_label.clone());
        }
        self.publish_refit_step(
            &mut publications,
            request,
            RolloutRefitStepKind::RolledBack,
            snapshot.paused_recovery_points.len() as u32,
            false,
            false,
            source_descriptor,
        );
        self.refit_publications.extend(publications.clone());
        RolloutWeightRefitOutcome {
            refit_id: request.refit_id.clone(),
            rollout_session_id: request.rollout_session_id.clone(),
            actor_device_id: self.identity.actor_device_id.clone(),
            weight_version_label: snapshot
                .model_sync_status
                .as_ref()
                .and_then(|status| status.active_weight_version_label.clone())
                .clone()
                .unwrap_or_else(|| "none".to_string()),
            method: request.policy.method,
            requests_aborted: snapshot.paused_recovery_points.len() as u32,
            cache_invalidated: false,
            recaptured_execution_graph: false,
            refit_propagation_lag_ms: snapshot
                .model_sync_status
                .as_ref()
                .and_then(|status| status.propagation_lag_ms)
                .unwrap_or(0),
            publications,
        }
    }

    fn validate_execution(
        &mut self,
        shard: &RolloutShardSpec,
        recovery_point: Option<&RolloutRecoveryPoint>,
    ) -> Result<(), RolloutError> {
        self.authorize(SensitiveActionKind::ClaimRole, None, None, None)?;

        if shard.actor_device_id != self.config.actor_device_id {
            return Err(RolloutError::ActorDeviceMismatch {
                runtime_actor_device_id: self.config.actor_device_id.clone(),
                shard_actor_device_id: shard.actor_device_id.clone(),
            });
        }

        if self.config.actor_mode == ActorMode::EvaluationOnly
            && shard.actor_mode != ActorMode::EvaluationOnly
        {
            return Err(RolloutError::UnsupportedActorMode {
                actor_device_id: self.config.actor_device_id.clone(),
                actor_mode: self.config.actor_mode,
                shard_mode: shard.actor_mode,
            });
        }

        let active_policy =
            self.active_policy
                .as_ref()
                .ok_or_else(|| RolloutError::PolicyNotActivated {
                    actor_device_id: self.config.actor_device_id.clone(),
                    required_policy_sequence: shard.policy.policy_sequence,
                })?;

        if active_policy.policy_sequence < shard.policy.policy_sequence {
            return Err(RolloutError::StalePolicy {
                actor_device_id: self.config.actor_device_id.clone(),
                active_policy_sequence: active_policy.policy_sequence,
                required_policy_sequence: shard.policy.policy_sequence,
            });
        }

        if active_policy.policy_sequence > shard.policy.policy_sequence {
            return Err(RolloutError::VersionSkew {
                actor_device_id: self.config.actor_device_id.clone(),
                active_policy_sequence: active_policy.policy_sequence,
                shard_policy_sequence: shard.policy.policy_sequence,
            });
        }

        if let Some(recovery_point) = recovery_point {
            if recovery_point.policy_sequence != shard.policy.policy_sequence {
                return Err(RolloutError::PolicyMismatchOnRecovery {
                    rollout_shard_id: shard.rollout_shard_id.clone(),
                    recovery_policy_sequence: recovery_point.policy_sequence,
                    shard_policy_sequence: shard.policy.policy_sequence,
                });
            }
        }
        if let Some(routing_artifact_id) = shard.routing_provenance.routing_artifact_id.as_ref() {
            self.authorize(
                SensitiveActionKind::ReadArtifact,
                Some(SecuredResourceKind::RoutingProvenance),
                Some(routing_artifact_id.clone()),
                None,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_shard(
        &mut self,
        shard: &RolloutShardSpec,
        reward_model: Option<&dyn RewardModelClient>,
        verifier: Option<&dyn VerifierClient>,
        parity_probe: Option<&dyn ParityProbeClient>,
        recovery_point: Option<&RolloutRecoveryPoint>,
        batch_policy: &BatchExecutionPolicy,
        execution_control: &ExecutionControl,
    ) -> Result<RolloutExecutionOutcome, RolloutError> {
        self.validate_execution(shard, recovery_point)?;
        self.set_memory_region_resident(RolloutMemoryRegion::KvCache, true);
        self.set_memory_region_resident(RolloutMemoryRegion::Activations, true);
        self.set_memory_region_resident(
            RolloutMemoryRegion::RoutingCache,
            shard.routing_provenance.routing_artifact_id.is_some()
                || shard.routing_provenance.expert_count.is_some(),
        );
        self.active_routing_artifact_id = shard.routing_provenance.routing_artifact_id.clone();
        self.lifecycle_state = ActorLifecycleState::ExecutingRollout;

        let completed_ids: BTreeSet<String> = recovery_point
            .map(|point| point.completed_prompt_ids.iter().cloned().collect())
            .unwrap_or_default();
        let mut prompts: Vec<RolloutPrompt> = shard
            .prompts
            .iter()
            .filter(|prompt| !completed_ids.contains(&prompt.prompt_id))
            .cloned()
            .collect();

        let mut batch_count = 0_u32;
        let mut sample_count = recovery_point
            .map(|point| point.emitted_sample_count as u32)
            .unwrap_or(0);
        let mut token_count = 0_u64;
        let mut actor_compute_ms = 0_u64;
        let mut reward_latency_ms = 0_u64;
        let mut verifier_latency_ms = 0_u64;
        let mut parity_check_latency_ms = 0_u64;
        let mut slow_verifier_batches = 0_u32;
        let mut parity_drift_rejections = 0_u32;
        let mut max_observed_logprob_drift_micros = 0_u64;
        let mut route_instability_events = 0_u32;
        let mut samples = recovery_point
            .map(|point| point.completed_samples.clone())
            .unwrap_or_default();
        let mut completed_prompt_ids = recovery_point
            .map(|point| point.completed_prompt_ids.clone())
            .unwrap_or_default();
        let recycled_trajectories = recovery_point
            .map(|point| point.recycled_sample_count as u32)
            .unwrap_or(0);
        let mut recycled_trajectories = recycled_trajectories;
        let resumed_requests = u32::from(recovery_point.is_some());
        let mut parity_recycled_prompts = Vec::new();
        self.pending_prompt_count = prompts.len() as u32;
        self.draining = recovery_point.is_some();

        let max_batches = execution_control.max_batches.unwrap_or(usize::MAX);

        while !prompts.is_empty() && (batch_count as usize) < max_batches {
            let take =
                self.backend
                    .plan_batch_size(&self.backend_binding, shard, &prompts, batch_policy);
            let batch: Vec<RolloutPrompt> = prompts.drain(..take).collect();
            batch_count += 1;
            self.active_batch_count = 1;
            self.pending_prompt_count = prompts.len() as u32;

            let batch_tokens: u64 = batch
                .iter()
                .map(|prompt| u64::from(prompt.input_token_count + prompt.max_output_tokens))
                .sum();
            token_count += batch_tokens;
            let generated_batch =
                self.backend
                    .generate_batch(&self.backend_binding, shard, &batch)?;
            actor_compute_ms += self.config.fixed_overhead_ms_per_batch
                + generated_batch.actor_compute_ms.max(ceil_div(
                    batch_tokens * 1_000,
                    u64::from(self.config.tokens_per_second),
                ));
            let generated_by_prompt: BTreeMap<_, _> = generated_batch
                .prompts
                .into_iter()
                .map(|generated| (generated.prompt_id.clone(), generated))
                .collect();

            let reward_results = match reward_model {
                Some(reward_model) => {
                    let (results, latency_ms) = reward_model.score_batch(shard, &batch)?;
                    reward_latency_ms += latency_ms;
                    results
                }
                None if shard.reward_model_version_id.is_some() => {
                    let (results, latency_ms) =
                        self.backend
                            .score_reward_batch(&self.backend_binding, shard, &batch)?;
                    reward_latency_ms += latency_ms;
                    results
                        .into_iter()
                        .map(|result| RewardResult {
                            prompt_id: result.prompt_id,
                            score_micros: result.score_micros,
                        })
                        .collect()
                }
                None => Vec::new(),
            };
            let reward_by_prompt: BTreeMap<_, _> = reward_results
                .into_iter()
                .map(|result| (result.prompt_id.clone(), result))
                .collect();

            let verifier_results = match verifier {
                Some(verifier) => {
                    self.lifecycle_state = ActorLifecycleState::WaitingForVerifier;
                    let (results, latency_ms) = verifier.verify_batch(shard, &batch)?;
                    verifier_latency_ms += latency_ms;
                    if latency_ms >= batch_policy.slow_verifier_threshold_ms {
                        slow_verifier_batches += 1;
                    }
                    results
                }
                None if shard.verifier_model_version_id.is_some() => {
                    self.lifecycle_state = ActorLifecycleState::WaitingForVerifier;
                    let (results, latency_ms) =
                        self.backend
                            .verify_batch(&self.backend_binding, shard, &batch)?;
                    verifier_latency_ms += latency_ms;
                    if latency_ms >= batch_policy.slow_verifier_threshold_ms {
                        slow_verifier_batches += 1;
                    }
                    results
                        .into_iter()
                        .map(|result| VerifierResult {
                            prompt_id: result.prompt_id,
                            verdict: result.verdict,
                        })
                        .collect()
                }
                None => Vec::new(),
            };
            let verifier_by_prompt: BTreeMap<_, _> = verifier_results
                .into_iter()
                .map(|result| (result.prompt_id.clone(), result))
                .collect();
            if verifier.is_some() {
                self.lifecycle_state = ActorLifecycleState::ExecutingRollout;
            }
            if verifier.is_none() && shard.verifier_model_version_id.is_some() {
                self.lifecycle_state = ActorLifecycleState::ExecutingRollout;
            }

            let parity_measurements = if let Some(parity_probe) = parity_probe {
                let (measurements, latency_ms) = parity_probe.measure_batch(shard, &batch)?;
                parity_check_latency_ms += latency_ms;
                measurements
            } else {
                batch
                    .iter()
                    .map(|prompt| RolloutParityMeasurement {
                        prompt_id: prompt.prompt_id.clone(),
                        observed_logprob_drift_micros: 0,
                    })
                    .collect()
            };
            let parity_by_prompt: BTreeMap<_, _> = parity_measurements
                .into_iter()
                .map(|measurement| (measurement.prompt_id.clone(), measurement))
                .collect();

            for prompt in batch {
                let observed_logprob_drift_micros = parity_by_prompt
                    .get(&prompt.prompt_id)
                    .ok_or_else(|| RolloutError::MissingParityMeasurement {
                        rollout_shard_id: shard.rollout_shard_id.clone(),
                        prompt_id: prompt.prompt_id.clone(),
                    })?
                    .observed_logprob_drift_micros;
                max_observed_logprob_drift_micros =
                    max_observed_logprob_drift_micros.max(observed_logprob_drift_micros);
                if observed_logprob_drift_micros > shard.parity_policy.max_logprob_drift_micros {
                    match shard.parity_policy.mitigation {
                        shared::RolloutParityMitigation::Reject
                        | shared::RolloutParityMitigation::RequireDeterministicReplay => {
                            self.lifecycle_state = ActorLifecycleState::Ready;
                            self.set_memory_region_resident(RolloutMemoryRegion::KvCache, false);
                            self.set_memory_region_resident(
                                RolloutMemoryRegion::Activations,
                                false,
                            );
                            self.active_batch_count = 0;
                            self.pending_prompt_count = prompts.len() as u32;
                            self.draining = false;
                            return Err(RolloutError::ParityDriftExceeded {
                                actor_device_id: self.config.actor_device_id.clone(),
                                prompt_id: prompt.prompt_id.clone(),
                                observed_logprob_drift_micros,
                                max_logprob_drift_micros: shard
                                    .parity_policy
                                    .max_logprob_drift_micros,
                            });
                        }
                        shared::RolloutParityMitigation::TruncatedImportanceSampling
                        | shared::RolloutParityMitigation::MaskedImportanceSampling => {
                            parity_drift_rejections += 1;
                            if shard.long_tail.recycle_partial_rollouts {
                                recycled_trajectories += 1;
                                parity_recycled_prompts.push(prompt.prompt_id.clone());
                                continue;
                            }
                            self.lifecycle_state = ActorLifecycleState::Ready;
                            self.set_memory_region_resident(RolloutMemoryRegion::KvCache, false);
                            self.set_memory_region_resident(
                                RolloutMemoryRegion::Activations,
                                false,
                            );
                            self.active_batch_count = 0;
                            self.pending_prompt_count = prompts.len() as u32;
                            self.draining = false;
                            return Err(RolloutError::ParityDriftExceeded {
                                actor_device_id: self.config.actor_device_id.clone(),
                                prompt_id: prompt.prompt_id.clone(),
                                observed_logprob_drift_micros,
                                max_logprob_drift_micros: shard
                                    .parity_policy
                                    .max_logprob_drift_micros,
                            });
                        }
                    }
                }
                let reward = if !reward_by_prompt.is_empty() {
                    let result = reward_by_prompt
                        .get(&prompt.prompt_id)
                        .expect("reward result should exist for every prompt");
                    Some(RewardAttachment {
                        reward_model_version_id: shard.reward_model_version_id.clone().ok_or_else(
                            || RolloutError::MissingRewardVersion {
                                rollout_shard_id: shard.rollout_shard_id.clone(),
                            },
                        )?,
                        score_micros: result.score_micros,
                        latency_ms: reward_latency_ms,
                    })
                } else {
                    None
                };

                let verifier = if !verifier_by_prompt.is_empty() {
                    let result = verifier_by_prompt
                        .get(&prompt.prompt_id)
                        .expect("verifier result should exist for every prompt");
                    Some(VerifierAttachment {
                        verifier_model_version_id: shard
                            .verifier_model_version_id
                            .clone()
                            .ok_or_else(|| RolloutError::MissingVerifierVersion {
                                rollout_shard_id: shard.rollout_shard_id.clone(),
                            })?,
                        verdict: result.verdict.clone(),
                        latency_ms: verifier_latency_ms,
                    })
                } else {
                    None
                };

                let generated = generated_by_prompt
                    .get(&prompt.prompt_id)
                    .expect("generated result should exist for every prompt");
                route_instability_events += u32::from(generated.route_instability_event);

                samples.push(RolloutSampleTrace {
                    prompt_id: prompt.prompt_id.clone(),
                    prompt_text: prompt.prompt_text.clone(),
                    input_token_count: prompt.input_token_count,
                    completion_token_ids: generated.completion_token_ids.clone(),
                    output_token_count: generated.output_token_count,
                    total_token_count: prompt.input_token_count + generated.output_token_count,
                    completion_text: generated.completion_text.clone(),
                    actor_model_version_id: shard.policy.model_version_id.clone(),
                    policy_sequence: shard.policy.policy_sequence,
                    reference_model_version_id: shard.reference_model_version_id.clone(),
                    policy_logprob_micros: Some(generated.policy_logprob_micros),
                    reference_logprob_micros: generated.reference_logprob_micros,
                    reward,
                    verifier,
                    observed_logprob_drift_micros: Some(observed_logprob_drift_micros),
                });
                completed_prompt_ids.push(prompt.prompt_id);
                sample_count += 1;
            }
            self.active_batch_count = 0;
            self.pending_prompt_count = prompts.len() as u32;
            if let Ok(Some(state)) = self.backend.inspect_runtime_state(&self.backend_binding) {
                self.apply_backend_runtime_state(state);
            }
        }

        let wall_time_ms =
            actor_compute_ms + reward_latency_ms + verifier_latency_ms + parity_check_latency_ms;
        let telemetry = RolloutTelemetry {
            actor_device_id: self.config.actor_device_id.clone(),
            rollout_shard_id: shard.rollout_shard_id.clone(),
            batch_count,
            sample_count,
            token_count,
            actor_compute_ms,
            reward_latency_ms,
            verifier_latency_ms,
            wall_time_ms,
            samples_per_second_micros: rate_micros(u64::from(sample_count), wall_time_ms),
            tokens_per_second_micros: rate_micros(token_count, wall_time_ms),
            stale_policy_events: 0,
            version_skew_events: 0,
            slow_verifier_batches,
            parity_drift_rejections,
            paused_requests: u32::from(
                (batch_count as usize) >= max_batches && !prompts.is_empty(),
            ),
            resumed_requests,
            recycled_trajectories,
            route_instability_events,
            refit_propagation_lag_ms: 0,
            max_observed_logprob_drift_micros,
        };

        let mut pending_prompt_ids: Vec<String> = prompts
            .iter()
            .map(|prompt| prompt.prompt_id.clone())
            .collect();
        pending_prompt_ids.extend(parity_recycled_prompts);

        let recovery_point = RolloutRecoveryPoint {
            rollout_shard_id: shard.rollout_shard_id.clone(),
            policy_sequence: shard.policy.policy_sequence,
            completed_prompt_ids,
            pending_prompt_ids,
            completed_samples: samples.clone(),
            emitted_sample_count: u64::from(sample_count),
            paused_sample_count: prompts.len() as u64,
            recycled_sample_count: recycled_trajectories as u64,
            resume_token: if prompts.is_empty() {
                None
            } else {
                Some(format!(
                    "resume:{}:{}:{}",
                    shard.rollout_session_id, shard.rollout_shard_id, shard.policy.policy_sequence
                ))
            },
            updated_at: shard
                .policy
                .activated_at
                .clone()
                .unwrap_or_else(|| shard.policy.created_at.clone()),
        };

        if recovery_point.completed_prompt_ids.len() < shard.prompts.len() {
            self.lifecycle_state = ActorLifecycleState::Ready;
            self.set_memory_region_resident(RolloutMemoryRegion::KvCache, false);
            self.set_memory_region_resident(RolloutMemoryRegion::Activations, false);
            self.draining = true;
            let outcome = RolloutExecutionOutcome {
                disposition: ExecutionDisposition::InterruptedForRecovery,
                replay_trace: None,
                trace_envelope: None,
                recovery_point,
                telemetry,
                security_audits: self.security_audits.clone(),
            };
            self.record_execution_outcome(shard, &outcome);
            return Ok(outcome);
        }

        self.lifecycle_state = ActorLifecycleState::EmittingTrace;
        let trace_envelope = build_trace_envelope(
            &self.config.actor_device_id,
            self.backend.backend_name(),
            self.backend.backend_version(),
            shard,
            samples,
            token_count,
            sample_count,
        );
        self.authorize(
            SensitiveActionKind::WriteArtifact,
            Some(SecuredResourceKind::ReplayTrace),
            Some(trace_envelope.replay_trace_id.clone()),
            None,
        )?;
        let replay_trace = build_replay_trace(&trace_envelope);
        self.lifecycle_state = ActorLifecycleState::Ready;
        self.set_memory_region_resident(RolloutMemoryRegion::KvCache, false);
        self.set_memory_region_resident(RolloutMemoryRegion::Activations, false);
        self.active_batch_count = 0;
        self.pending_prompt_count = 0;
        self.draining = false;
        if let Ok(Some(state)) = self.backend.inspect_runtime_state(&self.backend_binding) {
            self.apply_backend_runtime_state(state);
        }

        let outcome = RolloutExecutionOutcome {
            disposition: ExecutionDisposition::Completed,
            replay_trace: Some(replay_trace),
            trace_envelope: Some(trace_envelope),
            recovery_point,
            telemetry,
            security_audits: self.security_audits.clone(),
        };
        self.record_execution_outcome(shard, &outcome);
        Ok(outcome)
    }

    fn record_execution_outcome(
        &mut self,
        shard: &RolloutShardSpec,
        outcome: &RolloutExecutionOutcome,
    ) {
        self.active_batch_count = 0;
        self.total_paused_requests = self
            .total_paused_requests
            .saturating_add(outcome.telemetry.paused_requests);
        self.total_resumed_requests = self
            .total_resumed_requests
            .saturating_add(outcome.telemetry.resumed_requests);
        match outcome.disposition {
            ExecutionDisposition::InterruptedForRecovery => {
                self.paused_recovery_points.insert(
                    shard.rollout_shard_id.clone(),
                    outcome.recovery_point.clone(),
                );
            }
            ExecutionDisposition::Completed => {
                self.paused_recovery_points.remove(&shard.rollout_shard_id);
            }
        }
        self.pending_prompt_count = self
            .paused_recovery_points
            .values()
            .map(|point| point.pending_prompt_ids.len() as u32)
            .sum();
        self.draining = self.pending_prompt_count > 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_refit_step(
        &mut self,
        publications: &mut Vec<RolloutRefitStepPublication>,
        request: &RolloutWeightRefitRequest,
        step_kind: RolloutRefitStepKind,
        requests_aborted: u32,
        cache_invalidated: bool,
        recaptured_execution_graph: bool,
        source_descriptor: Option<String>,
    ) {
        publications.push(RolloutRefitStepPublication {
            refit_id: request.refit_id.clone(),
            rollout_session_id: request.rollout_session_id.clone(),
            actor_device_id: self.identity.actor_device_id.clone(),
            policy_sequence: request.policy_sequence,
            method: request.policy.method,
            step_kind,
            weight_version_label: request.target_weight_version_label.clone(),
            requests_aborted,
            cache_invalidated,
            recaptured_execution_graph,
            source_descriptor,
            emitted_at: now_rfc3339(),
        });
    }

    fn set_memory_region_resident(&mut self, region: RolloutMemoryRegion, resident: bool) {
        if let Some(status) = self.memory_regions.get_mut(&region) {
            status.resident = resident;
        }
    }

    fn apply_backend_runtime_state(&mut self, state: BackendRuntimeState) {
        self.lifecycle_state = state.lifecycle_state;
        self.active_batch_count = state.active_batch_count;
        self.pending_prompt_count = state.pending_prompt_count;
        self.draining = state.draining;
        if let Some(active_weight_version_label) = state.active_weight_version_label {
            if let Some(active_policy) = self.active_policy.as_mut() {
                active_policy.weight_version_label = Some(active_weight_version_label);
            }
            if let Some(model_sync) = self.model_sync_status.as_mut() {
                model_sync.active_weight_version_label = self
                    .active_policy
                    .as_ref()
                    .and_then(|policy| policy.weight_version_label.clone());
            }
        }
        self.active_routing_artifact_id = state.active_routing_artifact_id;
        self.memory_regions = state
            .memory_regions
            .into_iter()
            .map(|status| (status.region, status))
            .collect();
    }

    fn authorize(
        &mut self,
        action: SensitiveActionKind,
        resource_kind: Option<SecuredResourceKind>,
        resource_id: Option<String>,
        target_device_id: Option<String>,
    ) -> Result<(), RolloutError> {
        let request = AuthorizationRequest {
            request_id: format!(
                "{}-{:?}-{}",
                self.identity.actor_device_id,
                action,
                resource_id
                    .clone()
                    .or_else(|| target_device_id.clone())
                    .unwrap_or_else(|| "runtime".to_string())
            ),
            network_id: self.identity.network_id.clone(),
            principal_device_id: Some(self.identity.actor_device_id.clone()),
            principal_user_id: None,
            action,
            role: Some(self.identity.role),
            workload_kind: Some(self.identity.workload_kind),
            resource_kind,
            resource_id,
            target_device_id,
        };
        let decision = authorize_runtime_request(&self.security.snapshot, &request);
        self.security_audits.push(SensitiveActionAuditEvent {
            audit_id: format!("audit-{}", request.request_id),
            network_id: request.network_id.clone(),
            action,
            status: decision.status,
            principal_device_id: request.principal_device_id.clone(),
            principal_user_id: None,
            role: request.role,
            workload_kind: request.workload_kind,
            resource_kind: request.resource_kind,
            resource_id: request.resource_id.clone(),
            target_device_id: request.target_device_id.clone(),
            policy_ids: decision.policy_ids.clone(),
            occurred_at: now_rfc3339(),
            detail: decision
                .denied_reason
                .map(|reason| format!("{reason:?}"))
                .or_else(|| Some("allowed".to_string())),
        });
        match decision.status {
            AuthorizationStatus::Allowed => Ok(()),
            AuthorizationStatus::Denied => Err(RolloutError::SecurityDenied {
                action,
                reason: decision
                    .denied_reason
                    .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
            }),
        }
    }
}

pub struct DistributedRolloutCoordinator {
    actors: BTreeMap<String, ActorRuntime>,
}

impl DistributedRolloutCoordinator {
    pub fn new(actors: Vec<ActorRuntime>) -> Self {
        let actors = actors
            .into_iter()
            .map(|actor| (actor.config.actor_device_id.clone(), actor))
            .collect();
        Self { actors }
    }

    pub fn activate_policy_all(&mut self, publication: PolicyPublication) {
        for actor in self.actors.values_mut() {
            actor.activate_policy(publication.clone());
        }
    }

    pub fn actor_rollout_engine_status(
        &self,
        actor_device_id: &str,
    ) -> Option<RolloutEngineStatus> {
        self.actors
            .get(actor_device_id)
            .map(ActorRuntime::rollout_engine_status)
    }

    pub fn actor_refit_publications(
        &self,
        actor_device_id: &str,
    ) -> Option<&[RolloutRefitStepPublication]> {
        self.actors
            .get(actor_device_id)
            .map(ActorRuntime::refit_publications)
    }

    pub fn actor_paused_recovery_point_count(&self, actor_device_id: &str) -> Option<usize> {
        self.actors
            .get(actor_device_id)
            .map(ActorRuntime::paused_recovery_point_count)
    }

    pub fn apply_weight_refit_all(
        &mut self,
        assignments: &[ActorAssignment<'_>],
        request: &RolloutWeightRefitRequest,
    ) -> Result<DistributedRolloutWeightRefitOutcome, RolloutError> {
        if matches!(
            request.policy.method,
            RolloutWeightRefitMethod::FromDistributed
        ) && assignments.len() < 2
        {
            return Err(RolloutError::DistributedRefitRequiresMultipleActors {
                refit_id: request.refit_id.clone(),
            });
        }

        let mut actor_outcomes: Vec<RolloutWeightRefitOutcome> = Vec::new();
        let mut publications = Vec::new();
        let mut total_requests_aborted = 0_u32;
        let mut max_refit_propagation_lag_ms = 0_u64;
        let mut snapshots = BTreeMap::<String, RefitRollbackSnapshot>::new();
        for (index, assignment) in assignments.iter().enumerate() {
            let actor = self
                .actors
                .get_mut(assignment.actor_device_id)
                .ok_or_else(|| RolloutError::UnknownActor {
                    actor_device_id: assignment.actor_device_id.to_string(),
                })?;
            snapshots.insert(
                assignment.actor_device_id.to_string(),
                actor.capture_refit_snapshot(),
            );
            let propagation_lag_ms = match &request.source {
                RolloutWeightRefitSource::FromDistributed {
                    participant_device_ids,
                    ..
                } => {
                    let fanout_width = participant_device_ids.len().max(assignments.len());
                    ((index + 1) as u64) * 5 + fanout_width as u64
                }
                RolloutWeightRefitSource::FromTensor { tensor_count, .. } => {
                    u64::from(*tensor_count).saturating_add(index as u64)
                }
                RolloutWeightRefitSource::FromDisk { .. } => 2 + index as u64,
            };
            let outcome =
                match actor.apply_weight_refit(assignment.shard, request, propagation_lag_ms) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        let source_descriptor = refit_source_descriptor(&request.source);
                        let mut rolled_back_actor_device_ids = Vec::new();
                        let mut rollback_outcomes = Vec::new();
                        for prior in &actor_outcomes {
                            if let (Some(actor), Some(snapshot)) = (
                                self.actors.get_mut(&prior.actor_device_id),
                                snapshots.get(&prior.actor_device_id),
                            ) {
                                let rollback = actor.rollback_weight_refit(
                                    request,
                                    snapshot,
                                    source_descriptor.clone(),
                                );
                                rolled_back_actor_device_ids.push(prior.actor_device_id.clone());
                                publications.extend(rollback.publications.clone());
                                rollback_outcomes.push(rollback);
                            }
                        }
                        actor_outcomes.extend(rollback_outcomes);
                        return Err(RolloutError::DistributedRefitFailed {
                            refit_id: request.refit_id.clone(),
                            failed_actor_device_id: assignment.actor_device_id.to_string(),
                            rolled_back_actor_device_ids,
                            reason: error.to_string(),
                        });
                    }
                };
            total_requests_aborted =
                total_requests_aborted.saturating_add(outcome.requests_aborted);
            max_refit_propagation_lag_ms =
                max_refit_propagation_lag_ms.max(outcome.refit_propagation_lag_ms);
            publications.extend(outcome.publications.clone());
            actor_outcomes.push(outcome);
        }

        Ok(DistributedRolloutWeightRefitOutcome {
            refit_id: request.refit_id.clone(),
            rollout_session_id: request.rollout_session_id.clone(),
            weight_version_label: request.target_weight_version_label.clone(),
            method: request.policy.method,
            actor_count: actor_outcomes.len() as u32,
            total_requests_aborted,
            max_refit_propagation_lag_ms,
            actor_outcomes,
            publications,
        })
    }

    pub fn execute_assignments(
        &mut self,
        assignments: &[ActorAssignment<'_>],
        reward_model: Option<&dyn RewardModelClient>,
        verifier: Option<&dyn VerifierClient>,
        parity_probe: Option<&dyn ParityProbeClient>,
        batch_policy: &BatchExecutionPolicy,
    ) -> Result<CoordinatorTelemetry, RolloutError> {
        let mut total_samples = 0_u64;
        let mut total_tokens = 0_u64;
        let mut total_batches = 0_u32;
        let mut total_wall_time_ms = 0_u64;
        let mut stale_policy_events = 0_u32;
        let mut version_skew_events = 0_u32;
        let mut per_actor = Vec::new();

        for assignment in assignments {
            let actor = self
                .actors
                .get_mut(assignment.actor_device_id)
                .ok_or_else(|| RolloutError::UnknownActor {
                    actor_device_id: assignment.actor_device_id.to_string(),
                })?;
            let outcome = actor.execute_shard(
                assignment.shard,
                reward_model,
                verifier,
                parity_probe,
                assignment.recovery_point,
                batch_policy,
                &ExecutionControl { max_batches: None },
            );
            let telemetry = match outcome {
                Ok(outcome) => outcome.telemetry,
                Err(RolloutError::StalePolicy {
                    actor_device_id, ..
                }) => {
                    stale_policy_events += 1;
                    skew_rollout_telemetry(
                        actor_device_id,
                        assignment.shard.rollout_shard_id.clone(),
                        1,
                        0,
                    )
                }
                Err(RolloutError::VersionSkew {
                    actor_device_id, ..
                }) => {
                    version_skew_events += 1;
                    skew_rollout_telemetry(
                        actor_device_id,
                        assignment.shard.rollout_shard_id.clone(),
                        0,
                        1,
                    )
                }
                Err(error) => return Err(error),
            };
            total_samples += u64::from(telemetry.sample_count);
            total_tokens += telemetry.token_count;
            total_batches += telemetry.batch_count;
            total_wall_time_ms += telemetry.wall_time_ms;
            per_actor.push(telemetry);
        }

        Ok(CoordinatorTelemetry {
            actor_count: self.actors.len() as u32,
            shard_count: assignments.len() as u32,
            total_samples,
            total_tokens,
            total_batches,
            total_wall_time_ms,
            aggregate_samples_per_second_micros: rate_micros(total_samples, total_wall_time_ms),
            aggregate_tokens_per_second_micros: rate_micros(total_tokens, total_wall_time_ms),
            stale_policy_events,
            version_skew_events,
            per_actor,
        })
    }

    pub fn resume_assignment_with_failover(
        &mut self,
        assignment: FailoverAssignment<'_>,
        reward_model: Option<&dyn RewardModelClient>,
        verifier: Option<&dyn VerifierClient>,
        parity_probe: Option<&dyn ParityProbeClient>,
        batch_policy: &BatchExecutionPolicy,
    ) -> Result<RolloutExecutionOutcome, RolloutError> {
        match assignment.decision.role {
            RoleKind::Actor | RoleKind::Verifier => {}
            other => return Err(RolloutError::UnsupportedFailoverRole { role: other }),
        }

        let target_actor_device_id = assignment
            .decision
            .resume
            .next_state_owner_device_id
            .as_deref()
            .or_else(|| {
                assignment
                    .decision
                    .target_participant_device_ids
                    .first()
                    .map(String::as_str)
            })
            .ok_or(RolloutError::MissingReplacementActor {
                role: assignment.decision.role,
            })?;

        let actor = self.actors.get_mut(target_actor_device_id).ok_or_else(|| {
            RolloutError::UnknownActor {
                actor_device_id: target_actor_device_id.to_string(),
            }
        })?;
        if let Some(source_device_id) = assignment
            .decision
            .transfer_source_device_id
            .clone()
            .or_else(|| assignment.decision.recovery.lost_device_id.clone())
        {
            actor.authorize(
                SensitiveActionKind::ConnectPeer,
                None,
                None,
                Some(source_device_id),
            )?;
        }
        actor.recover();

        let mut resumed_shard = assignment.shard.clone();
        resumed_shard.actor_device_id = target_actor_device_id.to_string();

        match (assignment.decision.role, assignment.decision.resume.mode) {
            (RoleKind::Actor, ResumeMode::RequiresPartialReplay)
            | (RoleKind::Actor, ResumeMode::Immediate)
            | (RoleKind::Verifier, ResumeMode::Immediate)
            | (RoleKind::Verifier, ResumeMode::RequiresPartialReplay) => actor.execute_shard(
                &resumed_shard,
                reward_model,
                verifier,
                parity_probe,
                Some(assignment.recovery_point),
                batch_policy,
                &ExecutionControl { max_batches: None },
            ),
            (_, other) => Err(RolloutError::UnsupportedResumeMode {
                role: assignment.decision.role,
                resume_mode: other,
            }),
        }
    }
}

pub struct ActorAssignment<'a> {
    pub actor_device_id: &'a str,
    pub shard: &'a RolloutShardSpec,
    pub recovery_point: Option<&'a RolloutRecoveryPoint>,
}

#[derive(Debug, Clone)]
pub struct FailoverAssignment<'a> {
    pub shard: &'a RolloutShardSpec,
    pub recovery_point: &'a RolloutRecoveryPoint,
    pub decision: &'a FailoverDecision,
}

fn build_trace_envelope(
    actor_device_id: &str,
    rollout_backend: &str,
    rollout_backend_version: &str,
    shard: &RolloutShardSpec,
    samples: Vec<RolloutSampleTrace>,
    token_count: u64,
    sample_count: u32,
) -> RolloutTraceEnvelope {
    let replay_trace_id = format!(
        "trace-{}-{}-{}",
        shard.rollout_session_id, shard.rollout_shard_id, shard.policy.policy_sequence
    );
    RolloutTraceEnvelope {
        replay_trace_id,
        rollout_shard_id: shard.rollout_shard_id.clone(),
        job_id: shard.job_id.clone(),
        rollout_session_id: shard.rollout_session_id.clone(),
        actor_device_id: actor_device_id.to_string(),
        actor_mode: shard.actor_mode,
        actor_model_version_id: shard.policy.model_version_id.clone(),
        policy_sequence: shard.policy.policy_sequence,
        reference_model_version_id: shard.reference_model_version_id.clone(),
        reward_model_version_id: shard.reward_model_version_id.clone(),
        verifier_model_version_id: shard.verifier_model_version_id.clone(),
        rollout_engine_id: actor_device_id.to_string(),
        rollout_backend: rollout_backend.to_string(),
        rollout_backend_version: rollout_backend_version.to_string(),
        precision_recipe: shard.parity_policy.precision_recipe.clone(),
        determinism_mode: shard.parity_policy.determinism_mode,
        max_logprob_drift_micros: shard.parity_policy.max_logprob_drift_micros,
        parity_mitigation: shard.parity_policy.mitigation,
        routing_provenance: shard.routing_provenance.clone(),
        sample_count: u64::from(sample_count),
        token_count,
        started_at: shard.policy.created_at.clone(),
        completed_at: shard
            .policy
            .activated_at
            .clone()
            .unwrap_or_else(|| shard.policy.created_at.clone()),
        samples,
    }
}

fn build_replay_trace(trace: &RolloutTraceEnvelope) -> ReplayTrace {
    let content_hash = content_hash(trace);
    ReplayTrace {
        replay_trace_id: trace.replay_trace_id.clone(),
        job_id: trace.job_id.clone(),
        rollout_session_id: trace.rollout_session_id.clone(),
        actor_model_version_id: trace.actor_model_version_id.clone(),
        reference_model_version_id: trace.reference_model_version_id.clone(),
        reward_model_version_id: trace.reward_model_version_id.clone(),
        verifier_model_version_id: trace.verifier_model_version_id.clone(),
        rollout_engine_id: trace.rollout_engine_id.clone(),
        rollout_backend: trace.rollout_backend.clone(),
        rollout_backend_version: trace.rollout_backend_version.clone(),
        precision_recipe: trace.precision_recipe.clone(),
        determinism_mode: trace.determinism_mode,
        max_logprob_drift_micros: trace.max_logprob_drift_micros,
        parity_mitigation: trace.parity_mitigation,
        routing_provenance: trace.routing_provenance.clone(),
        sample_count: trace.sample_count,
        token_count: trace.token_count,
        storage_uri: format!(
            "replay://{}/{}",
            trace.rollout_session_id, trace.rollout_shard_id
        ),
        content_hash,
        created_at: trace.completed_at.clone(),
    }
}

fn content_hash(trace: &RolloutTraceEnvelope) -> String {
    let mut hasher = DefaultHasher::new();
    trace.replay_trace_id.hash(&mut hasher);
    trace.rollout_shard_id.hash(&mut hasher);
    trace.job_id.hash(&mut hasher);
    trace.rollout_session_id.hash(&mut hasher);
    trace.actor_device_id.hash(&mut hasher);
    trace.actor_model_version_id.hash(&mut hasher);
    trace.policy_sequence.hash(&mut hasher);
    for sample in &trace.samples {
        sample.prompt_id.hash(&mut hasher);
        sample.prompt_text.hash(&mut hasher);
        sample.total_token_count.hash(&mut hasher);
        sample.completion_token_ids.hash(&mut hasher);
        sample.completion_text.hash(&mut hasher);
    }
    format!("{:016x}", hasher.finish())
}

fn refit_source_descriptor(source: &RolloutWeightRefitSource) -> Option<String> {
    match source {
        RolloutWeightRefitSource::FromDisk { storage_uri, .. } => Some(storage_uri.clone()),
        RolloutWeightRefitSource::FromTensor {
            tensor_bundle_id, ..
        } => Some(tensor_bundle_id.clone()),
        RolloutWeightRefitSource::FromDistributed {
            update_group_id, ..
        } => Some(update_group_id.clone()),
    }
}

fn ceil_div(numerator: u64, denominator: u64) -> u64 {
    if denominator == 0 {
        return 0;
    }
    numerator.div_ceil(denominator)
}

fn default_memory_regions() -> BTreeMap<RolloutMemoryRegion, RolloutEngineMemoryRegionStatus> {
    [
        RolloutMemoryRegion::KvCache,
        RolloutMemoryRegion::Weights,
        RolloutMemoryRegion::Activations,
        RolloutMemoryRegion::RoutingCache,
    ]
    .into_iter()
    .map(|region| {
        (
            region,
            RolloutEngineMemoryRegionStatus {
                region,
                resident: false,
                bytes_reserved: None,
            },
        )
    })
    .collect()
}

fn skew_rollout_telemetry(
    actor_device_id: String,
    rollout_shard_id: String,
    stale_policy_events: u32,
    version_skew_events: u32,
) -> RolloutTelemetry {
    RolloutTelemetry {
        actor_device_id,
        rollout_shard_id,
        batch_count: 0,
        sample_count: 0,
        token_count: 0,
        actor_compute_ms: 0,
        reward_latency_ms: 0,
        verifier_latency_ms: 0,
        wall_time_ms: 0,
        samples_per_second_micros: 0,
        tokens_per_second_micros: 0,
        stale_policy_events,
        version_skew_events,
        slow_verifier_batches: 0,
        parity_drift_rejections: 0,
        paused_requests: 0,
        resumed_requests: 0,
        recycled_trajectories: 0,
        route_instability_events: 0,
        refit_propagation_lag_ms: 0,
        max_observed_logprob_drift_micros: 0,
    }
}

fn rate_micros(units: u64, elapsed_ms: u64) -> u64 {
    if elapsed_ms == 0 {
        return 0;
    }
    units.saturating_mul(1_000_000) / elapsed_ms
}

fn now_rfc3339() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
}
