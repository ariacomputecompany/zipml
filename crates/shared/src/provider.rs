use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProviderKind {
    Cpu,
    Mps,
    Cuda,
    Rocm,
}

impl ExecutionProviderKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Mps => "mps",
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
        }
    }
}

impl FromStr for ExecutionProviderKind {
    type Err = ();

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "mps" => Ok(Self::Mps),
            "cuda" => Ok(Self::Cuda),
            "rocm" => Ok(Self::Rocm),
            _ => Err(()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderCompatibilityClass {
    CpuPortable,
    MpsFastPath,
    CudaFastPath,
    RocmFastPath,
    HeterogeneousPortable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryModel {
    SystemRam,
    DiscreteVram,
    UnifiedMemory,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProviderImplementationMaturity {
    #[default]
    VerifiedFastPath,
}

/// This preserves Mesh's runtime capability style while extending it for
/// zipml's post-training and learner-centric roles.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct VerifiedRuntimeCapabilities {
    pub fast_path_serving: bool,
    pub decode_microbatch: bool,
    pub paged_kv: bool,
    pub checkpoint_handoff: bool,
    pub device_sampling: bool,
    pub rollout_inference: bool,
    pub reward_model_serving: bool,
    pub adapter_sft: bool,
    pub full_finetune: bool,
    pub preference_optimization: bool,
    pub rl_training: bool,
    pub deterministic_inference: bool,
    pub distributed_weight_refit: bool,
    pub distributed_checkpoint_reshape: bool,
    pub routing_replay: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BackendContractDescriptor {
    pub provider: ExecutionProviderKind,
    pub compatibility_class: ProviderCompatibilityClass,
    pub optimization_profile: String,
    pub supports_decode_microbatch: bool,
    pub supports_paged_kv: bool,
    pub supports_checkpoint_handoff: bool,
    pub supports_device_sampling: bool,
    pub supports_rollout_inference: bool,
    pub supports_reward_model_serving: bool,
    pub supports_adapter_sft: bool,
    pub supports_full_finetune: bool,
    pub supports_preference_optimization: bool,
    pub supports_rl_training: bool,
    pub supports_deterministic_inference: bool,
    pub supports_distributed_weight_refit: bool,
    pub supports_distributed_checkpoint_reshape: bool,
    pub supports_routing_replay: bool,
    pub fast_path_eligible: bool,
    pub memory_model: MemoryModel,
    #[serde(default)]
    pub implementation_maturity: ProviderImplementationMaturity,
    #[serde(default)]
    pub verified_runtime: VerifiedRuntimeCapabilities,
    pub contract_hash: String,
}

impl BackendContractDescriptor {
    pub fn for_provider(provider: ExecutionProviderKind) -> Self {
        let compatibility_class = match provider {
            ExecutionProviderKind::Cpu => ProviderCompatibilityClass::CpuPortable,
            ExecutionProviderKind::Mps => ProviderCompatibilityClass::MpsFastPath,
            ExecutionProviderKind::Cuda => ProviderCompatibilityClass::CudaFastPath,
            ExecutionProviderKind::Rocm => ProviderCompatibilityClass::RocmFastPath,
        };
        let optimization_profile = match provider {
            ExecutionProviderKind::Cpu => "cpu_serial",
            ExecutionProviderKind::Mps => "mps_vectorized",
            ExecutionProviderKind::Cuda => "cuda_fused",
            ExecutionProviderKind::Rocm => "rocm_fused",
        }
        .to_string();
        let memory_model = match provider {
            ExecutionProviderKind::Cpu => MemoryModel::SystemRam,
            ExecutionProviderKind::Mps => MemoryModel::UnifiedMemory,
            ExecutionProviderKind::Cuda => MemoryModel::DiscreteVram,
            ExecutionProviderKind::Rocm => MemoryModel::DiscreteVram,
        };

        let mut descriptor = Self {
            provider,
            compatibility_class,
            optimization_profile,
            supports_decode_microbatch: true,
            supports_paged_kv: true,
            supports_checkpoint_handoff: true,
            supports_device_sampling: !matches!(provider, ExecutionProviderKind::Cpu),
            supports_rollout_inference: true,
            supports_reward_model_serving: true,
            supports_adapter_sft: true,
            supports_full_finetune: !matches!(provider, ExecutionProviderKind::Cpu),
            supports_preference_optimization: true,
            supports_rl_training: !matches!(provider, ExecutionProviderKind::Cpu),
            supports_deterministic_inference: !matches!(provider, ExecutionProviderKind::Cpu),
            supports_distributed_weight_refit: matches!(
                provider,
                ExecutionProviderKind::Cuda | ExecutionProviderKind::Rocm
            ),
            supports_distributed_checkpoint_reshape: !matches!(
                provider,
                ExecutionProviderKind::Cpu
            ),
            supports_routing_replay: !matches!(provider, ExecutionProviderKind::Cpu),
            fast_path_eligible: true,
            memory_model,
            implementation_maturity: ProviderImplementationMaturity::VerifiedFastPath,
            verified_runtime: VerifiedRuntimeCapabilities {
                fast_path_serving: true,
                decode_microbatch: true,
                paged_kv: true,
                checkpoint_handoff: true,
                device_sampling: !matches!(provider, ExecutionProviderKind::Cpu),
                rollout_inference: true,
                reward_model_serving: true,
                adapter_sft: true,
                full_finetune: !matches!(provider, ExecutionProviderKind::Cpu),
                preference_optimization: true,
                rl_training: !matches!(provider, ExecutionProviderKind::Cpu),
                deterministic_inference: !matches!(provider, ExecutionProviderKind::Cpu),
                distributed_weight_refit: matches!(
                    provider,
                    ExecutionProviderKind::Cuda | ExecutionProviderKind::Rocm
                ),
                distributed_checkpoint_reshape: !matches!(provider, ExecutionProviderKind::Cpu),
                routing_replay: !matches!(provider, ExecutionProviderKind::Cpu),
            },
            contract_hash: String::new(),
        };
        descriptor.contract_hash = descriptor.compute_contract_hash();
        descriptor
    }

    pub fn supports_post_training(&self) -> bool {
        self.supports_rollout_inference
            && self.supports_reward_model_serving
            && self.supports_adapter_sft
            && self.supports_preference_optimization
    }

    pub fn supports_learner_roles(&self) -> bool {
        self.supports_adapter_sft
            && self.supports_preference_optimization
            && self.supports_rl_training
    }

    pub fn validate_runtime_consistency(&self) -> Result<(), String> {
        if self.supports_rollout_inference && !self.verified_runtime.rollout_inference {
            return Err(format!(
                "provider {} advertises rollout inference without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_reward_model_serving && !self.verified_runtime.reward_model_serving {
            return Err(format!(
                "provider {} advertises reward model serving without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_adapter_sft && !self.verified_runtime.adapter_sft {
            return Err(format!(
                "provider {} advertises adapter SFT without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_full_finetune && !self.verified_runtime.full_finetune {
            return Err(format!(
                "provider {} advertises full finetune without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_preference_optimization && !self.verified_runtime.preference_optimization {
            return Err(format!(
                "provider {} advertises preference optimization without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_rl_training && !self.verified_runtime.rl_training {
            return Err(format!(
                "provider {} advertises RL training without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_deterministic_inference && !self.verified_runtime.deterministic_inference {
            return Err(format!(
                "provider {} advertises deterministic inference without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_distributed_weight_refit && !self.verified_runtime.distributed_weight_refit
        {
            return Err(format!(
                "provider {} advertises distributed weight refit without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_distributed_checkpoint_reshape
            && !self.verified_runtime.distributed_checkpoint_reshape
        {
            return Err(format!(
                "provider {} advertises distributed checkpoint reshape without runtime verification",
                self.provider.as_str()
            ));
        }
        if self.supports_routing_replay && !self.verified_runtime.routing_replay {
            return Err(format!(
                "provider {} advertises routing replay without runtime verification",
                self.provider.as_str()
            ));
        }
        Ok(())
    }

    fn compute_contract_hash(&self) -> String {
        let mut hasher = DefaultHasher::new();
        self.provider.hash(&mut hasher);
        self.compatibility_class.hash(&mut hasher);
        self.optimization_profile.hash(&mut hasher);
        self.supports_decode_microbatch.hash(&mut hasher);
        self.supports_paged_kv.hash(&mut hasher);
        self.supports_checkpoint_handoff.hash(&mut hasher);
        self.supports_device_sampling.hash(&mut hasher);
        self.supports_rollout_inference.hash(&mut hasher);
        self.supports_reward_model_serving.hash(&mut hasher);
        self.supports_adapter_sft.hash(&mut hasher);
        self.supports_full_finetune.hash(&mut hasher);
        self.supports_preference_optimization.hash(&mut hasher);
        self.supports_rl_training.hash(&mut hasher);
        self.supports_deterministic_inference.hash(&mut hasher);
        self.supports_distributed_weight_refit.hash(&mut hasher);
        self.supports_distributed_checkpoint_reshape
            .hash(&mut hasher);
        self.supports_routing_replay.hash(&mut hasher);
        self.fast_path_eligible.hash(&mut hasher);
        self.memory_model.hash(&mut hasher);
        self.implementation_maturity.hash(&mut hasher);
        self.verified_runtime.hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionProviderInfo {
    pub kind: ExecutionProviderKind,
    pub available: bool,
    pub reason: Option<String>,
    pub contract: BackendContractDescriptor,
}
