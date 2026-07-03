use serde::{Deserialize, Serialize};

use crate::device::DeviceCapabilities;
use crate::provider::{BackendContractDescriptor, ExecutionProviderKind, MemoryModel};
use crate::runtime::{RoleKind, WorkloadKind};

const BYTES_PER_MB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionMode {
    Fp32,
    Tf32,
    Bf16,
    Fp16,
    Int8,
    Nf4,
}

impl PrecisionMode {
    pub fn is_quantized(self) -> bool {
        matches!(self, Self::Int8 | Self::Nf4)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LocalRuntimeVariant {
    NativeActor,
    NativeLearner,
    TrainerBackend,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LowVramMode {
    Reject,
    RequireAdapter,
    RequireQuantizedAdapter,
    ExplicitHostOffload,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LowVramPolicy {
    pub mode: LowVramMode,
    pub max_provider_memory_utilization_bps: u16,
    pub max_host_offload_bytes: u64,
}

impl Default for LowVramPolicy {
    fn default() -> Self {
        Self {
            mode: LowVramMode::Reject,
            max_provider_memory_utilization_bps: 9_000,
            max_host_offload_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProviderWorkloadCapability {
    pub workload_kind: WorkloadKind,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
    pub default_precision: PrecisionMode,
    pub supports_low_vram_mode: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct ProviderMemoryBudget {
    pub weights_bytes: u64,
    pub activations_bytes: u64,
    pub optimizer_bytes: u64,
    pub rollout_buffer_bytes: u64,
    pub kv_cache_bytes: u64,
    pub checkpoint_staging_bytes: u64,
    pub runtime_reserve_bytes: u64,
}

impl ProviderMemoryBudget {
    pub fn provider_resident_bytes(&self) -> u64 {
        self.weights_bytes
            + self.activations_bytes
            + self.optimizer_bytes
            + self.rollout_buffer_bytes
            + self.kv_cache_bytes
    }

    pub fn total_required_bytes(&self) -> u64 {
        self.provider_resident_bytes() + self.checkpoint_staging_bytes + self.runtime_reserve_bytes
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProviderMemoryAccounting {
    pub memory_model: MemoryModel,
    pub available_provider_bytes: u64,
    pub provider_resident_bytes: u64,
    pub checkpoint_staging_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub total_required_bytes: u64,
    pub spillover_bytes: u64,
    pub headroom_bytes: i64,
    pub utilization_bps: u16,
    pub fits_without_spillover: bool,
    pub requires_low_vram_mode: bool,
}

impl ProviderMemoryAccounting {
    pub fn from_budget(
        memory_model: MemoryModel,
        available_provider_bytes: u64,
        budget: &ProviderMemoryBudget,
        low_vram_threshold_bps: u16,
    ) -> Self {
        let provider_resident_bytes = budget.provider_resident_bytes();
        let total_required_bytes = budget.total_required_bytes();
        let spillover_bytes = provider_resident_bytes.saturating_sub(available_provider_bytes);
        let headroom_bytes = available_provider_bytes as i64 - provider_resident_bytes as i64;
        let utilization_bps = if available_provider_bytes == 0 {
            10_000
        } else {
            ((provider_resident_bytes.saturating_mul(10_000)) / available_provider_bytes)
                .min(10_000) as u16
        };
        let fits_without_spillover = spillover_bytes == 0;
        let requires_low_vram_mode =
            spillover_bytes > 0 || utilization_bps > low_vram_threshold_bps;

        Self {
            memory_model,
            available_provider_bytes,
            provider_resident_bytes,
            checkpoint_staging_bytes: budget.checkpoint_staging_bytes,
            runtime_reserve_bytes: budget.runtime_reserve_bytes,
            total_required_bytes,
            spillover_bytes,
            headroom_bytes,
            utilization_bps,
            fits_without_spillover,
            requires_low_vram_mode,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProviderRejectionCode {
    ProviderUnavailable,
    ContractHashMismatch,
    RuntimeVerificationMissing,
    WorkloadUnsupported,
    RoleUnsupported,
    PrecisionUnsupported,
    InsufficientMemory,
    LowVramPolicyViolation,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProviderRejectionReason {
    pub code: ProviderRejectionCode,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LocalRuntimeBindingRequest {
    pub device_id: String,
    pub provider: ExecutionProviderKind,
    pub required_contract_hash: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub precision: PrecisionMode,
    #[serde(default)]
    pub low_vram_policy: LowVramPolicy,
    pub runtime_variant: LocalRuntimeVariant,
    pub memory_budget: ProviderMemoryBudget,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LocalRuntimeBinding {
    pub device_id: String,
    pub provider: ExecutionProviderKind,
    pub contract_hash: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub precision: PrecisionMode,
    pub runtime_variant: LocalRuntimeVariant,
    pub low_vram_policy: LowVramPolicy,
    pub memory_accounting: ProviderMemoryAccounting,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProviderRuntimeMetrics {
    pub device_id: String,
    pub provider: ExecutionProviderKind,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub precision: PrecisionMode,
    pub runtime_variant: LocalRuntimeVariant,
    pub available_provider_bytes: u64,
    pub required_provider_bytes: u64,
    pub spillover_bytes: u64,
    pub utilization_bps: u16,
    pub low_vram_mode_active: bool,
    #[serde(default)]
    pub rejection_codes: Vec<ProviderRejectionCode>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LocalRuntimeAdmission {
    pub admitted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding: Option<LocalRuntimeBinding>,
    #[serde(default)]
    pub rejection_reasons: Vec<ProviderRejectionReason>,
    pub metrics: ProviderRuntimeMetrics,
}

impl BackendContractDescriptor {
    pub fn capability_matrix(&self) -> Vec<ProviderWorkloadCapability> {
        vec![
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::Sft,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::Sft),
                default_precision: self.default_precision_for_workload(WorkloadKind::Sft),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::Sft),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::AdapterSft,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::AdapterSft),
                default_precision: self.default_precision_for_workload(WorkloadKind::AdapterSft),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::AdapterSft),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::Dpo,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::Dpo),
                default_precision: self.default_precision_for_workload(WorkloadKind::Dpo),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::Dpo),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::Orpo,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::Orpo),
                default_precision: self.default_precision_for_workload(WorkloadKind::Orpo),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::Orpo),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::Kto,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::Kto),
                default_precision: self.default_precision_for_workload(WorkloadKind::Kto),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::Kto),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::OnlineDpo,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::OnlineDpo),
                default_precision: self.default_precision_for_workload(WorkloadKind::OnlineDpo),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::OnlineDpo),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::RewardModel,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::RewardModel),
                default_precision: self.default_precision_for_workload(WorkloadKind::RewardModel),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::RewardModel),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::RlRollout,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::RlRollout),
                default_precision: self.default_precision_for_workload(WorkloadKind::RlRollout),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::RlRollout),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::RlLearn,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::RlLearn),
                default_precision: self.default_precision_for_workload(WorkloadKind::RlLearn),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::RlLearn),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::Evaluation,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::Evaluation),
                default_precision: self.default_precision_for_workload(WorkloadKind::Evaluation),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::Evaluation),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::SyncTrain,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::SyncTrain),
                default_precision: self.default_precision_for_workload(WorkloadKind::SyncTrain),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::SyncTrain),
            },
            ProviderWorkloadCapability {
                workload_kind: WorkloadKind::AsyncTrain,
                supported_roles: self.supported_roles_for_workload(WorkloadKind::AsyncTrain),
                default_precision: self.default_precision_for_workload(WorkloadKind::AsyncTrain),
                supports_low_vram_mode: self.supports_low_vram_workload(WorkloadKind::AsyncTrain),
            },
        ]
    }

    pub fn supports_workload(&self, workload_kind: WorkloadKind) -> bool {
        self.supported_roles_for_workload(workload_kind)
            .into_iter()
            .any(|role| !is_support_role(role))
    }

    pub fn supported_roles_for_workload(&self, workload_kind: WorkloadKind) -> Vec<RoleKind> {
        let support_roles = vec![
            RoleKind::Aggregator,
            RoleKind::CheckpointStore,
            RoleKind::DatasetCache,
        ];

        match workload_kind {
            WorkloadKind::Sft => {
                if self.supports_full_finetune {
                    let mut roles = support_roles;
                    roles.push(RoleKind::Learner);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::AdapterSft => {
                if self.supports_adapter_sft {
                    let mut roles = support_roles;
                    roles.push(RoleKind::Learner);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::Dpo | WorkloadKind::Orpo | WorkloadKind::Kto => {
                if self.supports_preference_optimization {
                    let mut roles = support_roles;
                    roles.extend([
                        RoleKind::Learner,
                        RoleKind::ReferenceModel,
                        RoleKind::RewardModel,
                    ]);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::OnlineDpo => {
                if self.supports_preference_optimization && self.supports_rollout_inference {
                    let mut roles = support_roles;
                    roles.extend([
                        RoleKind::Learner,
                        RoleKind::Actor,
                        RoleKind::ReferenceModel,
                        RoleKind::RewardModel,
                        RoleKind::Verifier,
                    ]);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::RewardModel => {
                if self.supports_reward_model_serving {
                    let mut roles = support_roles;
                    if self.supports_full_finetune {
                        roles.push(RoleKind::Learner);
                    }
                    roles.push(RoleKind::RewardModel);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::RlRollout => {
                if self.supports_rollout_inference {
                    let mut roles = support_roles;
                    roles.extend([
                        RoleKind::Actor,
                        RoleKind::ReferenceModel,
                        RoleKind::RewardModel,
                        RoleKind::Verifier,
                        RoleKind::Environment,
                    ]);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::RlLearn => {
                if self.supports_rl_training {
                    let mut roles = support_roles;
                    roles.extend([
                        RoleKind::Learner,
                        RoleKind::ReferenceModel,
                        RoleKind::RewardModel,
                    ]);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::Evaluation => {
                if self.supports_rollout_inference || self.supports_reward_model_serving {
                    let mut roles = support_roles;
                    roles.extend([
                        RoleKind::Actor,
                        RoleKind::ReferenceModel,
                        RoleKind::RewardModel,
                        RoleKind::Verifier,
                    ]);
                    roles
                } else {
                    support_roles
                }
            }
            WorkloadKind::SyncTrain | WorkloadKind::AsyncTrain => {
                if self.supports_full_finetune {
                    let mut roles = support_roles;
                    roles.push(RoleKind::Learner);
                    roles
                } else {
                    support_roles
                }
            }
        }
    }

    pub fn default_precision_for_workload(&self, workload_kind: WorkloadKind) -> PrecisionMode {
        match (self.provider, workload_kind) {
            (ExecutionProviderKind::Cpu, _) => PrecisionMode::Fp32,
            (ExecutionProviderKind::Mps, WorkloadKind::RlRollout | WorkloadKind::Evaluation) => {
                PrecisionMode::Fp16
            }
            (ExecutionProviderKind::Mps, _) => PrecisionMode::Bf16,
            (ExecutionProviderKind::Cuda, WorkloadKind::RlRollout | WorkloadKind::Evaluation) => {
                PrecisionMode::Fp16
            }
            (ExecutionProviderKind::Cuda, _) => PrecisionMode::Bf16,
            (ExecutionProviderKind::Rocm, WorkloadKind::RlRollout | WorkloadKind::Evaluation) => {
                PrecisionMode::Fp16
            }
            (ExecutionProviderKind::Rocm, _) => PrecisionMode::Bf16,
        }
    }

    pub fn precision_supported(
        &self,
        workload_kind: WorkloadKind,
        role: RoleKind,
        precision: PrecisionMode,
    ) -> bool {
        let role_is_serving = matches!(
            role,
            RoleKind::Actor | RoleKind::ReferenceModel | RoleKind::RewardModel | RoleKind::Verifier
        );

        match self.provider {
            ExecutionProviderKind::Cpu => {
                matches!(precision, PrecisionMode::Fp32 | PrecisionMode::Int8)
                    && !matches!(
                        workload_kind,
                        WorkloadKind::RlLearn | WorkloadKind::SyncTrain
                    )
            }
            ExecutionProviderKind::Mps => match precision {
                PrecisionMode::Fp32 | PrecisionMode::Fp16 | PrecisionMode::Bf16 => true,
                PrecisionMode::Int8 | PrecisionMode::Nf4 => {
                    !role_is_serving
                        || matches!(
                            workload_kind,
                            WorkloadKind::AdapterSft
                                | WorkloadKind::Dpo
                                | WorkloadKind::Orpo
                                | WorkloadKind::Kto
                        )
                }
                PrecisionMode::Tf32 => false,
            },
            ExecutionProviderKind::Cuda => match precision {
                PrecisionMode::Fp32
                | PrecisionMode::Tf32
                | PrecisionMode::Fp16
                | PrecisionMode::Bf16
                | PrecisionMode::Int8
                | PrecisionMode::Nf4 => true,
            },
            ExecutionProviderKind::Rocm => match precision {
                PrecisionMode::Fp32
                | PrecisionMode::Fp16
                | PrecisionMode::Bf16
                | PrecisionMode::Int8
                | PrecisionMode::Nf4 => true,
                PrecisionMode::Tf32 => false,
            },
        }
    }

    pub fn validate_role_for_workload(
        &self,
        workload_kind: WorkloadKind,
        role: RoleKind,
    ) -> Result<(), ProviderRejectionReason> {
        if !self.supports_workload(workload_kind) {
            return Err(ProviderRejectionReason {
                code: ProviderRejectionCode::WorkloadUnsupported,
                message: format!(
                    "provider {} does not support workload {:?}",
                    self.provider.as_str(),
                    workload_kind
                ),
            });
        }

        if self
            .supported_roles_for_workload(workload_kind)
            .into_iter()
            .any(|supported| supported == role)
        {
            Ok(())
        } else {
            Err(ProviderRejectionReason {
                code: ProviderRejectionCode::RoleUnsupported,
                message: format!(
                    "provider {} does not support role {:?} for workload {:?}",
                    self.provider.as_str(),
                    role,
                    workload_kind
                ),
            })
        }
    }

    fn supports_low_vram_workload(&self, workload_kind: WorkloadKind) -> bool {
        !matches!(
            workload_kind,
            WorkloadKind::RlRollout | WorkloadKind::RlLearn | WorkloadKind::SyncTrain
        )
    }
}

fn is_support_role(role: RoleKind) -> bool {
    matches!(
        role,
        RoleKind::Aggregator | RoleKind::CheckpointStore | RoleKind::DatasetCache
    )
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use crate::provider::ExecutionProviderInfo;
    use crate::runtime::RuntimeMode;
    use crate::Tier;

    fn sample_device_capabilities_for(provider: ExecutionProviderKind) -> DeviceCapabilities {
        let contract = BackendContractDescriptor::for_provider(provider);
        let (tier, cpu_cores, ram_mb, gpu_present, gpu_vram_mb, os, arch, memory_model) =
            match provider {
                ExecutionProviderKind::Cpu => (
                    Tier::Tier1,
                    16,
                    65536,
                    false,
                    None,
                    "linux".to_string(),
                    "x86_64".to_string(),
                    MemoryModel::SystemRam,
                ),
                ExecutionProviderKind::Mps => (
                    Tier::Tier3,
                    10,
                    32768,
                    true,
                    Some(24576),
                    "macos".to_string(),
                    "arm64".to_string(),
                    MemoryModel::UnifiedMemory,
                ),
                ExecutionProviderKind::Cuda => (
                    Tier::Tier4,
                    24,
                    131072,
                    true,
                    Some(49152),
                    "linux".to_string(),
                    "x86_64".to_string(),
                    MemoryModel::DiscreteVram,
                ),
                ExecutionProviderKind::Rocm => (
                    Tier::Tier4,
                    24,
                    131072,
                    true,
                    Some(65536),
                    "linux".to_string(),
                    "x86_64".to_string(),
                    MemoryModel::DiscreteVram,
                ),
            };

        DeviceCapabilities {
            tier,
            cpu_cores,
            ram_mb,
            gpu_present,
            gpu_vram_mb,
            os,
            arch,
            execution_providers: vec![ExecutionProviderInfo {
                kind: provider,
                available: true,
                reason: None,
                contract: contract.clone(),
            }],
            default_execution_provider: provider,
            provider_contracts: vec![contract.clone()],
            default_provider_contract_hash: contract.contract_hash,
            memory_model,
        }
    }

    fn unavailable_cuda_device_capabilities() -> DeviceCapabilities {
        let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);
        DeviceCapabilities {
            tier: Tier::Tier2,
            cpu_cores: 8,
            ram_mb: 32768,
            gpu_present: false,
            gpu_vram_mb: None,
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            execution_providers: vec![ExecutionProviderInfo {
                kind: ExecutionProviderKind::Cuda,
                available: false,
                reason: Some("cuda driver missing".to_string()),
                contract: contract.clone(),
            }],
            default_execution_provider: ExecutionProviderKind::Cuda,
            provider_contracts: vec![contract.clone()],
            default_provider_contract_hash: contract.contract_hash,
            memory_model: MemoryModel::SystemRam,
        }
    }

    #[test]
    fn capability_matrix_distinguishes_cpu_and_cuda_workloads() {
        let cpu = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cpu);
        let cuda = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);

        assert!(!cpu.supports_workload(WorkloadKind::RlLearn));
        assert!(cpu.supports_workload(WorkloadKind::AdapterSft));
        assert!(cuda.supports_workload(WorkloadKind::SyncTrain));
        assert!(cuda
            .supported_roles_for_workload(WorkloadKind::RlRollout)
            .contains(&RoleKind::Actor));
        assert_eq!(RuntimeMode::default(), RuntimeMode::ThroughputFirst);
    }

    #[test]
    fn rejects_contract_hash_mismatch() {
        let capabilities = sample_device_capabilities_for(ExecutionProviderKind::Mps);
        let request = LocalRuntimeBindingRequest {
            device_id: "device-mps-1".to_string(),
            provider: ExecutionProviderKind::Mps,
            required_contract_hash: "wrong-hash".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            precision: PrecisionMode::Bf16,
            low_vram_policy: LowVramPolicy::default(),
            runtime_variant: LocalRuntimeVariant::NativeLearner,
            memory_budget: ProviderMemoryBudget {
                weights_bytes: 8 * 1024 * 1024 * 1024,
                activations_bytes: 2 * 1024 * 1024 * 1024,
                optimizer_bytes: 2 * 1024 * 1024 * 1024,
                rollout_buffer_bytes: 0,
                kv_cache_bytes: 0,
                checkpoint_staging_bytes: 512 * 1024 * 1024,
                runtime_reserve_bytes: 512 * 1024 * 1024,
            },
        };

        let admission = capabilities.admit_local_runtime(&request);

        assert!(!admission.admitted);
        assert!(admission
            .rejection_reasons
            .iter()
            .any(|reason| reason.code == ProviderRejectionCode::ContractHashMismatch));
    }

    #[test]
    fn rejects_cpu_rl_learner() {
        let capabilities = sample_device_capabilities_for(ExecutionProviderKind::Cpu);
        let contract = capabilities.default_backend_contract();
        let request = LocalRuntimeBindingRequest {
            device_id: "device-cpu-1".to_string(),
            provider: ExecutionProviderKind::Cpu,
            required_contract_hash: contract.contract_hash.clone(),
            workload_kind: WorkloadKind::RlLearn,
            role: RoleKind::Learner,
            precision: PrecisionMode::Fp32,
            low_vram_policy: LowVramPolicy::default(),
            runtime_variant: LocalRuntimeVariant::TrainerBackend,
            memory_budget: ProviderMemoryBudget {
                weights_bytes: 4 * 1024 * 1024 * 1024,
                activations_bytes: 2 * 1024 * 1024 * 1024,
                optimizer_bytes: 4 * 1024 * 1024 * 1024,
                rollout_buffer_bytes: 0,
                kv_cache_bytes: 0,
                checkpoint_staging_bytes: 512 * 1024 * 1024,
                runtime_reserve_bytes: 512 * 1024 * 1024,
            },
        };

        let admission = capabilities.admit_local_runtime(&request);

        assert!(!admission.admitted);
        assert!(admission
            .rejection_reasons
            .iter()
            .any(|reason| reason.code == ProviderRejectionCode::WorkloadUnsupported));
    }

    #[test]
    fn accepts_quantized_low_vram_adapter_on_metal() {
        let capabilities = sample_device_capabilities_for(ExecutionProviderKind::Mps);
        let contract = capabilities.default_backend_contract();
        let request = LocalRuntimeBindingRequest {
            device_id: "device-mps-2".to_string(),
            provider: ExecutionProviderKind::Mps,
            required_contract_hash: contract.contract_hash.clone(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            precision: PrecisionMode::Nf4,
            low_vram_policy: LowVramPolicy {
                mode: LowVramMode::RequireQuantizedAdapter,
                max_provider_memory_utilization_bps: 7_500,
                max_host_offload_bytes: 0,
            },
            runtime_variant: LocalRuntimeVariant::TrainerBackend,
            memory_budget: ProviderMemoryBudget {
                weights_bytes: 18 * 1024 * 1024 * 1024,
                activations_bytes: 2 * 1024 * 1024 * 1024,
                optimizer_bytes: 1024 * 1024 * 1024,
                rollout_buffer_bytes: 0,
                kv_cache_bytes: 0,
                checkpoint_staging_bytes: 256 * 1024 * 1024,
                runtime_reserve_bytes: 512 * 1024 * 1024,
            },
        };

        let admission = capabilities.admit_local_runtime(&request);

        assert!(admission.admitted);
        assert!(admission.metrics.low_vram_mode_active);
        assert_eq!(admission.metrics.precision, PrecisionMode::Nf4);
    }

    #[test]
    fn rejects_unavailable_provider() {
        let capabilities = unavailable_cuda_device_capabilities();
        let contract = BackendContractDescriptor::for_provider(ExecutionProviderKind::Cuda);
        let request = LocalRuntimeBindingRequest {
            device_id: "device-linux-1".to_string(),
            provider: ExecutionProviderKind::Cuda,
            required_contract_hash: contract.contract_hash,
            workload_kind: WorkloadKind::Evaluation,
            role: RoleKind::Actor,
            precision: PrecisionMode::Fp16,
            low_vram_policy: LowVramPolicy::default(),
            runtime_variant: LocalRuntimeVariant::NativeActor,
            memory_budget: ProviderMemoryBudget {
                weights_bytes: 2 * 1024 * 1024 * 1024,
                activations_bytes: 512 * 1024 * 1024,
                optimizer_bytes: 0,
                rollout_buffer_bytes: 512 * 1024 * 1024,
                kv_cache_bytes: 1024 * 1024 * 1024,
                checkpoint_staging_bytes: 0,
                runtime_reserve_bytes: 256 * 1024 * 1024,
            },
        };

        let admission = capabilities.admit_local_runtime(&request);

        assert!(!admission.admitted);
        assert!(admission
            .rejection_reasons
            .iter()
            .any(|reason| reason.code == ProviderRejectionCode::ProviderUnavailable));
    }
}

impl DeviceCapabilities {
    pub fn execution_provider_info(
        &self,
        provider: ExecutionProviderKind,
    ) -> Option<&crate::provider::ExecutionProviderInfo> {
        self.execution_providers
            .iter()
            .find(|info| info.kind == provider)
    }

    pub fn available_memory_bytes_for_provider(
        &self,
        provider: ExecutionProviderKind,
    ) -> Option<u64> {
        let system_ram_bytes = self.ram_mb as u64 * BYTES_PER_MB;
        let gpu_vram_bytes = self.gpu_vram_mb.map(|value| value as u64 * BYTES_PER_MB);

        match provider {
            ExecutionProviderKind::Cpu => Some(system_ram_bytes),
            ExecutionProviderKind::Mps => Some(
                gpu_vram_bytes
                    .unwrap_or(system_ram_bytes)
                    .min(system_ram_bytes),
            ),
            ExecutionProviderKind::Cuda => gpu_vram_bytes,
            ExecutionProviderKind::Rocm => gpu_vram_bytes,
        }
    }

    pub fn admit_local_runtime(
        &self,
        request: &LocalRuntimeBindingRequest,
    ) -> LocalRuntimeAdmission {
        let mut rejection_reasons = Vec::new();

        let provider_info = self.execution_provider_info(request.provider);
        let provider_contract = provider_info.map(|info| info.contract.clone());

        if provider_info.is_none() {
            rejection_reasons.push(ProviderRejectionReason {
                code: ProviderRejectionCode::ProviderUnavailable,
                message: format!(
                    "device {} does not advertise provider {}",
                    request.device_id,
                    request.provider.as_str()
                ),
            });
        }

        if let Some(info) = provider_info {
            if !info.available {
                rejection_reasons.push(ProviderRejectionReason {
                    code: ProviderRejectionCode::ProviderUnavailable,
                    message: info.reason.clone().unwrap_or_else(|| {
                        format!(
                            "device {} marks provider {} unavailable",
                            request.device_id,
                            request.provider.as_str()
                        )
                    }),
                });
            }
        }

        let contract = provider_contract
            .unwrap_or_else(|| BackendContractDescriptor::for_provider(request.provider));

        if contract.contract_hash != request.required_contract_hash {
            rejection_reasons.push(ProviderRejectionReason {
                code: ProviderRejectionCode::ContractHashMismatch,
                message: format!(
                    "requested contract hash {} does not match device contract {} for provider {}",
                    request.required_contract_hash,
                    contract.contract_hash,
                    request.provider.as_str()
                ),
            });
        }

        if let Err(message) = contract.validate_runtime_consistency() {
            rejection_reasons.push(ProviderRejectionReason {
                code: ProviderRejectionCode::RuntimeVerificationMissing,
                message,
            });
        }

        if let Err(reason) =
            contract.validate_role_for_workload(request.workload_kind, request.role)
        {
            rejection_reasons.push(reason);
        }

        if !contract.precision_supported(request.workload_kind, request.role, request.precision) {
            rejection_reasons.push(ProviderRejectionReason {
                code: ProviderRejectionCode::PrecisionUnsupported,
                message: format!(
                    "provider {} does not support precision {:?} for {:?}/{:?}",
                    request.provider.as_str(),
                    request.precision,
                    request.workload_kind,
                    request.role
                ),
            });
        }

        let available_provider_bytes = self
            .available_memory_bytes_for_provider(request.provider)
            .unwrap_or_default();
        let memory_accounting = ProviderMemoryAccounting::from_budget(
            contract.memory_model,
            available_provider_bytes,
            &request.memory_budget,
            request.low_vram_policy.max_provider_memory_utilization_bps,
        );

        if memory_accounting.spillover_bytes > 0
            && !matches!(
                request.low_vram_policy.mode,
                LowVramMode::ExplicitHostOffload
            )
        {
            rejection_reasons.push(ProviderRejectionReason {
                code: ProviderRejectionCode::InsufficientMemory,
                message: format!(
                    "provider {} is short {} bytes of resident memory for {:?}/{:?}",
                    request.provider.as_str(),
                    memory_accounting.spillover_bytes,
                    request.workload_kind,
                    request.role
                ),
            });
        }

        if memory_accounting.requires_low_vram_mode {
            match request.low_vram_policy.mode {
                LowVramMode::Reject => rejection_reasons.push(ProviderRejectionReason {
                    code: ProviderRejectionCode::LowVramPolicyViolation,
                    message: format!(
                        "provider {} exceeded low-VRAM threshold at {} bps utilization",
                        request.provider.as_str(),
                        memory_accounting.utilization_bps
                    ),
                }),
                LowVramMode::RequireAdapter => {
                    if !matches!(
                        request.workload_kind,
                        WorkloadKind::AdapterSft
                            | WorkloadKind::Dpo
                            | WorkloadKind::Orpo
                            | WorkloadKind::Kto
                            | WorkloadKind::OnlineDpo
                    ) {
                        rejection_reasons.push(ProviderRejectionReason {
                            code: ProviderRejectionCode::LowVramPolicyViolation,
                            message: format!(
                                "low-VRAM adapter mode only permits adapter-oriented workloads, got {:?}",
                                request.workload_kind
                            ),
                        });
                    }
                }
                LowVramMode::RequireQuantizedAdapter => {
                    if !matches!(
                        request.workload_kind,
                        WorkloadKind::AdapterSft
                            | WorkloadKind::Dpo
                            | WorkloadKind::Orpo
                            | WorkloadKind::Kto
                            | WorkloadKind::OnlineDpo
                    ) || !request.precision.is_quantized()
                    {
                        rejection_reasons.push(ProviderRejectionReason {
                            code: ProviderRejectionCode::LowVramPolicyViolation,
                            message: format!(
                                "quantized low-VRAM mode requires adapter-oriented workload and quantized precision, got {:?} with {:?}",
                                request.workload_kind,
                                request.precision
                            ),
                        });
                    }
                }
                LowVramMode::ExplicitHostOffload => {
                    let host_budget = (self.ram_mb as u64 * BYTES_PER_MB) / 2;
                    if request.provider == ExecutionProviderKind::Cpu
                        || request.low_vram_policy.max_host_offload_bytes
                            < memory_accounting.spillover_bytes
                        || host_budget < memory_accounting.spillover_bytes
                        || matches!(request.role, RoleKind::Actor)
                        || matches!(request.workload_kind, WorkloadKind::SyncTrain)
                    {
                        rejection_reasons.push(ProviderRejectionReason {
                            code: ProviderRejectionCode::LowVramPolicyViolation,
                            message: format!(
                                "explicit host offload is not valid for provider {}, role {:?}, workload {:?}, or spillover {} bytes",
                                request.provider.as_str(),
                                request.role,
                                request.workload_kind,
                                memory_accounting.spillover_bytes
                            ),
                        });
                    }
                }
            }
        }

        let metrics = ProviderRuntimeMetrics {
            device_id: request.device_id.clone(),
            provider: request.provider,
            workload_kind: request.workload_kind,
            role: request.role,
            precision: request.precision,
            runtime_variant: request.runtime_variant,
            available_provider_bytes,
            required_provider_bytes: memory_accounting.provider_resident_bytes,
            spillover_bytes: memory_accounting.spillover_bytes,
            utilization_bps: memory_accounting.utilization_bps,
            low_vram_mode_active: memory_accounting.requires_low_vram_mode,
            rejection_codes: rejection_reasons.iter().map(|reason| reason.code).collect(),
        };

        if rejection_reasons.is_empty() {
            LocalRuntimeAdmission {
                admitted: true,
                binding: Some(LocalRuntimeBinding {
                    device_id: request.device_id.clone(),
                    provider: request.provider,
                    contract_hash: contract.contract_hash,
                    workload_kind: request.workload_kind,
                    role: request.role,
                    precision: request.precision,
                    runtime_variant: request.runtime_variant,
                    low_vram_policy: request.low_vram_policy.clone(),
                    memory_accounting,
                }),
                rejection_reasons,
                metrics,
            }
        } else {
            LocalRuntimeAdmission {
                admitted: false,
                binding: None,
                rejection_reasons,
                metrics,
            }
        }
    }
}
