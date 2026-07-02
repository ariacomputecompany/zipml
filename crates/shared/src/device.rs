use serde::{Deserialize, Serialize};

use crate::provider::{
    BackendContractDescriptor, ExecutionProviderInfo, ExecutionProviderKind, MemoryModel,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tier {
    Tier0,
    Tier1,
    Tier2,
    Tier3,
    Tier4,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeviceCapabilities {
    pub tier: Tier,
    pub cpu_cores: usize,
    pub ram_mb: usize,
    pub gpu_present: bool,
    pub gpu_vram_mb: Option<usize>,
    pub os: String,
    pub arch: String,
    #[serde(default)]
    pub execution_providers: Vec<ExecutionProviderInfo>,
    pub default_execution_provider: ExecutionProviderKind,
    #[serde(default)]
    pub provider_contracts: Vec<BackendContractDescriptor>,
    pub default_provider_contract_hash: String,
    pub memory_model: MemoryModel,
}

impl DeviceCapabilities {
    pub fn default_backend_contract(&self) -> BackendContractDescriptor {
        self.provider_contracts
            .iter()
            .find(|contract| contract.contract_hash == self.default_provider_contract_hash)
            .cloned()
            .unwrap_or_else(|| {
                BackendContractDescriptor::for_provider(self.default_execution_provider)
            })
    }
}
