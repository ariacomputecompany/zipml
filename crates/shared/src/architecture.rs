use serde::{Deserialize, Serialize};

use crate::runtime::{RoleKind, RuntimeMode, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeFamily {
    Rollout,
    Sft,
    Preference,
    Rl,
    SyncTrain,
    AsyncTrain,
}

impl RuntimeFamily {
    pub fn for_workload(workload_kind: WorkloadKind) -> Self {
        match workload_kind {
            WorkloadKind::RlRollout | WorkloadKind::Evaluation => Self::Rollout,
            WorkloadKind::Sft | WorkloadKind::AdapterSft | WorkloadKind::RewardModel => Self::Sft,
            WorkloadKind::Dpo
            | WorkloadKind::Orpo
            | WorkloadKind::Kto
            | WorkloadKind::OnlineDpo => Self::Preference,
            WorkloadKind::RlLearn => Self::Rl,
            WorkloadKind::SyncTrain => Self::SyncTrain,
            WorkloadKind::AsyncTrain => Self::AsyncTrain,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeOwnershipMode {
    ZipmlOwnsLoop,
    EmbeddedTrainerBackend,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ExternalTrainerBackend {
    ZipmlNative,
    PytorchWorker,
    Trl,
    OpenRlhf,
    Unsloth,
    LlamaFactory,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RejectedArchitecture {
    InferenceShimInsideTrainingPath,
    SilentRuntimeFallback,
    MixedRuntimeFamiliesInOneJob,
    PrivateCrossServiceContractFork,
    DeprecatedCompatibilityShim,
    TrainerOwnsControlPlane,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum InterfaceReviewStage {
    SharedCrateAddedFirst,
    CrossServiceReview,
    ContractTestsUpdated,
    StorageMappingReviewed,
    VersioningPlanApproved,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeStateMachineKind {
    TrainingJob,
    RoleAssignment,
    CheckpointRecord,
    ReplayTrace,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum MachineState {
    Submitted,
    Admitted,
    Planned,
    Scheduled,
    Running,
    Checkpointing,
    Recovering,
    Published,
    Completed,
    Failed,
    Rejected,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StateTransition {
    pub from: MachineState,
    pub to: MachineState,
    pub trigger: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StateMachineDefinition {
    pub kind: RuntimeStateMachineKind,
    #[serde(default)]
    pub states: Vec<MachineState>,
    #[serde(default)]
    pub terminal_states: Vec<MachineState>,
    #[serde(default)]
    pub transitions: Vec<StateTransition>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkloadSupportPolicy {
    pub workload_kind: WorkloadKind,
    pub runtime_family: RuntimeFamily,
    #[serde(default)]
    pub supported_runtime_modes: Vec<RuntimeMode>,
    #[serde(default)]
    pub required_roles: Vec<RoleKind>,
    #[serde(default)]
    pub optional_roles: Vec<RoleKind>,
    pub ownership_mode: RuntimeOwnershipMode,
    #[serde(default)]
    pub allowed_trainer_backends: Vec<ExternalTrainerBackend>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerInteropPolicy {
    pub backend: ExternalTrainerBackend,
    #[serde(default)]
    pub supported_runtime_families: Vec<RuntimeFamily>,
    #[serde(default)]
    pub allowed_roles: Vec<RoleKind>,
    #[serde(default)]
    pub required_boundaries: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InterfaceReviewPolicy {
    #[serde(default)]
    pub required_stages: Vec<InterfaceReviewStage>,
    #[serde(default)]
    pub remove_not_deprecate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArchitectureViolation {
    pub code: String,
    pub message: String,
}

pub fn canonical_workload_support_matrix() -> Vec<WorkloadSupportPolicy> {
    vec![
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::RlRollout,
            runtime_family: RuntimeFamily::Rollout,
            supported_runtime_modes: vec![RuntimeMode::ThroughputFirst, RuntimeMode::ResilientEdge],
            required_roles: vec![RoleKind::Actor],
            optional_roles: vec![
                RoleKind::ReferenceModel,
                RoleKind::RewardModel,
                RoleKind::Verifier,
                RoleKind::Environment,
                RoleKind::Aggregator,
            ],
            ownership_mode: RuntimeOwnershipMode::ZipmlOwnsLoop,
            allowed_trainer_backends: vec![ExternalTrainerBackend::ZipmlNative],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::Evaluation,
            runtime_family: RuntimeFamily::Rollout,
            supported_runtime_modes: vec![RuntimeMode::FitFirst, RuntimeMode::ThroughputFirst],
            required_roles: vec![RoleKind::Actor],
            optional_roles: vec![RoleKind::Verifier, RoleKind::Aggregator],
            ownership_mode: RuntimeOwnershipMode::ZipmlOwnsLoop,
            allowed_trainer_backends: vec![ExternalTrainerBackend::ZipmlNative],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::Sft,
            runtime_family: RuntimeFamily::Sft,
            supported_runtime_modes: vec![
                RuntimeMode::FitFirst,
                RuntimeMode::ThroughputFirst,
                RuntimeMode::ResilientEdge,
            ],
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            optional_roles: vec![RoleKind::DatasetCache],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::Trl,
                ExternalTrainerBackend::Unsloth,
                ExternalTrainerBackend::LlamaFactory,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::AdapterSft,
            runtime_family: RuntimeFamily::Sft,
            supported_runtime_modes: vec![
                RuntimeMode::FitFirst,
                RuntimeMode::ThroughputFirst,
                RuntimeMode::ResilientEdge,
            ],
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            optional_roles: vec![RoleKind::DatasetCache],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::Trl,
                ExternalTrainerBackend::Unsloth,
                ExternalTrainerBackend::LlamaFactory,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::RewardModel,
            runtime_family: RuntimeFamily::Sft,
            supported_runtime_modes: vec![RuntimeMode::FitFirst, RuntimeMode::ThroughputFirst],
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            optional_roles: vec![RoleKind::DatasetCache],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::Trl,
                ExternalTrainerBackend::LlamaFactory,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::Dpo,
            runtime_family: RuntimeFamily::Preference,
            supported_runtime_modes: vec![RuntimeMode::FitFirst, RuntimeMode::ThroughputFirst],
            required_roles: vec![
                RoleKind::Learner,
                RoleKind::ReferenceModel,
                RoleKind::CheckpointStore,
            ],
            optional_roles: vec![RoleKind::DatasetCache],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::Trl,
                ExternalTrainerBackend::OpenRlhf,
                ExternalTrainerBackend::LlamaFactory,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::Orpo,
            runtime_family: RuntimeFamily::Preference,
            supported_runtime_modes: vec![RuntimeMode::FitFirst, RuntimeMode::ThroughputFirst],
            required_roles: vec![
                RoleKind::Learner,
                RoleKind::ReferenceModel,
                RoleKind::CheckpointStore,
            ],
            optional_roles: vec![RoleKind::DatasetCache],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::Trl,
                ExternalTrainerBackend::OpenRlhf,
                ExternalTrainerBackend::LlamaFactory,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::Kto,
            runtime_family: RuntimeFamily::Preference,
            supported_runtime_modes: vec![RuntimeMode::FitFirst, RuntimeMode::ThroughputFirst],
            required_roles: vec![
                RoleKind::Learner,
                RoleKind::ReferenceModel,
                RoleKind::CheckpointStore,
            ],
            optional_roles: vec![RoleKind::DatasetCache],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::Trl,
                ExternalTrainerBackend::OpenRlhf,
                ExternalTrainerBackend::LlamaFactory,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::OnlineDpo,
            runtime_family: RuntimeFamily::Preference,
            supported_runtime_modes: vec![RuntimeMode::ThroughputFirst, RuntimeMode::ResilientEdge],
            required_roles: vec![
                RoleKind::Learner,
                RoleKind::Actor,
                RoleKind::ReferenceModel,
                RoleKind::CheckpointStore,
            ],
            optional_roles: vec![
                RoleKind::Verifier,
                RoleKind::RewardModel,
                RoleKind::Aggregator,
            ],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::Trl,
                ExternalTrainerBackend::OpenRlhf,
                ExternalTrainerBackend::LlamaFactory,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::RlLearn,
            runtime_family: RuntimeFamily::Rl,
            supported_runtime_modes: vec![RuntimeMode::ThroughputFirst, RuntimeMode::ResilientEdge],
            required_roles: vec![
                RoleKind::Learner,
                RoleKind::Actor,
                RoleKind::CheckpointStore,
            ],
            optional_roles: vec![
                RoleKind::ReferenceModel,
                RoleKind::RewardModel,
                RoleKind::Verifier,
                RoleKind::Aggregator,
            ],
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            allowed_trainer_backends: vec![
                ExternalTrainerBackend::ZipmlNative,
                ExternalTrainerBackend::PytorchWorker,
                ExternalTrainerBackend::OpenRlhf,
            ],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::SyncTrain,
            runtime_family: RuntimeFamily::SyncTrain,
            supported_runtime_modes: vec![RuntimeMode::SyncTrain],
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            optional_roles: vec![RoleKind::Aggregator],
            ownership_mode: RuntimeOwnershipMode::ZipmlOwnsLoop,
            allowed_trainer_backends: vec![ExternalTrainerBackend::ZipmlNative],
        },
        WorkloadSupportPolicy {
            workload_kind: WorkloadKind::AsyncTrain,
            runtime_family: RuntimeFamily::AsyncTrain,
            supported_runtime_modes: vec![RuntimeMode::AsyncTrain],
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            optional_roles: vec![RoleKind::Aggregator],
            ownership_mode: RuntimeOwnershipMode::ZipmlOwnsLoop,
            allowed_trainer_backends: vec![ExternalTrainerBackend::ZipmlNative],
        },
    ]
}

pub fn canonical_workload_support_policy(workload_kind: WorkloadKind) -> WorkloadSupportPolicy {
    canonical_workload_support_matrix()
        .into_iter()
        .find(|entry| entry.workload_kind == workload_kind)
        .expect("every workload kind must have a support policy")
}

pub fn canonical_trainer_interop_policies() -> Vec<TrainerInteropPolicy> {
    vec![
        TrainerInteropPolicy {
            backend: ExternalTrainerBackend::PytorchWorker,
            supported_runtime_families: vec![
                RuntimeFamily::Sft,
                RuntimeFamily::Preference,
                RuntimeFamily::Rl,
            ],
            allowed_roles: vec![RoleKind::Learner],
            required_boundaries: vec![
                "zipml owns worker supervision, placement, replay lineage, checkpoint lineage, and publication".to_string(),
                "PyTorch worker executes only the local learner loop over the rust-owned worker protocol and uv-managed runtime".to_string(),
            ],
        },
        TrainerInteropPolicy {
            backend: ExternalTrainerBackend::Trl,
            supported_runtime_families: vec![RuntimeFamily::Sft, RuntimeFamily::Preference],
            allowed_roles: vec![RoleKind::Learner],
            required_boundaries: vec![
                "zipml owns admission, planning, scheduling, checkpoint lineage, and publication"
                    .to_string(),
                "trainer owns only the local learner loop inside an assigned role".to_string(),
            ],
        },
        TrainerInteropPolicy {
            backend: ExternalTrainerBackend::OpenRlhf,
            supported_runtime_families: vec![RuntimeFamily::Preference, RuntimeFamily::Rl],
            allowed_roles: vec![RoleKind::Learner, RoleKind::Actor],
            required_boundaries: vec![
                "zipml remains the source of truth for role placement and replay provenance"
                    .to_string(),
                "OpenRLHF may run inside learner or actor roles but may not replace control-plane coordination"
                    .to_string(),
            ],
        },
        TrainerInteropPolicy {
            backend: ExternalTrainerBackend::Unsloth,
            supported_runtime_families: vec![RuntimeFamily::Sft],
            allowed_roles: vec![RoleKind::Learner],
            required_boundaries: vec![
                "Unsloth is adapter-first and local-loop only under zipml role assignment"
                    .to_string(),
                "checkpoint publication and recovery stay on zipml contracts".to_string(),
            ],
        },
        TrainerInteropPolicy {
            backend: ExternalTrainerBackend::LlamaFactory,
            supported_runtime_families: vec![RuntimeFamily::Sft, RuntimeFamily::Preference],
            allowed_roles: vec![RoleKind::Learner],
            required_boundaries: vec![
                "LLaMA-Factory may provide trainer ergonomics without becoming the distributed system boundary"
                    .to_string(),
                "zipml retains shared wire contracts, durable state, and version publication"
                    .to_string(),
            ],
        },
    ]
}

pub fn rejected_architectures() -> Vec<RejectedArchitecture> {
    vec![
        RejectedArchitecture::InferenceShimInsideTrainingPath,
        RejectedArchitecture::SilentRuntimeFallback,
        RejectedArchitecture::MixedRuntimeFamiliesInOneJob,
        RejectedArchitecture::PrivateCrossServiceContractFork,
        RejectedArchitecture::DeprecatedCompatibilityShim,
        RejectedArchitecture::TrainerOwnsControlPlane,
    ]
}

pub fn canonical_interface_review_policy() -> InterfaceReviewPolicy {
    InterfaceReviewPolicy {
        required_stages: vec![
            InterfaceReviewStage::SharedCrateAddedFirst,
            InterfaceReviewStage::CrossServiceReview,
            InterfaceReviewStage::ContractTestsUpdated,
            InterfaceReviewStage::StorageMappingReviewed,
            InterfaceReviewStage::VersioningPlanApproved,
        ],
        remove_not_deprecate: true,
    }
}

pub fn canonical_state_machines() -> Vec<StateMachineDefinition> {
    vec![
        StateMachineDefinition {
            kind: RuntimeStateMachineKind::TrainingJob,
            states: vec![
                MachineState::Submitted,
                MachineState::Admitted,
                MachineState::Planned,
                MachineState::Scheduled,
                MachineState::Running,
                MachineState::Checkpointing,
                MachineState::Recovering,
                MachineState::Completed,
                MachineState::Failed,
                MachineState::Rejected,
                MachineState::Cancelled,
            ],
            terminal_states: vec![
                MachineState::Completed,
                MachineState::Failed,
                MachineState::Rejected,
                MachineState::Cancelled,
            ],
            transitions: vec![
                StateTransition {
                    from: MachineState::Submitted,
                    to: MachineState::Admitted,
                    trigger: "admission accepted".to_string(),
                },
                StateTransition {
                    from: MachineState::Submitted,
                    to: MachineState::Rejected,
                    trigger: "admission rejected".to_string(),
                },
                StateTransition {
                    from: MachineState::Admitted,
                    to: MachineState::Planned,
                    trigger: "planner emitted execution plan".to_string(),
                },
                StateTransition {
                    from: MachineState::Planned,
                    to: MachineState::Scheduled,
                    trigger: "scheduler activated first assignments".to_string(),
                },
                StateTransition {
                    from: MachineState::Scheduled,
                    to: MachineState::Running,
                    trigger: "first role acknowledged work lease".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Checkpointing,
                    trigger: "checkpoint boundary reached".to_string(),
                },
                StateTransition {
                    from: MachineState::Checkpointing,
                    to: MachineState::Running,
                    trigger: "checkpoint published".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Recovering,
                    trigger: "worker loss or restart".to_string(),
                },
                StateTransition {
                    from: MachineState::Recovering,
                    to: MachineState::Running,
                    trigger: "resume plan activated".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Completed,
                    trigger: "target steps or samples reached".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Failed,
                    trigger: "recovery exhausted".to_string(),
                },
            ],
        },
        StateMachineDefinition {
            kind: RuntimeStateMachineKind::RoleAssignment,
            states: vec![
                MachineState::Planned,
                MachineState::Scheduled,
                MachineState::Running,
                MachineState::Checkpointing,
                MachineState::Recovering,
                MachineState::Completed,
                MachineState::Failed,
                MachineState::Cancelled,
            ],
            terminal_states: vec![
                MachineState::Completed,
                MachineState::Failed,
                MachineState::Cancelled,
            ],
            transitions: vec![
                StateTransition {
                    from: MachineState::Planned,
                    to: MachineState::Scheduled,
                    trigger: "assignment queued".to_string(),
                },
                StateTransition {
                    from: MachineState::Scheduled,
                    to: MachineState::Running,
                    trigger: "worker claimed assignment".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Checkpointing,
                    trigger: "state handoff or checkpoint requested".to_string(),
                },
                StateTransition {
                    from: MachineState::Checkpointing,
                    to: MachineState::Running,
                    trigger: "state durable again".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Recovering,
                    trigger: "role became unavailable".to_string(),
                },
                StateTransition {
                    from: MachineState::Recovering,
                    to: MachineState::Scheduled,
                    trigger: "replacement queued".to_string(),
                },
            ],
        },
        StateMachineDefinition {
            kind: RuntimeStateMachineKind::CheckpointRecord,
            states: vec![
                MachineState::Submitted,
                MachineState::Checkpointing,
                MachineState::Published,
                MachineState::Failed,
            ],
            terminal_states: vec![MachineState::Published, MachineState::Failed],
            transitions: vec![
                StateTransition {
                    from: MachineState::Submitted,
                    to: MachineState::Checkpointing,
                    trigger: "checkpoint upload started".to_string(),
                },
                StateTransition {
                    from: MachineState::Checkpointing,
                    to: MachineState::Published,
                    trigger: "integrity verified and lineage committed".to_string(),
                },
                StateTransition {
                    from: MachineState::Checkpointing,
                    to: MachineState::Failed,
                    trigger: "upload or verification failed".to_string(),
                },
            ],
        },
        StateMachineDefinition {
            kind: RuntimeStateMachineKind::ReplayTrace,
            states: vec![
                MachineState::Submitted,
                MachineState::Running,
                MachineState::Published,
                MachineState::Failed,
            ],
            terminal_states: vec![MachineState::Published, MachineState::Failed],
            transitions: vec![
                StateTransition {
                    from: MachineState::Submitted,
                    to: MachineState::Running,
                    trigger: "trace writer opened".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Published,
                    trigger: "trace sealed with provenance".to_string(),
                },
                StateTransition {
                    from: MachineState::Running,
                    to: MachineState::Failed,
                    trigger: "trace capture lost integrity".to_string(),
                },
            ],
        },
    ]
}

pub fn validate_single_production_path(
    workload_kind: WorkloadKind,
    runtime_mode: RuntimeMode,
    ownership_mode: RuntimeOwnershipMode,
    trainer_backend: ExternalTrainerBackend,
) -> Result<(), ArchitectureViolation> {
    let policy = canonical_workload_support_policy(workload_kind);

    if !policy.supported_runtime_modes.contains(&runtime_mode) {
        return Err(ArchitectureViolation {
            code: "unsupported_runtime_mode".to_string(),
            message: format!(
                "{workload_kind:?} only supports runtime modes {:?}, got {:?}",
                policy.supported_runtime_modes, runtime_mode
            ),
        });
    }

    if policy.ownership_mode != ownership_mode {
        return Err(ArchitectureViolation {
            code: "ownership_mode_mismatch".to_string(),
            message: format!(
                "{workload_kind:?} requires ownership mode {:?}, got {:?}",
                policy.ownership_mode, ownership_mode
            ),
        });
    }

    if !policy.allowed_trainer_backends.contains(&trainer_backend) {
        return Err(ArchitectureViolation {
            code: "unsupported_trainer_backend".to_string(),
            message: format!(
                "{trainer_backend:?} is not allowed for {:?}",
                policy.runtime_family
            ),
        });
    }

    Ok(())
}
