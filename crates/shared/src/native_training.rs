use serde::{Deserialize, Serialize};

use crate::architecture::ArchitectureViolation;
use crate::runtime::WorkloadKind;
use crate::RuntimeFamily;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum NativeCheckpointSemantics {
    DatasetCursorResume,
    PreferenceWindowResume,
    ReplayAwareResume,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum NativePublicationSemantics {
    ExportArtifact,
    MetricsAndEvaluation,
    PolicyPublication,
    RolloutWeightRefit,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum NativeTrainerHandoffKind {
    ResumeCheckpoint,
    ArtifactPromotion,
    PolicyActivation,
    WeightRefit,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum NativeTrainerPayload {
    CheckpointRecord,
    PersistedCheckpointRecord,
    CheckpointPublication,
    ParallelismLayout,
    RestoreCompatibility,
    BackendStateReference,
    DatasetCursor,
    PreferenceVersionBinding,
    ReplayTraceIds,
    PolicyPublication,
    WeightVersionLabel,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeTrainerSurfaceContract {
    pub runtime_family: RuntimeFamily,
    #[serde(default)]
    pub workload_kinds: Vec<WorkloadKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_semantics: Option<NativeCheckpointSemantics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publication_semantics: Option<NativePublicationSemantics>,
    pub checkpoint_publication_required: bool,
    pub restore_layout_compatibility_required: bool,
    #[serde(default)]
    pub resume_payloads: Vec<NativeTrainerPayload>,
    #[serde(default)]
    pub activation_sources: Vec<RuntimeFamily>,
    #[serde(default)]
    pub downstream_consumers: Vec<RuntimeFamily>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeTrainerHandoffContract {
    pub producer_family: RuntimeFamily,
    pub consumer_family: RuntimeFamily,
    pub handoff_kind: NativeTrainerHandoffKind,
    #[serde(default)]
    pub allowed_workloads: Vec<WorkloadKind>,
    #[serde(default)]
    pub required_payloads: Vec<NativeTrainerPayload>,
    pub checkpoint_publication_required: bool,
    pub restore_layout_compatibility_required: bool,
    pub note: String,
}

pub fn canonical_native_trainer_surface_matrix() -> Vec<NativeTrainerSurfaceContract> {
    vec![
        NativeTrainerSurfaceContract {
            runtime_family: RuntimeFamily::Sft,
            workload_kinds: vec![
                WorkloadKind::Sft,
                WorkloadKind::AdapterSft,
                WorkloadKind::RewardModel,
            ],
            checkpoint_semantics: Some(NativeCheckpointSemantics::DatasetCursorResume),
            publication_semantics: Some(NativePublicationSemantics::ExportArtifact),
            checkpoint_publication_required: true,
            restore_layout_compatibility_required: true,
            resume_payloads: vec![
                NativeTrainerPayload::CheckpointRecord,
                NativeTrainerPayload::CheckpointPublication,
                NativeTrainerPayload::ParallelismLayout,
                NativeTrainerPayload::RestoreCompatibility,
                NativeTrainerPayload::BackendStateReference,
                NativeTrainerPayload::DatasetCursor,
            ],
            activation_sources: Vec::new(),
            downstream_consumers: vec![RuntimeFamily::Rollout],
        },
        NativeTrainerSurfaceContract {
            runtime_family: RuntimeFamily::Preference,
            workload_kinds: vec![
                WorkloadKind::Dpo,
                WorkloadKind::Orpo,
                WorkloadKind::Kto,
                WorkloadKind::OnlineDpo,
            ],
            checkpoint_semantics: Some(NativeCheckpointSemantics::PreferenceWindowResume),
            publication_semantics: Some(NativePublicationSemantics::MetricsAndEvaluation),
            checkpoint_publication_required: false,
            restore_layout_compatibility_required: true,
            resume_payloads: vec![
                NativeTrainerPayload::CheckpointRecord,
                NativeTrainerPayload::ParallelismLayout,
                NativeTrainerPayload::RestoreCompatibility,
                NativeTrainerPayload::BackendStateReference,
                NativeTrainerPayload::PreferenceVersionBinding,
            ],
            activation_sources: Vec::new(),
            downstream_consumers: vec![RuntimeFamily::Rollout],
        },
        NativeTrainerSurfaceContract {
            runtime_family: RuntimeFamily::Rl,
            workload_kinds: vec![WorkloadKind::RlLearn],
            checkpoint_semantics: Some(NativeCheckpointSemantics::ReplayAwareResume),
            publication_semantics: Some(NativePublicationSemantics::PolicyPublication),
            checkpoint_publication_required: true,
            restore_layout_compatibility_required: true,
            resume_payloads: vec![
                NativeTrainerPayload::PersistedCheckpointRecord,
                NativeTrainerPayload::CheckpointPublication,
                NativeTrainerPayload::ParallelismLayout,
                NativeTrainerPayload::RestoreCompatibility,
                NativeTrainerPayload::BackendStateReference,
                NativeTrainerPayload::ReplayTraceIds,
                NativeTrainerPayload::PolicyPublication,
            ],
            activation_sources: Vec::new(),
            downstream_consumers: vec![RuntimeFamily::Rollout],
        },
        NativeTrainerSurfaceContract {
            runtime_family: RuntimeFamily::Rollout,
            workload_kinds: vec![WorkloadKind::RlRollout, WorkloadKind::Evaluation],
            checkpoint_semantics: None,
            publication_semantics: Some(NativePublicationSemantics::RolloutWeightRefit),
            checkpoint_publication_required: false,
            restore_layout_compatibility_required: false,
            resume_payloads: Vec::new(),
            activation_sources: vec![
                RuntimeFamily::Sft,
                RuntimeFamily::Preference,
                RuntimeFamily::Rl,
            ],
            downstream_consumers: Vec::new(),
        },
    ]
}

pub fn canonical_native_trainer_handoffs() -> Vec<NativeTrainerHandoffContract> {
    vec![
        NativeTrainerHandoffContract {
            producer_family: RuntimeFamily::Sft,
            consumer_family: RuntimeFamily::Sft,
            handoff_kind: NativeTrainerHandoffKind::ResumeCheckpoint,
            allowed_workloads: vec![
                WorkloadKind::Sft,
                WorkloadKind::AdapterSft,
                WorkloadKind::RewardModel,
            ],
            required_payloads: vec![
                NativeTrainerPayload::CheckpointRecord,
                NativeTrainerPayload::CheckpointPublication,
                NativeTrainerPayload::ParallelismLayout,
                NativeTrainerPayload::RestoreCompatibility,
                NativeTrainerPayload::BackendStateReference,
                NativeTrainerPayload::DatasetCursor,
            ],
            checkpoint_publication_required: true,
            restore_layout_compatibility_required: true,
            note: "SFT restarts must resume from a durable learner checkpoint before any export publication is promoted.".to_string(),
        },
        NativeTrainerHandoffContract {
            producer_family: RuntimeFamily::Preference,
            consumer_family: RuntimeFamily::Preference,
            handoff_kind: NativeTrainerHandoffKind::ResumeCheckpoint,
            allowed_workloads: vec![
                WorkloadKind::Dpo,
                WorkloadKind::Orpo,
                WorkloadKind::Kto,
                WorkloadKind::OnlineDpo,
            ],
            required_payloads: vec![
                NativeTrainerPayload::CheckpointRecord,
                NativeTrainerPayload::ParallelismLayout,
                NativeTrainerPayload::RestoreCompatibility,
                NativeTrainerPayload::BackendStateReference,
                NativeTrainerPayload::PreferenceVersionBinding,
            ],
            checkpoint_publication_required: false,
            restore_layout_compatibility_required: true,
            note: "Preference resume is window- and binding-stable; it must not silently slide across policy/reference versions.".to_string(),
        },
        NativeTrainerHandoffContract {
            producer_family: RuntimeFamily::Rl,
            consumer_family: RuntimeFamily::Rl,
            handoff_kind: NativeTrainerHandoffKind::ResumeCheckpoint,
            allowed_workloads: vec![WorkloadKind::RlLearn],
            required_payloads: vec![
                NativeTrainerPayload::PersistedCheckpointRecord,
                NativeTrainerPayload::CheckpointPublication,
                NativeTrainerPayload::ParallelismLayout,
                NativeTrainerPayload::RestoreCompatibility,
                NativeTrainerPayload::BackendStateReference,
                NativeTrainerPayload::ReplayTraceIds,
            ],
            checkpoint_publication_required: true,
            restore_layout_compatibility_required: true,
            note: "RL learner resume stays replay-aware and uses the persisted checkpoint shape shared with control-plane lineage.".to_string(),
        },
        NativeTrainerHandoffContract {
            producer_family: RuntimeFamily::Sft,
            consumer_family: RuntimeFamily::Rollout,
            handoff_kind: NativeTrainerHandoffKind::PolicyActivation,
            allowed_workloads: vec![WorkloadKind::Sft, WorkloadKind::AdapterSft],
            required_payloads: vec![
                NativeTrainerPayload::CheckpointRecord,
                NativeTrainerPayload::CheckpointPublication,
                NativeTrainerPayload::WeightVersionLabel,
            ],
            checkpoint_publication_required: true,
            restore_layout_compatibility_required: false,
            note: "Bootstrap rollout policies may be promoted from SFT exports only after the checkpoint lineage is durable.".to_string(),
        },
        NativeTrainerHandoffContract {
            producer_family: RuntimeFamily::Preference,
            consumer_family: RuntimeFamily::Rollout,
            handoff_kind: NativeTrainerHandoffKind::PolicyActivation,
            allowed_workloads: vec![
                WorkloadKind::Dpo,
                WorkloadKind::Orpo,
                WorkloadKind::Kto,
                WorkloadKind::OnlineDpo,
            ],
            required_payloads: vec![
                NativeTrainerPayload::CheckpointRecord,
                NativeTrainerPayload::PreferenceVersionBinding,
                NativeTrainerPayload::WeightVersionLabel,
            ],
            checkpoint_publication_required: false,
            restore_layout_compatibility_required: false,
            note: "Preference-tuned policies must carry the exact policy/reference binding that produced the promoted weights.".to_string(),
        },
        NativeTrainerHandoffContract {
            producer_family: RuntimeFamily::Rl,
            consumer_family: RuntimeFamily::Rollout,
            handoff_kind: NativeTrainerHandoffKind::PolicyActivation,
            allowed_workloads: vec![WorkloadKind::RlLearn],
            required_payloads: vec![
                NativeTrainerPayload::PersistedCheckpointRecord,
                NativeTrainerPayload::CheckpointPublication,
                NativeTrainerPayload::PolicyPublication,
                NativeTrainerPayload::ReplayTraceIds,
                NativeTrainerPayload::WeightVersionLabel,
            ],
            checkpoint_publication_required: true,
            restore_layout_compatibility_required: false,
            note: "Actor refresh from RL requires both durable checkpoint lineage and a versioned policy publication.".to_string(),
        },
        NativeTrainerHandoffContract {
            producer_family: RuntimeFamily::Rl,
            consumer_family: RuntimeFamily::Rollout,
            handoff_kind: NativeTrainerHandoffKind::WeightRefit,
            allowed_workloads: vec![WorkloadKind::RlLearn],
            required_payloads: vec![
                NativeTrainerPayload::PolicyPublication,
                NativeTrainerPayload::WeightVersionLabel,
            ],
            checkpoint_publication_required: false,
            restore_layout_compatibility_required: false,
            note: "Hot rollout refits are driven from policy publication lineage rather than implicit backend-local weight swaps.".to_string(),
        },
    ]
}

pub fn validate_native_trainer_handoff(
    producer_family: RuntimeFamily,
    consumer_family: RuntimeFamily,
    handoff_kind: NativeTrainerHandoffKind,
    workload_kind: WorkloadKind,
) -> Result<NativeTrainerHandoffContract, ArchitectureViolation> {
    canonical_native_trainer_handoffs()
        .into_iter()
        .find(|contract| {
            contract.producer_family == producer_family
                && contract.consumer_family == consumer_family
                && contract.handoff_kind == handoff_kind
                && contract.allowed_workloads.contains(&workload_kind)
        })
        .ok_or_else(|| ArchitectureViolation {
            code: "unsupported_native_trainer_handoff".to_string(),
            message: format!(
                "no canonical native trainer handoff for {producer_family:?} -> {consumer_family:?} via {handoff_kind:?} on {workload_kind:?}"
            ),
        })
}
