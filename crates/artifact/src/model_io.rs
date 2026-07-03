use serde::{Deserialize, Serialize};
use shared::{
    AdapterVersion, ArtifactChecksum, ArtifactChunkManifest, ArtifactComponentManifest,
    ArtifactFormat, ArtifactKind, ArtifactLineageRecord, ArtifactManifestRecord, ArtifactTier,
    ArtifactTierLocationRecord, ArtifactTransferDirection, ArtifactTransferSessionRecord,
    CheckpointRecord, CheckpointRestoreCompatibility, IntegrityAlgorithm, MergedExportVersion,
    ModelVersion, OptimizerStateShardRecord, ParallelismLayout, RestoreOperationRecord,
    RestoreTargetKind, RetentionClass, RetentionPolicyRecord, RoleKind, WorkloadKind,
};
use std::collections::BTreeSet;

use crate::types::ArtifactRuntimeError;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HuggingFaceAssetKind {
    Config,
    GenerationConfig,
    Tokenizer,
    TokenizerConfig,
    TokenizerSpecialTokensMap,
    TokenizerVocabulary,
    ModelWeights,
    AdapterConfig,
    AdapterWeights,
    OptimizerShard,
    SchedulerState,
    ScalerState,
    CurriculumState,
    ReplayBindings,
    EnvironmentProgress,
    ProvenanceCard,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HuggingFaceAsset {
    pub relative_path: String,
    pub asset_kind: HuggingFaceAssetKind,
    pub format: ArtifactFormat,
    pub size_bytes: u64,
    pub checksum: ArtifactChecksum,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HuggingFaceRepoRef {
    pub repo_id: String,
    pub revision: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HuggingFaceImportBundle {
    pub model_version: ModelVersion,
    pub source: HuggingFaceRepoRef,
    pub tokenizer_revision: String,
    pub assets: Vec<HuggingFaceAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainerStateComponent {
    pub component_id: String,
    pub artifact_kind: ArtifactKind,
    pub format: ArtifactFormat,
    pub role: Option<RoleKind>,
    pub shard_key: Option<String>,
    pub size_bytes: u64,
    pub checksum: ArtifactChecksum,
    pub storage_uri: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointMaterializationRequest {
    pub checkpoint: CheckpointRecord,
    pub created_by_device_id: String,
    pub role: RoleKind,
    pub source_tier: ArtifactTier,
    pub target_tier: ArtifactTier,
    pub chunk_size_bytes: u64,
    pub resumable: bool,
    pub retention_class: RetentionClass,
    pub keep_hot_until: Option<String>,
    pub keep_warm_until: Option<String>,
    pub delete_after: String,
    pub components: Vec<TrainerStateComponent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMaterializationPlan {
    pub manifest: ArtifactManifestRecord,
    pub tier_locations: Vec<ArtifactTierLocationRecord>,
    pub transfer_session: ArtifactTransferSessionRecord,
    pub retention_policy: RetentionPolicyRecord,
    pub lineage: ArtifactLineageRecord,
    pub optimizer_shards: Vec<OptimizerStateShardRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RestorePlanRequest {
    pub checkpoint: CheckpointRecord,
    pub manifest: ArtifactManifestRecord,
    pub target_device_id: String,
    pub target_role: RestoreTargetKind,
    pub target_parallelism_layout: ParallelismLayout,
    pub preferred_source_tier: ArtifactTier,
    pub require_integrity_verification: bool,
    pub session_id: Option<String>,
    pub started_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointRestorePlan {
    pub restore_operation: RestoreOperationRecord,
    pub selected_components: Vec<ArtifactComponentManifest>,
    pub requires_layout_conversion: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HuggingFacePublicationRequest {
    pub repo: HuggingFaceRepoRef,
    pub model_version: ModelVersion,
    pub checkpoint: CheckpointRecord,
    pub checkpoint_manifest: ArtifactManifestRecord,
    pub adapter_version: Option<AdapterVersion>,
    pub export_precision: String,
    pub export_quantization: Option<String>,
    pub include_tokenizer: bool,
    pub include_adapter: bool,
    pub include_optimizer_state: bool,
    pub optimizer_shard_count: u32,
    pub include_replay_bindings: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HuggingFacePublicationPlan {
    pub merged_export: MergedExportVersion,
    pub repo: HuggingFaceRepoRef,
    pub assets: Vec<HuggingFaceAsset>,
    pub lineage: ArtifactLineageRecord,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelIoError {
    MissingRequiredAsset(HuggingFaceAssetKind),
    EmptyComponentSet,
    InvalidChunkSize,
    InvalidRepoRef,
    InvalidAssetPath {
        relative_path: String,
    },
    DuplicateAssetPath {
        relative_path: String,
    },
    DuplicateComponentId {
        component_id: String,
    },
    InvalidComponentStorageUri {
        component_id: String,
    },
    InvalidTierFlow,
    UnsupportedCheckpointKind(ArtifactKind),
    MissingOptimizerShardRole {
        component_id: String,
    },
    LayoutIncompatible,
    MissingTierLocation {
        tier: ArtifactTier,
    },
    CheckpointManifestMismatch {
        checkpoint_id: String,
        manifest_id: String,
    },
    MissingAdapterVersion,
}

impl From<ModelIoError> for ArtifactRuntimeError {
    fn from(value: ModelIoError) -> Self {
        ArtifactRuntimeError::Backend(format!("model-io error: {value:?}"))
    }
}

pub fn validate_hugging_face_import_bundle(
    bundle: &HuggingFaceImportBundle,
) -> Result<(), ModelIoError> {
    validate_repo_ref(&bundle.source)?;
    validate_asset_paths(&bundle.assets)?;
    require_asset(&bundle.assets, HuggingFaceAssetKind::Config)?;
    require_asset(&bundle.assets, HuggingFaceAssetKind::TokenizerConfig)?;
    require_asset(&bundle.assets, HuggingFaceAssetKind::Tokenizer)?;
    require_asset(&bundle.assets, HuggingFaceAssetKind::ModelWeights)?;

    if bundle.model_version.tokenizer_revision != bundle.tokenizer_revision {
        return Err(ModelIoError::MissingRequiredAsset(
            HuggingFaceAssetKind::TokenizerConfig,
        ));
    }

    Ok(())
}

pub fn materialize_checkpoint(
    request: &CheckpointMaterializationRequest,
) -> Result<CheckpointMaterializationPlan, ModelIoError> {
    if request.components.is_empty() {
        return Err(ModelIoError::EmptyComponentSet);
    }
    if request.chunk_size_bytes == 0 {
        return Err(ModelIoError::InvalidChunkSize);
    }
    if request.source_tier == request.target_tier {
        return Err(ModelIoError::InvalidTierFlow);
    }
    validate_components(&request.components)?;
    if !matches!(
        request.checkpoint.workload_kind,
        WorkloadKind::AdapterSft
            | WorkloadKind::Sft
            | WorkloadKind::Dpo
            | WorkloadKind::Orpo
            | WorkloadKind::Kto
            | WorkloadKind::OnlineDpo
            | WorkloadKind::RlLearn
    ) {
        return Err(ModelIoError::UnsupportedCheckpointKind(
            ArtifactKind::ModelCheckpoint,
        ));
    }

    let artifact_kind = if request.checkpoint.adapter_version_id.is_some() {
        ArtifactKind::AdapterCheckpoint
    } else {
        ArtifactKind::ModelCheckpoint
    };

    let checksum = aggregate_checksum(&request.components);
    let manifest_id = request
        .checkpoint
        .artifact_manifest_id
        .clone()
        .unwrap_or_else(|| format!("{}-manifest", request.checkpoint.checkpoint_id));
    let chunks = chunk_manifest(
        request.checkpoint.size_bytes,
        request.chunk_size_bytes,
        checksum.algorithm,
        &request.checkpoint.checkpoint_id,
    );
    let manifest = ArtifactManifestRecord {
        manifest_id: manifest_id.clone(),
        artifact_id: request.checkpoint.checkpoint_id.clone(),
        artifact_kind,
        format: primary_format(&request.components),
        job_id: request.checkpoint.job_id.clone(),
        workload_kind: request.checkpoint.workload_kind,
        role: request.role,
        model_version_id: request.checkpoint.model_version_id.clone(),
        adapter_version_id: request.checkpoint.adapter_version_id.clone(),
        created_by_device_id: request.created_by_device_id.clone(),
        size_bytes: request.checkpoint.size_bytes,
        chunk_size_bytes: request.chunk_size_bytes,
        checksum,
        components: request
            .components
            .iter()
            .map(|component| ArtifactComponentManifest {
                component_id: component.component_id.clone(),
                artifact_kind: component.artifact_kind,
                format: component.format,
                role: component.role,
                shard_key: component.shard_key.clone(),
                size_bytes: component.size_bytes,
                checksum: component.checksum.clone(),
            })
            .collect(),
        chunks,
        tiers: vec![
            artifact_tier_location(
                request.source_tier,
                &request.checkpoint.storage_uri,
                request,
            ),
            artifact_tier_location(
                request.target_tier,
                &format!("{}/{}", request.checkpoint.storage_uri, "materialized"),
                request,
            ),
        ],
        parallelism_layout: request.checkpoint.parallelism_layout.clone(),
        checkpoint_restore_compatibility: request.checkpoint.restore_compatibility.clone(),
        created_at: request.checkpoint.created_at.clone(),
    };

    let transfer_session = ArtifactTransferSessionRecord {
        transfer_session_id: format!("{}-transfer", request.checkpoint.checkpoint_id),
        artifact_id: manifest.artifact_id.clone(),
        manifest_id: manifest.manifest_id.clone(),
        artifact_kind: manifest.artifact_kind,
        direction: ArtifactTransferDirection::Upload,
        status: "pending".to_string(),
        checkpoint_id: Some(request.checkpoint.checkpoint_id.clone()),
        source_tier: Some(request.source_tier),
        target_tier: Some(request.target_tier),
        bytes_total: manifest.size_bytes,
        bytes_transferred: 0,
        next_chunk_index: 0,
        resumable: request.resumable,
        resume_token: request
            .resumable
            .then(|| format!("resume-{}", request.checkpoint.checkpoint_id)),
        started_at: None,
        updated_at: request.checkpoint.created_at.clone(),
        last_error: None,
    };
    let retention_policy = RetentionPolicyRecord {
        policy_id: format!("{}-retention", request.checkpoint.checkpoint_id),
        artifact_id: manifest.artifact_id.clone(),
        retention_class: request.retention_class,
        keep_hot_until: request.keep_hot_until.clone(),
        keep_warm_until: request.keep_warm_until.clone(),
        delete_after: request.delete_after.clone(),
        pinned: matches!(request.retention_class, RetentionClass::PublishedVersion),
        updated_at: request.checkpoint.created_at.clone(),
    };
    let lineage = ArtifactLineageRecord {
        lineage_id: format!("{}-lineage", request.checkpoint.checkpoint_id),
        artifact_id: manifest.artifact_id.clone(),
        artifact_kind: artifact_kind_label(manifest.artifact_kind).to_string(),
        parent_artifact_id: None,
        source_job_id: request.checkpoint.job_id.clone(),
        source_kind: "checkpoint_materialization".to_string(),
        content_hash: manifest.checksum.value.clone(),
        created_at: request.checkpoint.created_at.clone(),
    };
    let optimizer_shards = request
        .components
        .iter()
        .filter(|component| component.artifact_kind == ArtifactKind::OptimizerStateShard)
        .enumerate()
        .map(|(index, component)| {
            let role_group_id = component.role.map(role_group_label).ok_or_else(|| {
                ModelIoError::MissingOptimizerShardRole {
                    component_id: component.component_id.clone(),
                }
            })?;
            Ok(OptimizerStateShardRecord {
                optimizer_state_shard_id: component.component_id.clone(),
                checkpoint_id: request.checkpoint.checkpoint_id.clone(),
                role_group_id,
                shard_index: index as u32,
                shard_count: optimizer_shard_count(&request.components),
                format: component.format,
                size_bytes: component.size_bytes,
                storage_uri: component.storage_uri.clone(),
                checksum: component.checksum.clone(),
                created_at: request.checkpoint.created_at.clone(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(CheckpointMaterializationPlan {
        manifest,
        tier_locations: vec![
            ArtifactTierLocationRecord {
                tier_location_id: format!("{}-{:?}", manifest_id, request.source_tier)
                    .to_lowercase(),
                manifest_id: manifest_id.clone(),
                tier: request.source_tier,
                storage_uri: request.checkpoint.storage_uri.clone(),
                content_hash: request.checkpoint.content_hash.clone(),
                size_bytes: request.checkpoint.size_bytes,
                available: true,
                updated_at: request.checkpoint.created_at.clone(),
            },
            ArtifactTierLocationRecord {
                tier_location_id: format!("{}-{:?}", manifest_id, request.target_tier)
                    .to_lowercase(),
                manifest_id: manifest_id.clone(),
                tier: request.target_tier,
                storage_uri: format!("{}/materialized", request.checkpoint.storage_uri),
                content_hash: request.checkpoint.content_hash.clone(),
                size_bytes: request.checkpoint.size_bytes,
                available: false,
                updated_at: request.checkpoint.created_at.clone(),
            },
        ],
        transfer_session,
        retention_policy,
        lineage,
        optimizer_shards,
    })
}

pub fn plan_restore(request: &RestorePlanRequest) -> Result<CheckpointRestorePlan, ModelIoError> {
    if request.checkpoint.artifact_manifest_id.as_deref()
        != Some(request.manifest.manifest_id.as_str())
    {
        return Err(ModelIoError::CheckpointManifestMismatch {
            checkpoint_id: request.checkpoint.checkpoint_id.clone(),
            manifest_id: request.manifest.manifest_id.clone(),
        });
    }

    let source_tier = request
        .manifest
        .tiers
        .iter()
        .find(|tier| tier.tier == request.preferred_source_tier && tier.available)
        .map(|tier| tier.tier)
        .or_else(|| {
            request
                .manifest
                .tiers
                .iter()
                .find(|tier| tier.available)
                .map(|tier| tier.tier)
        })
        .ok_or(ModelIoError::MissingTierLocation {
            tier: request.preferred_source_tier,
        })?;

    let checkpoint_layout = request.checkpoint.parallelism_layout.clone();
    let compatibility = request.checkpoint.restore_compatibility.clone();
    let requires_layout_conversion = checkpoint_layout
        .as_ref()
        .is_some_and(|checkpoint_layout| checkpoint_layout != &request.target_parallelism_layout);
    if !layout_compatible(
        checkpoint_layout.as_ref(),
        compatibility.as_ref(),
        &request.target_parallelism_layout,
    ) {
        return Err(ModelIoError::LayoutIncompatible);
    }

    let restore_operation = RestoreOperationRecord {
        restore_operation_id: format!("{}-restore", request.checkpoint.checkpoint_id),
        checkpoint_id: request.checkpoint.checkpoint_id.clone(),
        manifest_id: request.manifest.manifest_id.clone(),
        session_id: request.session_id.clone(),
        target_device_id: request.target_device_id.clone(),
        target_role: request.target_role,
        status: "pending".to_string(),
        source_tier,
        bytes_total: request.manifest.size_bytes,
        bytes_restored: 0,
        verified_chunk_count: 0,
        require_integrity_verification: request.require_integrity_verification,
        started_at: request.started_at.clone(),
        completed_at: None,
        last_error: None,
    };

    Ok(CheckpointRestorePlan {
        restore_operation,
        selected_components: request.manifest.components.clone(),
        requires_layout_conversion,
    })
}

pub fn plan_hugging_face_publication(
    request: &HuggingFacePublicationRequest,
) -> Result<HuggingFacePublicationPlan, ModelIoError> {
    validate_repo_ref(&request.repo)?;
    if request.include_adapter && request.adapter_version.is_none() {
        return Err(ModelIoError::MissingAdapterVersion);
    }
    if request.include_tokenizer {
        require_component(
            &request.checkpoint_manifest.components,
            "tokenizer",
            HuggingFaceAssetKind::Tokenizer,
        )?;
    }
    if request.include_optimizer_state {
        require_component(
            &request.checkpoint_manifest.components,
            "optimizer",
            HuggingFaceAssetKind::OptimizerShard,
        )?;
    }
    if request.include_replay_bindings {
        require_component(
            &request.checkpoint_manifest.components,
            "replay",
            HuggingFaceAssetKind::ReplayBindings,
        )?;
    }

    let adapter_version = request.adapter_version.as_ref();
    let merged_export_version_id = match adapter_version {
        Some(adapter_version) => format!(
            "{}-merged-{}",
            request.model_version.model_version_id, adapter_version.adapter_version_id
        ),
        None => format!("{}-merged", request.model_version.model_version_id),
    };
    let storage_uri = format!(
        "hf://{}/resolve/{}/{}",
        request.repo.repo_id, request.repo.revision, merged_export_version_id
    );
    let merged_export = MergedExportVersion {
        merged_export_version_id: merged_export_version_id.clone(),
        model_version_id: request.model_version.model_version_id.clone(),
        adapter_version_id: adapter_version
            .map(|version| version.adapter_version_id.clone())
            .unwrap_or_else(|| request.checkpoint.model_version_id.clone()),
        precision: request.export_precision.clone(),
        quantization: request.export_quantization.clone(),
        parameter_count: request.model_version.parameter_count,
        storage_uri,
        content_hash: request.checkpoint.content_hash.clone(),
        created_at: request.created_at.clone(),
    };

    let mut assets = vec![
        hf_asset(
            "config.json",
            HuggingFaceAssetKind::Config,
            ArtifactFormat::Jsonl,
            4_096,
        ),
        hf_asset(
            "generation_config.json",
            HuggingFaceAssetKind::GenerationConfig,
            ArtifactFormat::Jsonl,
            1_024,
        ),
        hf_asset(
            "model.safetensors",
            HuggingFaceAssetKind::ModelWeights,
            ArtifactFormat::Safetensors,
            request.checkpoint_manifest.size_bytes,
        ),
        hf_asset(
            "README.md",
            HuggingFaceAssetKind::ProvenanceCard,
            ArtifactFormat::Jsonl,
            2_048,
        ),
    ];
    if request.include_tokenizer {
        assets.extend([
            hf_asset(
                "tokenizer.json",
                HuggingFaceAssetKind::Tokenizer,
                ArtifactFormat::Jsonl,
                128_000,
            ),
            hf_asset(
                "tokenizer_config.json",
                HuggingFaceAssetKind::TokenizerConfig,
                ArtifactFormat::Jsonl,
                2_048,
            ),
            hf_asset(
                "special_tokens_map.json",
                HuggingFaceAssetKind::TokenizerSpecialTokensMap,
                ArtifactFormat::Jsonl,
                1_024,
            ),
        ]);
    }
    if request.include_adapter {
        assets.extend([
            hf_asset(
                "adapter_config.json",
                HuggingFaceAssetKind::AdapterConfig,
                ArtifactFormat::Jsonl,
                2_048,
            ),
            hf_asset(
                "adapter_model.safetensors",
                HuggingFaceAssetKind::AdapterWeights,
                ArtifactFormat::Safetensors,
                adapter_version
                    .map(|version| version.parameter_count)
                    .unwrap_or_default(),
            ),
        ]);
    }
    if request.include_optimizer_state {
        assets.extend((0..request.optimizer_shard_count).map(|index| {
            hf_asset(
                &format!("optimizer/optimizer-rank-{index:05}.npz"),
                HuggingFaceAssetKind::OptimizerShard,
                ArtifactFormat::Npz,
                request.checkpoint_manifest.chunk_size_bytes,
            )
        }));
        assets.push(hf_asset(
            "optimizer/scheduler_state.json",
            HuggingFaceAssetKind::SchedulerState,
            ArtifactFormat::Jsonl,
            4_096,
        ));
        assets.push(hf_asset(
            "optimizer/scaler_state.json",
            HuggingFaceAssetKind::ScalerState,
            ArtifactFormat::Jsonl,
            4_096,
        ));
    }
    if request.include_replay_bindings {
        assets.push(hf_asset(
            "replay/replay_bindings.json",
            HuggingFaceAssetKind::ReplayBindings,
            ArtifactFormat::Jsonl,
            16_384,
        ));
    }
    validate_asset_paths(&assets)?;

    let lineage = ArtifactLineageRecord {
        lineage_id: format!("{}-hf-lineage", merged_export_version_id),
        artifact_id: merged_export_version_id.clone(),
        artifact_kind: "merged_export".to_string(),
        parent_artifact_id: Some(request.checkpoint.checkpoint_id.clone()),
        source_job_id: request.checkpoint.job_id.clone(),
        source_kind: "job_output".to_string(),
        content_hash: request.checkpoint.content_hash.clone(),
        created_at: request.created_at.clone(),
    };

    Ok(HuggingFacePublicationPlan {
        merged_export,
        repo: request.repo.clone(),
        assets,
        lineage,
    })
}

fn validate_repo_ref(repo: &HuggingFaceRepoRef) -> Result<(), ModelIoError> {
    if repo.repo_id.trim().is_empty()
        || repo.revision.trim().is_empty()
        || !repo.repo_id.contains('/')
        || repo.repo_id.starts_with('/')
        || repo.repo_id.ends_with('/')
        || repo.repo_id.contains(' ')
    {
        return Err(ModelIoError::InvalidRepoRef);
    }
    Ok(())
}

fn validate_asset_paths(assets: &[HuggingFaceAsset]) -> Result<(), ModelIoError> {
    let mut seen = BTreeSet::new();
    for asset in assets {
        let path = asset.relative_path.trim();
        if path.is_empty() || path.starts_with('/') || path.contains("..") || path.contains('\\') {
            return Err(ModelIoError::InvalidAssetPath {
                relative_path: asset.relative_path.clone(),
            });
        }
        if !seen.insert(path.to_string()) {
            return Err(ModelIoError::DuplicateAssetPath {
                relative_path: asset.relative_path.clone(),
            });
        }
    }
    Ok(())
}

fn validate_components(components: &[TrainerStateComponent]) -> Result<(), ModelIoError> {
    let mut seen = BTreeSet::new();
    for component in components {
        if !seen.insert(component.component_id.clone()) {
            return Err(ModelIoError::DuplicateComponentId {
                component_id: component.component_id.clone(),
            });
        }
        let storage_uri = component.storage_uri.trim();
        let valid_uri = storage_uri.starts_with("s3://")
            || storage_uri.starts_with("file://")
            || storage_uri.starts_with("hf://")
            || storage_uri.starts_with('/');
        if !valid_uri {
            return Err(ModelIoError::InvalidComponentStorageUri {
                component_id: component.component_id.clone(),
            });
        }
    }
    Ok(())
}

fn artifact_tier_location(
    tier: ArtifactTier,
    storage_uri: &str,
    request: &CheckpointMaterializationRequest,
) -> shared::ArtifactTierLocation {
    shared::ArtifactTierLocation {
        tier,
        storage_uri: storage_uri.to_string(),
        content_hash: request.checkpoint.content_hash.clone(),
        size_bytes: request.checkpoint.size_bytes,
        available: tier == request.source_tier,
    }
}

fn role_group_label(role: RoleKind) -> String {
    format!("{role:?}").to_lowercase()
}

fn artifact_kind_label(kind: ArtifactKind) -> &'static str {
    match kind {
        ArtifactKind::ModelCheckpoint => "model_checkpoint",
        ArtifactKind::AdapterCheckpoint => "adapter_checkpoint",
        ArtifactKind::RewardModelCheckpoint => "reward_model_checkpoint",
        ArtifactKind::MergedExport => "merged_export",
        ArtifactKind::OptimizerStateShard => "optimizer_state_shard",
        ArtifactKind::ReplayTraceBundle => "replay_trace_bundle",
    }
}

fn optimizer_shard_count(components: &[TrainerStateComponent]) -> u32 {
    components
        .iter()
        .filter(|component| component.artifact_kind == ArtifactKind::OptimizerStateShard)
        .count() as u32
}

fn primary_format(components: &[TrainerStateComponent]) -> ArtifactFormat {
    components
        .first()
        .map(|component| component.format)
        .unwrap_or(ArtifactFormat::Safetensors)
}

fn aggregate_checksum(components: &[TrainerStateComponent]) -> ArtifactChecksum {
    ArtifactChecksum {
        algorithm: IntegrityAlgorithm::Sha256,
        value: format!(
            "sha256:{}",
            components
                .iter()
                .map(|component| component.checksum.value.as_str())
                .collect::<Vec<_>>()
                .join("+")
        ),
    }
}

fn chunk_manifest(
    size_bytes: u64,
    chunk_size_bytes: u64,
    algorithm: IntegrityAlgorithm,
    artifact_id: &str,
) -> Vec<ArtifactChunkManifest> {
    let mut chunks = Vec::new();
    let mut offset = 0_u64;
    let mut chunk_index = 0_u32;
    while offset < size_bytes {
        let remaining = size_bytes - offset;
        let chunk_len = remaining.min(chunk_size_bytes);
        chunks.push(ArtifactChunkManifest {
            chunk_id: format!("{artifact_id}-chunk-{chunk_index}"),
            chunk_index,
            byte_offset: offset,
            size_bytes: chunk_len,
            checksum: ArtifactChecksum {
                algorithm,
                value: format!("sha256:{artifact_id}:{chunk_index}"),
            },
        });
        offset += chunk_len;
        chunk_index += 1;
    }
    chunks
}

fn layout_compatible(
    checkpoint_layout: Option<&ParallelismLayout>,
    restore_compatibility: Option<&CheckpointRestoreCompatibility>,
    target_layout: &ParallelismLayout,
) -> bool {
    let Some(checkpoint_layout) = checkpoint_layout else {
        return true;
    };
    if checkpoint_layout == target_layout {
        return true;
    }
    let Some(compatibility) = restore_compatibility else {
        return false;
    };
    if !compatibility.reshape_allowed {
        return false;
    }

    checkpoint_layout.data_parallel_degree == target_layout.data_parallel_degree
        && (checkpoint_layout.tensor_parallel_degree == target_layout.tensor_parallel_degree
            || compatibility.supports_tensor_parallel_resize)
        && (checkpoint_layout.pipeline_parallel_degree == target_layout.pipeline_parallel_degree
            || compatibility.supports_pipeline_parallel_resize)
        && (checkpoint_layout.context_parallel_degree == target_layout.context_parallel_degree
            || compatibility.supports_context_parallel_resize)
        && (checkpoint_layout.expert_parallel_degree == target_layout.expert_parallel_degree
            || compatibility.supports_expert_parallel_resize)
}

fn require_asset(
    assets: &[HuggingFaceAsset],
    required_kind: HuggingFaceAssetKind,
) -> Result<(), ModelIoError> {
    assets
        .iter()
        .any(|asset| asset.asset_kind == required_kind)
        .then_some(())
        .ok_or(ModelIoError::MissingRequiredAsset(required_kind))
}

fn require_component(
    components: &[ArtifactComponentManifest],
    expected_component: &str,
    asset_kind: HuggingFaceAssetKind,
) -> Result<(), ModelIoError> {
    components
        .iter()
        .any(|component| component.component_id.contains(expected_component))
        .then_some(())
        .ok_or(ModelIoError::MissingRequiredAsset(asset_kind))
}

fn hf_asset(
    relative_path: &str,
    asset_kind: HuggingFaceAssetKind,
    format: ArtifactFormat,
    size_bytes: u64,
) -> HuggingFaceAsset {
    HuggingFaceAsset {
        relative_path: relative_path.to_string(),
        asset_kind,
        format,
        size_bytes,
        checksum: ArtifactChecksum {
            algorithm: IntegrityAlgorithm::Sha256,
            value: format!("sha256:{relative_path}:{size_bytes}"),
        },
    }
}
