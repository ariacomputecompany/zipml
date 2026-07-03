use artifact::{
    materialize_checkpoint, plan_hugging_face_publication, plan_restore,
    validate_hugging_face_import_bundle, CheckpointMaterializationRequest, HuggingFaceAsset,
    HuggingFaceAssetKind, HuggingFaceImportBundle, HuggingFacePublicationRequest,
    HuggingFaceRepoRef, ModelIoError, RestorePlanRequest, TrainerStateComponent,
};
use shared::{
    AdapterVersion, ArtifactChecksum, ArtifactFormat, ArtifactKind, ArtifactTier, CheckpointRecord,
    CheckpointRestoreCompatibility, IntegrityAlgorithm, ModelVersion, ParallelismLayout,
    RestoreTargetKind, RetentionClass, RoleKind, WorkloadKind,
};

#[test]
fn import_bundle_requires_core_hugging_face_assets() {
    let bundle = HuggingFaceImportBundle {
        model_version: model_version(),
        source: HuggingFaceRepoRef {
            repo_id: "org/model".to_string(),
            revision: "main".to_string(),
        },
        tokenizer_revision: "tok-v1".to_string(),
        assets: vec![
            asset("config.json", HuggingFaceAssetKind::Config, 1_024),
            asset(
                "tokenizer_config.json",
                HuggingFaceAssetKind::TokenizerConfig,
                1_024,
            ),
            asset("tokenizer.json", HuggingFaceAssetKind::Tokenizer, 8_192),
            asset(
                "model-00001-of-00002.safetensors",
                HuggingFaceAssetKind::ModelWeights,
                1_000_000,
            ),
        ],
    };

    validate_hugging_face_import_bundle(&bundle).expect("bundle should validate");
}

#[test]
fn import_bundle_rejects_invalid_repo_and_duplicate_asset_paths() {
    let repo_error = validate_hugging_face_import_bundle(&HuggingFaceImportBundle {
        model_version: model_version(),
        source: HuggingFaceRepoRef {
            repo_id: "bad repo".to_string(),
            revision: "main".to_string(),
        },
        tokenizer_revision: "tok-v1".to_string(),
        assets: vec![
            asset("config.json", HuggingFaceAssetKind::Config, 1_024),
            asset(
                "tokenizer_config.json",
                HuggingFaceAssetKind::TokenizerConfig,
                1_024,
            ),
            asset("tokenizer.json", HuggingFaceAssetKind::Tokenizer, 8_192),
            asset(
                "model-00001-of-00002.safetensors",
                HuggingFaceAssetKind::ModelWeights,
                1_000_000,
            ),
        ],
    })
    .expect_err("invalid repo should fail");
    assert_eq!(repo_error, ModelIoError::InvalidRepoRef);

    let duplicate_error = validate_hugging_face_import_bundle(&HuggingFaceImportBundle {
        model_version: model_version(),
        source: HuggingFaceRepoRef {
            repo_id: "org/model".to_string(),
            revision: "main".to_string(),
        },
        tokenizer_revision: "tok-v1".to_string(),
        assets: vec![
            asset("config.json", HuggingFaceAssetKind::Config, 1_024),
            asset(
                "tokenizer_config.json",
                HuggingFaceAssetKind::TokenizerConfig,
                1_024,
            ),
            asset("tokenizer.json", HuggingFaceAssetKind::Tokenizer, 8_192),
            asset(
                "tokenizer.json",
                HuggingFaceAssetKind::ModelWeights,
                1_000_000,
            ),
        ],
    })
    .expect_err("duplicate asset path should fail");
    assert!(matches!(
        duplicate_error,
        ModelIoError::DuplicateAssetPath { .. }
    ));
}

#[test]
fn checkpoint_materialization_emits_manifest_transfer_and_optimizer_shards() {
    let request = CheckpointMaterializationRequest {
        checkpoint: checkpoint_record(),
        created_by_device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        source_tier: ArtifactTier::Hot,
        target_tier: ArtifactTier::Warm,
        chunk_size_bytes: 4_096,
        resumable: true,
        retention_class: RetentionClass::Job,
        keep_hot_until: Some("2026-07-03T00:00:00Z".to_string()),
        keep_warm_until: Some("2026-07-10T00:00:00Z".to_string()),
        delete_after: "2026-08-01T00:00:00Z".to_string(),
        components: vec![
            trainer_component(
                "model",
                ArtifactKind::AdapterCheckpoint,
                ArtifactFormat::Safetensors,
                None,
                None,
                8_192,
            ),
            trainer_component(
                "tokenizer",
                ArtifactKind::ReplayTraceBundle,
                ArtifactFormat::Jsonl,
                None,
                None,
                2_048,
            ),
            trainer_component(
                "optimizer-rank-0",
                ArtifactKind::OptimizerStateShard,
                ArtifactFormat::Npz,
                Some(RoleKind::Learner),
                Some("rank-0".to_string()),
                4_096,
            ),
        ],
    };

    let plan = materialize_checkpoint(&request).expect("materialization should succeed");

    assert_eq!(plan.manifest.artifact_id, "ckpt-1");
    assert_eq!(plan.manifest.chunks.len(), 4);
    assert_eq!(
        plan.transfer_session.resume_token.as_deref(),
        Some("resume-ckpt-1")
    );
    assert_eq!(plan.retention_policy.retention_class, RetentionClass::Job);
    assert_eq!(plan.optimizer_shards.len(), 1);
    assert_eq!(plan.optimizer_shards[0].role_group_id, "learner");
}

#[test]
fn checkpoint_materialization_rejects_duplicate_components_and_invalid_tier_flow() {
    let tier_error = materialize_checkpoint(&CheckpointMaterializationRequest {
        checkpoint: checkpoint_record(),
        created_by_device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        source_tier: ArtifactTier::Hot,
        target_tier: ArtifactTier::Hot,
        chunk_size_bytes: 4_096,
        resumable: true,
        retention_class: RetentionClass::Job,
        keep_hot_until: Some("2026-07-03T00:00:00Z".to_string()),
        keep_warm_until: Some("2026-07-10T00:00:00Z".to_string()),
        delete_after: "2026-08-01T00:00:00Z".to_string(),
        components: vec![trainer_component(
            "model",
            ArtifactKind::AdapterCheckpoint,
            ArtifactFormat::Safetensors,
            None,
            None,
            8_192,
        )],
    })
    .expect_err("same-tier flow should fail");
    assert_eq!(tier_error, ModelIoError::InvalidTierFlow);

    let duplicate_error = materialize_checkpoint(&CheckpointMaterializationRequest {
        checkpoint: checkpoint_record(),
        created_by_device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        source_tier: ArtifactTier::Hot,
        target_tier: ArtifactTier::Warm,
        chunk_size_bytes: 4_096,
        resumable: true,
        retention_class: RetentionClass::Job,
        keep_hot_until: Some("2026-07-03T00:00:00Z".to_string()),
        keep_warm_until: Some("2026-07-10T00:00:00Z".to_string()),
        delete_after: "2026-08-01T00:00:00Z".to_string(),
        components: vec![
            trainer_component(
                "model",
                ArtifactKind::AdapterCheckpoint,
                ArtifactFormat::Safetensors,
                None,
                None,
                8_192,
            ),
            trainer_component(
                "model",
                ArtifactKind::OptimizerStateShard,
                ArtifactFormat::Npz,
                Some(RoleKind::Learner),
                Some("rank-0".to_string()),
                4_096,
            ),
        ],
    })
    .expect_err("duplicate component id should fail");
    assert!(matches!(
        duplicate_error,
        ModelIoError::DuplicateComponentId { .. }
    ));
}

#[test]
fn restore_plan_marks_layout_conversion_when_reshape_is_allowed() {
    let checkpoint = checkpoint_record();
    let plan = materialize_checkpoint(&CheckpointMaterializationRequest {
        checkpoint: checkpoint.clone(),
        created_by_device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        source_tier: ArtifactTier::Warm,
        target_tier: ArtifactTier::Cold,
        chunk_size_bytes: 8_192,
        resumable: true,
        retention_class: RetentionClass::Audit,
        keep_hot_until: None,
        keep_warm_until: None,
        delete_after: "2026-09-01T00:00:00Z".to_string(),
        components: vec![
            trainer_component(
                "tokenizer",
                ArtifactKind::ReplayTraceBundle,
                ArtifactFormat::Jsonl,
                None,
                None,
                2_048,
            ),
            trainer_component(
                "adapter",
                ArtifactKind::AdapterCheckpoint,
                ArtifactFormat::Safetensors,
                None,
                None,
                8_192,
            ),
        ],
    })
    .expect("materialization should succeed");

    let restore_plan = plan_restore(&RestorePlanRequest {
        checkpoint,
        manifest: plan.manifest,
        target_device_id: "device-restore-1".to_string(),
        target_role: RestoreTargetKind::Learner,
        target_parallelism_layout: ParallelismLayout {
            data_parallel_degree: 2,
            tensor_parallel_degree: 4,
            pipeline_parallel_degree: 1,
            context_parallel_degree: 1,
            expert_parallel_degree: 1,
        },
        preferred_source_tier: ArtifactTier::Hot,
        require_integrity_verification: true,
        session_id: Some("session-1".to_string()),
        started_at: "2026-07-02T10:00:00Z".to_string(),
    })
    .expect("restore plan should succeed");

    assert_eq!(
        restore_plan.restore_operation.source_tier,
        ArtifactTier::Warm
    );
    assert!(restore_plan.requires_layout_conversion);
    assert_eq!(restore_plan.selected_components.len(), 2);
}

#[test]
fn hugging_face_publication_includes_tokenizer_and_adapter_assets() {
    let checkpoint = checkpoint_record();
    let plan = materialize_checkpoint(&CheckpointMaterializationRequest {
        checkpoint: checkpoint.clone(),
        created_by_device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        source_tier: ArtifactTier::Hot,
        target_tier: ArtifactTier::Warm,
        chunk_size_bytes: 8_192,
        resumable: true,
        retention_class: RetentionClass::PublishedVersion,
        keep_hot_until: None,
        keep_warm_until: None,
        delete_after: "2027-01-01T00:00:00Z".to_string(),
        components: vec![
            trainer_component(
                "tokenizer",
                ArtifactKind::ReplayTraceBundle,
                ArtifactFormat::Jsonl,
                None,
                None,
                2_048,
            ),
            trainer_component(
                "adapter",
                ArtifactKind::AdapterCheckpoint,
                ArtifactFormat::Safetensors,
                None,
                None,
                8_192,
            ),
            trainer_component(
                "optimizer-rank-0",
                ArtifactKind::OptimizerStateShard,
                ArtifactFormat::Npz,
                Some(RoleKind::Learner),
                Some("rank-0".to_string()),
                4_096,
            ),
        ],
    })
    .expect("materialization should succeed");

    let publication = plan_hugging_face_publication(&HuggingFacePublicationRequest {
        repo: HuggingFaceRepoRef {
            repo_id: "org/model-merged".to_string(),
            revision: "main".to_string(),
        },
        model_version: model_version(),
        checkpoint,
        checkpoint_manifest: plan.manifest,
        adapter_version: Some(adapter_version()),
        export_precision: "bf16".to_string(),
        export_quantization: None,
        include_tokenizer: true,
        include_adapter: true,
        include_optimizer_state: true,
        optimizer_shard_count: 1,
        include_replay_bindings: false,
        created_at: "2026-07-02T11:00:00Z".to_string(),
    })
    .expect("publication should succeed");

    assert_eq!(publication.repo.repo_id, "org/model-merged");
    assert!(publication
        .assets
        .iter()
        .any(|asset| asset.asset_kind == HuggingFaceAssetKind::Tokenizer));
    assert!(publication
        .assets
        .iter()
        .any(|asset| asset.asset_kind == HuggingFaceAssetKind::AdapterWeights));
    assert!(publication
        .assets
        .iter()
        .any(|asset| asset.asset_kind == HuggingFaceAssetKind::OptimizerShard));
}

#[test]
fn hugging_face_publication_can_include_replay_bindings() {
    let checkpoint = checkpoint_record();
    let plan = materialize_checkpoint(&CheckpointMaterializationRequest {
        checkpoint: checkpoint.clone(),
        created_by_device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        source_tier: ArtifactTier::Hot,
        target_tier: ArtifactTier::Warm,
        chunk_size_bytes: 8_192,
        resumable: true,
        retention_class: RetentionClass::PublishedVersion,
        keep_hot_until: None,
        keep_warm_until: None,
        delete_after: "2027-01-01T00:00:00Z".to_string(),
        components: vec![trainer_component(
            "replay-bundle",
            ArtifactKind::ReplayTraceBundle,
            ArtifactFormat::Jsonl,
            None,
            None,
            2_048,
        )],
    })
    .expect("materialization should succeed");

    let publication = plan_hugging_face_publication(&HuggingFacePublicationRequest {
        repo: HuggingFaceRepoRef {
            repo_id: "org/model-replay".to_string(),
            revision: "main".to_string(),
        },
        model_version: model_version(),
        checkpoint,
        checkpoint_manifest: plan.manifest,
        adapter_version: None,
        export_precision: "bf16".to_string(),
        export_quantization: None,
        include_tokenizer: false,
        include_adapter: false,
        include_optimizer_state: false,
        optimizer_shard_count: 0,
        include_replay_bindings: true,
        created_at: "2026-07-02T11:00:00Z".to_string(),
    })
    .expect("replay publication should succeed");

    assert!(publication
        .assets
        .iter()
        .any(|asset| asset.asset_kind == HuggingFaceAssetKind::ReplayBindings));
}

#[test]
fn hugging_face_publication_requires_adapter_when_requested() {
    let error = plan_hugging_face_publication(&HuggingFacePublicationRequest {
        repo: HuggingFaceRepoRef {
            repo_id: "org/model-merged".to_string(),
            revision: "main".to_string(),
        },
        model_version: model_version(),
        checkpoint: checkpoint_record(),
        checkpoint_manifest: materialize_checkpoint(&CheckpointMaterializationRequest {
            checkpoint: checkpoint_record(),
            created_by_device_id: "device-1".to_string(),
            role: RoleKind::Learner,
            source_tier: ArtifactTier::Hot,
            target_tier: ArtifactTier::Warm,
            chunk_size_bytes: 8_192,
            resumable: true,
            retention_class: RetentionClass::PublishedVersion,
            keep_hot_until: None,
            keep_warm_until: None,
            delete_after: "2027-01-01T00:00:00Z".to_string(),
            components: vec![trainer_component(
                "tokenizer",
                ArtifactKind::ReplayTraceBundle,
                ArtifactFormat::Jsonl,
                None,
                None,
                2_048,
            )],
        })
        .expect("materialization")
        .manifest,
        adapter_version: None,
        export_precision: "bf16".to_string(),
        export_quantization: None,
        include_tokenizer: true,
        include_adapter: true,
        include_optimizer_state: false,
        optimizer_shard_count: 0,
        include_replay_bindings: false,
        created_at: "2026-07-02T11:00:00Z".to_string(),
    })
    .expect_err("adapter publication should require adapter metadata");

    assert_eq!(error, ModelIoError::MissingAdapterVersion);
}

#[test]
fn hugging_face_publication_rejects_invalid_repo_ref() {
    let error = plan_hugging_face_publication(&HuggingFacePublicationRequest {
        repo: HuggingFaceRepoRef {
            repo_id: "invalid".to_string(),
            revision: "main".to_string(),
        },
        model_version: model_version(),
        checkpoint: checkpoint_record(),
        checkpoint_manifest: materialize_checkpoint(&CheckpointMaterializationRequest {
            checkpoint: checkpoint_record(),
            created_by_device_id: "device-1".to_string(),
            role: RoleKind::Learner,
            source_tier: ArtifactTier::Hot,
            target_tier: ArtifactTier::Warm,
            chunk_size_bytes: 8_192,
            resumable: true,
            retention_class: RetentionClass::PublishedVersion,
            keep_hot_until: None,
            keep_warm_until: None,
            delete_after: "2027-01-01T00:00:00Z".to_string(),
            components: vec![trainer_component(
                "tokenizer",
                ArtifactKind::ReplayTraceBundle,
                ArtifactFormat::Jsonl,
                None,
                None,
                2_048,
            )],
        })
        .expect("materialization")
        .manifest,
        adapter_version: None,
        export_precision: "bf16".to_string(),
        export_quantization: None,
        include_tokenizer: true,
        include_adapter: false,
        include_optimizer_state: false,
        optimizer_shard_count: 0,
        include_replay_bindings: false,
        created_at: "2026-07-02T11:00:00Z".to_string(),
    })
    .expect_err("invalid repo should fail");

    assert_eq!(error, ModelIoError::InvalidRepoRef);
}

fn model_version() -> ModelVersion {
    ModelVersion {
        model_version_id: "model-v1".to_string(),
        model_family: "llama".to_string(),
        base_model: "llama-3".to_string(),
        revision: "rev-1".to_string(),
        tokenizer_revision: "tok-v1".to_string(),
        parameter_count: 8_000_000_000,
        precision: "bf16".to_string(),
        sequence_length: 8_192,
        tags: vec!["policy".to_string()],
        created_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn adapter_version() -> AdapterVersion {
    AdapterVersion {
        adapter_version_id: "adapter-v1".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_kind: "lora".to_string(),
        rank: 16,
        alpha: 32,
        target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
        parameter_count: 8_388_608,
        created_at: "2026-07-01T00:05:00Z".to_string(),
    }
}

fn checkpoint_record() -> CheckpointRecord {
    CheckpointRecord {
        checkpoint_id: "ckpt-1".to_string(),
        job_id: "job-1".to_string(),
        model_version_id: "model-v1".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        workload_kind: WorkloadKind::AdapterSft,
        step: 32,
        global_sample_count: 8_192,
        size_bytes: 16_384,
        storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
        content_hash: "sha256:ckpt-1".to_string(),
        artifact_manifest_id: Some("ckpt-1-manifest".to_string()),
        storage_tier: Some(ArtifactTier::Hot),
        parallelism_layout: Some(ParallelismLayout {
            data_parallel_degree: 2,
            tensor_parallel_degree: 2,
            pipeline_parallel_degree: 1,
            context_parallel_degree: 1,
            expert_parallel_degree: 1,
        }),
        restore_compatibility: Some(CheckpointRestoreCompatibility {
            reshape_allowed: true,
            supports_tensor_parallel_resize: true,
            supports_pipeline_parallel_resize: false,
            supports_context_parallel_resize: false,
            supports_expert_parallel_resize: false,
        }),
        created_at: "2026-07-02T09:00:00Z".to_string(),
    }
}

fn trainer_component(
    component_id: &str,
    artifact_kind: ArtifactKind,
    format: ArtifactFormat,
    role: Option<RoleKind>,
    shard_key: Option<String>,
    size_bytes: u64,
) -> TrainerStateComponent {
    TrainerStateComponent {
        component_id: component_id.to_string(),
        artifact_kind,
        format,
        role,
        shard_key,
        size_bytes,
        checksum: ArtifactChecksum {
            algorithm: IntegrityAlgorithm::Sha256,
            value: format!("sha256:{component_id}"),
        },
        storage_uri: format!("s3://zipml/artifacts/{component_id}"),
    }
}

fn asset(
    relative_path: &str,
    asset_kind: HuggingFaceAssetKind,
    size_bytes: u64,
) -> HuggingFaceAsset {
    HuggingFaceAsset {
        relative_path: relative_path.to_string(),
        asset_kind,
        format: ArtifactFormat::Safetensors,
        size_bytes,
        checksum: ArtifactChecksum {
            algorithm: IntegrityAlgorithm::Sha256,
            value: format!("sha256:{relative_path}"),
        },
    }
}
