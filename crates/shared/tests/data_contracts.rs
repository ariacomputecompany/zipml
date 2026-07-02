use shared::{
    canonical_schema_manifest, CorpusSource, CorpusSourceKind, CorpusSourceRecord,
    CorpusTransformKind, CounterexampleKind, CounterexamplePair, CounterexamplePairRecord,
    CurriculumSnapshot, CurriculumSnapshotRecord, CurriculumStage, CurriculumStageRecord,
    CurriculumStrategy, DataArtifactKind, DataCursorKind, DataLeaseState, DataRequeueReason,
    DataRetentionPolicy, DataRetentionPolicyKind, DatasetLineageRecord, DatasetLineageRecordRow,
    DatasetProgressCursor, DatasetProgressCursorRecord, DatasetShardLease, DatasetShardLeaseRecord,
    DatasetShardManifest, DatasetShardManifestRecord, DatasetShardState, DatasetVersionSnapshot,
    DatasetVersionSnapshotRecord, HardNegativeRecord, HardNegativeRecordRow,
    HardNegativeViolationKind, NormalizedTrajectory, NormalizedTrajectoryRecord, ReplayDedupRecord,
    ReplayDedupRecordRow, ReplayDedupScope, ReplayIntegrityStatus, ReplayTrace, ReplayTraceIndex,
    ReplayTraceIndexRecord, ReplayTraceIngestion, ReplayTraceIngestionRecord, ReplayTraceState,
    ReplayVersionFilter, RoleKind, TeacherInferenceMode, TeacherOrchestrationRun,
    TeacherOrchestrationRunRecord, TrajectoryQualityLabel, WorkloadKind,
};

fn sample_replay_trace() -> ReplayTrace {
    ReplayTrace {
        replay_trace_id: "replay-1".to_string(),
        job_id: "job-rl-1".to_string(),
        rollout_session_id: "rollout-7".to_string(),
        actor_model_version_id: "policy-v3".to_string(),
        reference_model_version_id: Some("policy-ref-v2".to_string()),
        reward_model_version_id: Some("reward-v5".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        rollout_engine_id: "actor-engine".to_string(),
        rollout_backend: "zipml-rollout-test-fixture".to_string(),
        rollout_backend_version: "0.1.0".to_string(),
        precision_recipe: "bf16".to_string(),
        determinism_mode: shared::RolloutDeterminismMode::Deterministic,
        max_logprob_drift_micros: 0,
        parity_mitigation: shared::RolloutParityMitigation::Reject,
        routing_provenance: shared::RolloutRoutingProvenance {
            routing_family: Some("moe_top2".to_string()),
            routing_artifact_id: Some("route-artifact-1".to_string()),
            router_contract_hash: Some("router-contract-hash".to_string()),
            expert_count: Some(16),
        },
        sample_count: 512,
        token_count: 98_304,
        storage_uri: "s3://zipml/replay/replay-1.jsonl".to_string(),
        content_hash: "sha256:abc123".to_string(),
        created_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

#[test]
fn replay_version_filter_matches_expected_versions() {
    let trace = sample_replay_trace();
    let filter = ReplayVersionFilter {
        actor_model_version_id: Some("policy-v3".to_string()),
        reference_model_version_id: Some("policy-ref-v2".to_string()),
        reward_model_version_id: Some("reward-v5".to_string()),
    };

    assert!(filter.matches(&trace));

    let stale_filter = ReplayVersionFilter {
        actor_model_version_id: Some("policy-v2".to_string()),
        reference_model_version_id: Some("policy-ref-v2".to_string()),
        reward_model_version_id: None,
    };

    assert!(!stale_filter.matches(&trace));
}

#[test]
fn dataset_lease_and_cursor_preserve_partial_consumption_and_requeue_state() {
    let manifest = DatasetShardManifest {
        manifest_id: "manifest-1".to_string(),
        dataset_shard_id: "dataset-shard-1".to_string(),
        dataset_id: "alpaca-clean".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        split: "train".to_string(),
        format: "jsonl".to_string(),
        manifest_version: 3,
        sample_count: 10_000,
        size_bytes: 2_048_000,
        sample_offset_start: 0,
        sample_offset_end: 9_999,
        content_hash: "sha256:dataset".to_string(),
        ordering_fingerprint: "ordered:seed-11".to_string(),
        schema_digest: "schema:v1".to_string(),
        storage_uri: "s3://zipml/datasets/alpaca-clean/train-0001.jsonl".to_string(),
        created_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let lease = DatasetShardLease {
        lease_id: "lease-1".to_string(),
        dataset_shard_id: manifest.dataset_shard_id.clone(),
        job_id: "job-sft-1".to_string(),
        session_id: "session-1".to_string(),
        assignment_id: "assignment-1".to_string(),
        owner_device_id: "device-7".to_string(),
        owner_role: RoleKind::Learner,
        state: DataLeaseState::Requeued,
        lease_epoch: 2,
        cursor_id: Some("cursor-1".to_string()),
        lease_expires_at: Some("2026-07-01T00:10:00Z".to_string()),
        last_heartbeat_at: Some("2026-07-01T00:09:30Z".to_string()),
        requeue_reason: Some(DataRequeueReason::WorkerLost),
        requeue_count: 1,
        updated_at: "2026-07-01T00:10:01Z".to_string(),
    };
    let cursor = DatasetProgressCursor {
        cursor_id: "cursor-1".to_string(),
        dataset_shard_id: manifest.dataset_shard_id.clone(),
        job_id: "job-sft-1".to_string(),
        session_id: "session-1".to_string(),
        assignment_id: "assignment-1".to_string(),
        owner_device_id: "device-7".to_string(),
        state: DatasetShardState::Requeued,
        cursor_kind: DataCursorKind::SampleOffset,
        next_sample_offset: 320,
        consumed_samples: 320,
        consumed_bytes: 65_536,
        completed_epochs: 0,
        last_sample_key: Some("example-00319".to_string()),
        updated_at: "2026-07-01T00:10:01Z".to_string(),
        completed_at: None,
    };

    let persisted_manifest = serde_json::from_value::<DatasetShardManifestRecord>(
        serde_json::to_value(&manifest).expect("serialize manifest"),
    )
    .expect("deserialize manifest record");
    let persisted_lease = serde_json::from_value::<DatasetShardLeaseRecord>(
        serde_json::to_value(&lease).expect("serialize lease"),
    )
    .expect("deserialize lease record");
    let persisted_cursor = serde_json::from_value::<DatasetProgressCursorRecord>(
        serde_json::to_value(&cursor).expect("serialize cursor"),
    )
    .expect("deserialize cursor record");

    assert_eq!(persisted_manifest.sample_count, 10_000);
    assert_eq!(
        persisted_lease.requeue_reason,
        Some(DataRequeueReason::WorkerLost)
    );
    assert_eq!(persisted_cursor.next_sample_offset, 320);
    assert_eq!(persisted_cursor.state, DatasetShardState::Requeued);
}

#[test]
fn replay_ingestion_index_and_dedup_preserve_corruption_and_retention_state() {
    let trace = sample_replay_trace();
    let ingestion = ReplayTraceIngestion {
        ingestion_id: "ingest-1".to_string(),
        replay_trace_id: trace.replay_trace_id.clone(),
        job_id: trace.job_id.clone(),
        state: ReplayTraceState::Quarantined,
        integrity_status: ReplayIntegrityStatus::Corrupt,
        sample_count: trace.sample_count,
        token_count: trace.token_count,
        actor_model_version_id: trace.actor_model_version_id.clone(),
        reference_model_version_id: trace.reference_model_version_id.clone(),
        reward_model_version_id: trace.reward_model_version_id.clone(),
        content_hash: trace.content_hash.clone(),
        storage_uri: trace.storage_uri.clone(),
        indexed_at: None,
        created_at: "2026-07-01T00:01:00Z".to_string(),
        updated_at: "2026-07-01T00:02:00Z".to_string(),
    };
    let index = ReplayTraceIndex {
        index_id: "index-1".to_string(),
        replay_trace_id: trace.replay_trace_id.clone(),
        job_id: trace.job_id.clone(),
        state: ReplayTraceState::Ready,
        integrity_status: ReplayIntegrityStatus::Verified,
        actor_model_version_id: trace.actor_model_version_id.clone(),
        reference_model_version_id: trace.reference_model_version_id.clone(),
        reward_model_version_id: trace.reward_model_version_id.clone(),
        sample_count: trace.sample_count,
        token_count: trace.token_count,
        content_hash: trace.content_hash.clone(),
        dedup_key: "job-rl-1:policy-v3:sha256:abc123".to_string(),
        created_at: "2026-07-01T00:03:00Z".to_string(),
    };
    let dedup = ReplayDedupRecord {
        dedup_id: "dedup-1".to_string(),
        replay_trace_id: trace.replay_trace_id.clone(),
        scope: ReplayDedupScope::PolicyScoped,
        dedup_key: index.dedup_key.clone(),
        canonical_replay_trace_id: trace.replay_trace_id.clone(),
        status: "canonical".to_string(),
        created_at: "2026-07-01T00:03:00Z".to_string(),
    };
    let retention = DataRetentionPolicy {
        retention_id: "retain-1".to_string(),
        artifact_kind: DataArtifactKind::ReplayTrace,
        artifact_id: trace.replay_trace_id.clone(),
        policy_kind: DataRetentionPolicyKind::RetainUntilCheckpoint,
        retain_until: Some("2026-07-15T00:00:00Z".to_string()),
        protect_from_cleanup: true,
        updated_at: "2026-07-01T00:04:00Z".to_string(),
    };

    let persisted_ingestion = serde_json::from_value::<ReplayTraceIngestionRecord>(
        serde_json::to_value(&ingestion).expect("serialize ingestion"),
    )
    .expect("deserialize ingestion record");
    let persisted_index = serde_json::from_value::<ReplayTraceIndexRecord>(
        serde_json::to_value(&index).expect("serialize index"),
    )
    .expect("deserialize index record");
    let persisted_dedup = serde_json::from_value::<ReplayDedupRecordRow>(
        serde_json::to_value(&dedup).expect("serialize dedup"),
    )
    .expect("deserialize dedup record");

    assert_eq!(
        persisted_ingestion.integrity_status,
        ReplayIntegrityStatus::Corrupt
    );
    assert_eq!(
        persisted_index.dedup_key,
        "job-rl-1:policy-v3:sha256:abc123"
    );
    assert_eq!(persisted_dedup.scope, ReplayDedupScope::PolicyScoped);

    let retention_json = serde_json::to_value(&retention).expect("serialize retention");
    assert_eq!(retention_json["policy_kind"], "retain_until_checkpoint");
    assert_eq!(retention_json["protect_from_cleanup"], true);
}

#[test]
fn corpus_lineage_curriculum_and_teacher_records_round_trip() {
    let source = CorpusSource {
        source_id: "source-1".to_string(),
        dataset_id: "agent-train".to_string(),
        source_kind: CorpusSourceKind::PublicRepository,
        source_uri: "https://github.com/example/repo".to_string(),
        source_revision: "3f1ac0d".to_string(),
        content_hash: "fnv1a:repo".to_string(),
        license_label: "apache-2.0".to_string(),
        attribution: "example/repo".to_string(),
        created_at: "2026-07-01T00:00:00Z".to_string(),
    };
    let teacher = TeacherOrchestrationRun {
        teacher_run_id: "teacher-1".to_string(),
        dataset_id: "agent-train".to_string(),
        source_id: source.source_id.clone(),
        teacher_model_version_id: "teacher-v2".to_string(),
        inference_mode: TeacherInferenceMode::ToolReflection,
        prompt_contract_id: "prompt-v4".to_string(),
        decoding_profile: "deterministic-json".to_string(),
        sample_count: 24,
        token_count: 12_288,
        trace_uri: "s3://zipml/teacher/teacher-1.jsonl".to_string(),
        created_at: "2026-07-01T00:00:01Z".to_string(),
    };
    let trajectory = NormalizedTrajectory {
        trajectory_id: "traj-1".to_string(),
        dataset_id: "agent-train".to_string(),
        source_id: source.source_id.clone(),
        source_kind: source.source_kind,
        quality_label: TrajectoryQualityLabel::HardNegative,
        task_category: "bugfix".to_string(),
        language: "rust".to_string(),
        turn_count: 6,
        tool_call_count: 3,
        token_count: 2_048,
        difficulty_score: 71,
        failure_tags: vec!["wrong_tool".to_string(), "false_finish".to_string()],
        lineage_id: "lineage-1".to_string(),
        content_hash: "fnv1a:traj".to_string(),
        storage_uri: "s3://zipml/corpus/traj-1.jsonl".to_string(),
        created_at: "2026-07-01T00:00:02Z".to_string(),
    };
    let lineage = DatasetLineageRecord {
        lineage_id: trajectory.lineage_id.clone(),
        dataset_id: trajectory.dataset_id.clone(),
        dataset_shard_id: None,
        source_id: source.source_id.clone(),
        source_kind: source.source_kind,
        trajectory_id: Some(trajectory.trajectory_id.clone()),
        teacher_run_id: Some(teacher.teacher_run_id.clone()),
        transform_kind: CorpusTransformKind::TeacherSynthesis,
        transform_fingerprint: "fnv1a:transform".to_string(),
        content_hash: "fnv1a:lineage".to_string(),
        created_at: "2026-07-01T00:00:03Z".to_string(),
    };
    let hard_negative = HardNegativeRecord {
        hard_negative_id: "hn-1".to_string(),
        dataset_id: trajectory.dataset_id.clone(),
        anchor_trajectory_id: "traj-anchor".to_string(),
        negative_trajectory_id: trajectory.trajectory_id.clone(),
        violation_kind: HardNegativeViolationKind::WrongTool,
        mining_strategy: "category_margin".to_string(),
        score_margin: 18,
        created_at: "2026-07-01T00:00:04Z".to_string(),
    };
    let counterexample = CounterexamplePair {
        counterexample_id: "cx-1".to_string(),
        dataset_id: trajectory.dataset_id.clone(),
        positive_trajectory_id: "traj-anchor".to_string(),
        negative_trajectory_id: trajectory.trajectory_id.clone(),
        counterexample_kind: CounterexampleKind::WrongTool,
        score_margin: 18,
        created_at: "2026-07-01T00:00:04Z".to_string(),
    };
    let curriculum = CurriculumSnapshot {
        curriculum_id: "curriculum-1".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        strategy: CurriculumStrategy::InterleaveHardNegatives,
        source_dataset_ids: vec!["agent-train".to_string()],
        seed: 99,
        stage_count: 2,
        materialized_sample_count: 24,
        hard_negative_count: 4,
        content_hash: "fnv1a:curriculum".to_string(),
        created_at: "2026-07-01T00:00:05Z".to_string(),
    };
    let stage = CurriculumStage {
        stage_id: "curriculum-1:0".to_string(),
        curriculum_id: curriculum.curriculum_id.clone(),
        stage_index: 0,
        dataset_id: "agent-train".to_string(),
        minimum_difficulty: 12,
        maximum_difficulty: 32,
        sample_budget: 12,
        hard_negative_ratio_bps: 2500,
        trajectory_ids: vec!["traj-0".to_string(), trajectory.trajectory_id.clone()],
    };
    let dataset_version = DatasetVersionSnapshot {
        dataset_version_id: "dataset-version-1".to_string(),
        dataset_id: "agent-train".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        source_ids: vec![source.source_id.clone()],
        teacher_run_ids: vec![teacher.teacher_run_id.clone()],
        trajectory_ids: vec![trajectory.trajectory_id.clone()],
        hard_negative_ids: vec![hard_negative.hard_negative_id.clone()],
        counterexample_ids: vec![counterexample.counterexample_id.clone()],
        sample_count: 1,
        token_count: 2_048,
        content_hash: "fnv1a:dataset-version".to_string(),
        created_at: "2026-07-01T00:00:06Z".to_string(),
    };

    let persisted_source = serde_json::from_value::<CorpusSourceRecord>(
        serde_json::to_value(&source).expect("serialize source"),
    )
    .expect("deserialize source");
    let persisted_teacher = serde_json::from_value::<TeacherOrchestrationRunRecord>(
        serde_json::to_value(&teacher).expect("serialize teacher"),
    )
    .expect("deserialize teacher");
    let persisted_trajectory = serde_json::from_value::<NormalizedTrajectoryRecord>(
        serde_json::to_value(&trajectory).expect("serialize trajectory"),
    )
    .expect("deserialize trajectory");
    let persisted_lineage = serde_json::from_value::<DatasetLineageRecordRow>(
        serde_json::to_value(&lineage).expect("serialize lineage"),
    )
    .expect("deserialize lineage");
    let persisted_hard_negative = serde_json::from_value::<HardNegativeRecordRow>(
        serde_json::to_value(&hard_negative).expect("serialize hard negative"),
    )
    .expect("deserialize hard negative");
    let persisted_counterexample = serde_json::from_value::<CounterexamplePairRecord>(
        serde_json::to_value(&counterexample).expect("serialize counterexample"),
    )
    .expect("deserialize counterexample");
    let persisted_curriculum = serde_json::from_value::<CurriculumSnapshotRecord>(
        serde_json::to_value(&curriculum).expect("serialize curriculum"),
    )
    .expect("deserialize curriculum");
    let persisted_stage = serde_json::from_value::<CurriculumStageRecord>(
        serde_json::to_value(&stage).expect("serialize stage"),
    )
    .expect("deserialize stage");
    let persisted_dataset_version = serde_json::from_value::<DatasetVersionSnapshotRecord>(
        serde_json::to_value(&dataset_version).expect("serialize dataset version"),
    )
    .expect("deserialize dataset version");

    assert_eq!(
        persisted_source.source_kind,
        CorpusSourceKind::PublicRepository
    );
    assert_eq!(
        persisted_teacher.inference_mode,
        TeacherInferenceMode::ToolReflection
    );
    assert_eq!(
        persisted_trajectory.quality_label,
        TrajectoryQualityLabel::HardNegative
    );
    assert_eq!(
        persisted_lineage.transform_kind,
        CorpusTransformKind::TeacherSynthesis
    );
    assert_eq!(
        persisted_hard_negative.violation_kind,
        HardNegativeViolationKind::WrongTool
    );
    assert_eq!(
        persisted_counterexample.counterexample_kind,
        CounterexampleKind::WrongTool
    );
    assert_eq!(
        persisted_curriculum.strategy,
        CurriculumStrategy::InterleaveHardNegatives
    );
    assert_eq!(persisted_stage.trajectory_ids.len(), 2);
    assert_eq!(persisted_dataset_version.sample_count, 1);
    assert_eq!(persisted_dataset_version.counterexample_ids.len(), 1);
}

#[test]
fn canonical_schema_manifest_registers_dataset_and_replay_lifecycle_tables() {
    let schema = canonical_schema_manifest();
    let table_names: Vec<_> = schema
        .tables
        .iter()
        .map(|table| table.table_name.as_str())
        .collect();

    assert_eq!(schema.schema_version, 10);
    assert!(table_names.contains(&"dataset_shard_manifests"));
    assert!(table_names.contains(&"dataset_shard_leases"));
    assert!(table_names.contains(&"dataset_progress_cursors"));
    assert!(table_names.contains(&"replay_trace_ingestions"));
    assert!(table_names.contains(&"replay_trace_indexes"));
    assert!(table_names.contains(&"replay_dedup_records"));
    assert!(table_names.contains(&"data_retention_policies"));
    assert!(table_names.contains(&"corpus_sources"));
    assert!(table_names.contains(&"teacher_orchestration_runs"));
    assert!(table_names.contains(&"normalized_trajectories"));
    assert!(table_names.contains(&"dataset_lineage_records"));
    assert!(table_names.contains(&"hard_negative_records"));
    assert!(table_names.contains(&"counterexample_pairs"));
    assert!(table_names.contains(&"curriculum_snapshots"));
    assert!(table_names.contains(&"curriculum_stages"));
    assert!(table_names.contains(&"dataset_version_snapshots"));
    assert!(table_names.contains(&"environment_contracts"));
    assert!(table_names.contains(&"environment_workers"));
    assert!(table_names.contains(&"observation_action_bindings"));
    assert!(table_names.contains(&"simulation_telemetry"));
}
