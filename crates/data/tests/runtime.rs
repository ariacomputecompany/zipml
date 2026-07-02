use data::{
    CurriculumBuildRequest, DataIngestionRuntime, DatasetVersionRequest, HardNegativeMiningPolicy,
    InMemoryCorpusCatalog, RawTrajectory, RepositoryExample, RepositoryIngestionRequest,
    SyntheticCorpusGenerationRequest, TeacherOrchestrationSpec, TrajectoryIngestionRequest,
    TrajectoryTurn,
};
use shared::{
    CorpusSourceKind, CounterexampleKind, CurriculumStrategy, HardNegativeViolationKind,
    TeacherInferenceMode, TrajectoryQualityLabel, WorkloadKind,
};

fn runtime() -> DataIngestionRuntime<InMemoryCorpusCatalog> {
    DataIngestionRuntime::new(
        InMemoryCorpusCatalog::default(),
        HardNegativeMiningPolicy::default(),
    )
}

#[test]
fn repository_ingestion_materializes_lineage_and_hard_negatives() {
    let mut runtime = runtime();
    let report = runtime
        .ingest_repository(RepositoryIngestionRequest {
            source_id: "repo-source".to_string(),
            dataset_id: "agent-train".to_string(),
            source_kind: CorpusSourceKind::PublicRepository,
            source_uri: "https://github.com/example/repo".to_string(),
            source_revision: "abc1234".to_string(),
            license_label: "apache-2.0".to_string(),
            attribution: "example/repo".to_string(),
            examples: vec![
                RepositoryExample {
                    sample_id: "good".to_string(),
                    task_category: "bugfix".to_string(),
                    language: "rust".to_string(),
                    instruction: "Fix the failing parser".to_string(),
                    response: "Patched parser and added tests".to_string(),
                    changed_paths: vec!["src/parser.rs".to_string(), "tests/parser.rs".to_string()],
                    tool_call_count: 2,
                    token_count: 900,
                    failure_tags: Vec::new(),
                    difficulty_hint: Some(40),
                },
                RepositoryExample {
                    sample_id: "bad".to_string(),
                    task_category: "bugfix".to_string(),
                    language: "rust".to_string(),
                    instruction: "Fix the failing parser".to_string(),
                    response: "Reported success without running tests".to_string(),
                    changed_paths: vec!["src/parser.rs".to_string()],
                    tool_call_count: 1,
                    token_count: 720,
                    failure_tags: vec!["false_finish".to_string(), "wrong_tool".to_string()],
                    difficulty_hint: Some(18),
                },
            ],
            created_at: "2026-07-02T00:00:00Z".to_string(),
        })
        .expect("ingest repository");

    let catalog = runtime.catalog();
    assert_eq!(catalog.sources.len(), 1);
    assert_eq!(catalog.trajectories.len(), 2);
    assert_eq!(catalog.lineage_records.len(), 2);
    assert_eq!(catalog.hard_negatives.len(), 1);
    assert_eq!(catalog.counterexamples.len(), 1);
    assert_eq!(report.hard_negative_ids.len(), 1);
    assert_eq!(report.counterexample_ids.len(), 1);
    assert_eq!(
        catalog.hard_negatives[0].violation_kind,
        HardNegativeViolationKind::FalseFinish
    );
    assert_eq!(
        catalog.counterexamples[0].counterexample_kind,
        CounterexampleKind::FalseFinish
    );
    assert_eq!(
        catalog.trajectories[1].quality_label,
        TrajectoryQualityLabel::HardNegative
    );
}

#[test]
fn synthetic_trajectory_ingestion_tracks_teacher_runs() {
    let mut runtime = runtime();
    let report = runtime
        .ingest_trajectories(TrajectoryIngestionRequest {
            source_id: "synthetic-source".to_string(),
            dataset_id: "agent-synth".to_string(),
            source_kind: CorpusSourceKind::SyntheticTrajectory,
            source_uri: "s3://zipml/synthetic/source.jsonl".to_string(),
            source_revision: "teacher-pass-4".to_string(),
            license_label: "internal-generated".to_string(),
            attribution: "teacher-v2".to_string(),
            teacher: Some(TeacherOrchestrationSpec {
                teacher_run_id: "teacher-run-1".to_string(),
                teacher_model_version_id: "teacher-v2".to_string(),
                inference_mode: TeacherInferenceMode::ToolReflection,
                prompt_contract_id: "prompt-contract-4".to_string(),
                decoding_profile: "det-json".to_string(),
                trace_uri: "s3://zipml/teacher/teacher-run-1.trace".to_string(),
            }),
            trajectories: vec![RawTrajectory {
                sample_id: "traj-1".to_string(),
                task_category: "refactor".to_string(),
                language: "rust".to_string(),
                turns: vec![
                    TrajectoryTurn {
                        role: "user".to_string(),
                        content: "Refactor command parsing".to_string(),
                        tool_name: None,
                        token_count: 120,
                    },
                    TrajectoryTurn {
                        role: "assistant".to_string(),
                        content: "Applied parser split".to_string(),
                        tool_name: Some("apply_patch".to_string()),
                        token_count: 260,
                    },
                ],
                tool_call_count: None,
                token_count: None,
                failure_tags: Vec::new(),
                difficulty_hint: Some(33),
                quality_hint: None,
                storage_uri: None,
            }],
            created_at: "2026-07-02T00:10:00Z".to_string(),
        })
        .expect("ingest trajectories");

    let catalog = runtime.catalog();
    assert_eq!(report.teacher_run_id.as_deref(), Some("teacher-run-1"));
    assert_eq!(catalog.teacher_runs.len(), 1);
    assert_eq!(catalog.lineage_records.len(), 1);
    assert_eq!(report.counterexample_ids.len(), 0);
    assert_eq!(
        catalog.lineage_records[0].teacher_run_id.as_deref(),
        Some("teacher-run-1")
    );
    assert_eq!(
        catalog.trajectories[0].quality_label,
        TrajectoryQualityLabel::Synthetic
    );
}

#[test]
fn curriculum_build_is_reproducible_and_stage_oriented() {
    let mut runtime = runtime();
    runtime
        .ingest_repository(RepositoryIngestionRequest {
            source_id: "repo-source".to_string(),
            dataset_id: "agent-train".to_string(),
            source_kind: CorpusSourceKind::LocalRepository,
            source_uri: "file:///workspace/repo".to_string(),
            source_revision: "worktree".to_string(),
            license_label: "proprietary".to_string(),
            attribution: "workspace".to_string(),
            examples: vec![
                RepositoryExample {
                    sample_id: "a".to_string(),
                    task_category: "bugfix".to_string(),
                    language: "rust".to_string(),
                    instruction: "A".to_string(),
                    response: "A+".to_string(),
                    changed_paths: vec!["src/a.rs".to_string()],
                    tool_call_count: 1,
                    token_count: 256,
                    failure_tags: Vec::new(),
                    difficulty_hint: Some(12),
                },
                RepositoryExample {
                    sample_id: "b".to_string(),
                    task_category: "bugfix".to_string(),
                    language: "rust".to_string(),
                    instruction: "B".to_string(),
                    response: "B+".to_string(),
                    changed_paths: vec!["src/b.rs".to_string()],
                    tool_call_count: 2,
                    token_count: 512,
                    failure_tags: vec!["wrong_tool".to_string()],
                    difficulty_hint: Some(22),
                },
                RepositoryExample {
                    sample_id: "c".to_string(),
                    task_category: "bugfix".to_string(),
                    language: "rust".to_string(),
                    instruction: "C".to_string(),
                    response: "C+".to_string(),
                    changed_paths: vec!["src/c.rs".to_string()],
                    tool_call_count: 3,
                    token_count: 768,
                    failure_tags: Vec::new(),
                    difficulty_hint: Some(31),
                },
            ],
            created_at: "2026-07-02T00:20:00Z".to_string(),
        })
        .expect("seed catalog");

    let report_a = runtime
        .build_curriculum(CurriculumBuildRequest {
            curriculum_id: "curriculum-a".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            strategy: CurriculumStrategy::InterleaveHardNegatives,
            source_dataset_ids: vec!["agent-train".to_string()],
            seed: 17,
            stage_size: 2,
            created_at: "2026-07-02T00:21:00Z".to_string(),
        })
        .expect("build curriculum");
    let report_b = runtime
        .build_curriculum(CurriculumBuildRequest {
            curriculum_id: "curriculum-b".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            strategy: CurriculumStrategy::InterleaveHardNegatives,
            source_dataset_ids: vec!["agent-train".to_string()],
            seed: 17,
            stage_size: 2,
            created_at: "2026-07-02T00:21:00Z".to_string(),
        })
        .expect("build reproducible curriculum");

    let catalog = runtime.catalog();
    assert_eq!(report_a.trajectory_ids, report_b.trajectory_ids);
    assert_eq!(catalog.curricula.len(), 2);
    assert_eq!(catalog.curriculum_stages.len(), 4);
    assert_eq!(report_a.stage_ids.len(), 2);
}

#[test]
fn synthetic_generation_and_dataset_versioning_are_reproducible() {
    let mut runtime = runtime();
    let report_a = runtime
        .generate_synthetic_corpus(SyntheticCorpusGenerationRequest {
            source_id: "synthetic-source".to_string(),
            dataset_id: "agent-synth".to_string(),
            source_uri: "s3://zipml/synthetic/source.jsonl".to_string(),
            source_revision: "teacher-pass-4".to_string(),
            license_label: "internal-generated".to_string(),
            attribution: "teacher-v2".to_string(),
            teacher: TeacherOrchestrationSpec {
                teacher_run_id: "teacher-run-2".to_string(),
                teacher_model_version_id: "teacher-v2".to_string(),
                inference_mode: TeacherInferenceMode::SelfCorrection,
                prompt_contract_id: "prompt-contract-5".to_string(),
                decoding_profile: "det-json".to_string(),
                trace_uri: "s3://zipml/teacher/teacher-run-2.trace".to_string(),
            },
            trajectories: vec![
                RawTrajectory {
                    sample_id: "traj-a".to_string(),
                    task_category: "Refactor".to_string(),
                    language: "Rust".to_string(),
                    turns: vec![
                        TrajectoryTurn {
                            role: "user".to_string(),
                            content: "Refactor the parser".to_string(),
                            tool_name: None,
                            token_count: 100,
                        },
                        TrajectoryTurn {
                            role: "assistant".to_string(),
                            content: "Applied safe refactor".to_string(),
                            tool_name: Some("apply_patch".to_string()),
                            token_count: 180,
                        },
                    ],
                    tool_call_count: None,
                    token_count: None,
                    failure_tags: Vec::new(),
                    difficulty_hint: Some(25),
                    quality_hint: None,
                    storage_uri: None,
                },
                RawTrajectory {
                    sample_id: "traj-b".to_string(),
                    task_category: "refactor".to_string(),
                    language: "rust".to_string(),
                    turns: vec![
                        TrajectoryTurn {
                            role: "user".to_string(),
                            content: "Refactor the parser".to_string(),
                            tool_name: None,
                            token_count: 100,
                        },
                        TrajectoryTurn {
                            role: "assistant".to_string(),
                            content: "Claimed it was done without verification".to_string(),
                            tool_name: Some("shell".to_string()),
                            token_count: 160,
                        },
                    ],
                    tool_call_count: None,
                    token_count: None,
                    failure_tags: vec!["false_finish".to_string()],
                    difficulty_hint: Some(11),
                    quality_hint: None,
                    storage_uri: None,
                },
            ],
            dataset_version_id: "dataset-version-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            created_at: "2026-07-02T00:30:00Z".to_string(),
        })
        .expect("generate synthetic corpus");
    let report_b = runtime
        .publish_dataset_version(DatasetVersionRequest {
            dataset_version_id: "dataset-version-2".to_string(),
            dataset_id: "agent-synth".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            created_at: "2026-07-02T00:30:00Z".to_string(),
        })
        .expect("publish dataset version");

    let catalog = runtime.catalog();
    assert_eq!(
        report_a.ingestion.teacher_run_id.as_deref(),
        Some("teacher-run-2")
    );
    assert_eq!(
        report_a.dataset_version.trajectory_ids,
        report_b.trajectory_ids
    );
    assert_eq!(report_a.dataset_version.counterexample_ids.len(), 1);
    assert_eq!(report_a.dataset_version.hard_negative_ids.len(), 1);
    assert_eq!(catalog.dataset_versions.len(), 2);
    assert_eq!(report_a.dataset_version.content_hash, report_b.content_hash);
}

#[test]
fn public_repository_ingestion_rejects_invalid_uri_and_paths() {
    let mut runtime = runtime();
    let error = runtime
        .ingest_repository(RepositoryIngestionRequest {
            source_id: "repo-source".to_string(),
            dataset_id: "agent-train".to_string(),
            source_kind: CorpusSourceKind::PublicRepository,
            source_uri: "git@github.com:example/repo.git".to_string(),
            source_revision: "abc1234".to_string(),
            license_label: "apache-2.0".to_string(),
            attribution: "example/repo".to_string(),
            examples: vec![RepositoryExample {
                sample_id: "bad".to_string(),
                task_category: "bugfix".to_string(),
                language: "rust".to_string(),
                instruction: "Fix".to_string(),
                response: "Done".to_string(),
                changed_paths: vec!["../secrets.txt".to_string()],
                tool_call_count: 1,
                token_count: 32,
                failure_tags: Vec::new(),
                difficulty_hint: None,
            }],
            created_at: "2026-07-02T00:40:00Z".to_string(),
        })
        .expect_err("invalid source should fail");

    assert!(format!("{error}").contains("https URI"));
}
