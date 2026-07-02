use shared::{
    CorpusSourceKind, CurriculumStrategy, HardNegativeViolationKind, TeacherInferenceMode,
    TrajectoryQualityLabel, WorkloadKind,
};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DataRuntimeError {
    #[error("source {source_id} has no examples to ingest")]
    EmptySource { source_id: String },
    #[error("source {source_id} uses kind {actual:?} but expected one of {expected}")]
    InvalidSourceKind {
        source_id: String,
        expected: &'static str,
        actual: CorpusSourceKind,
    },
    #[error("teacher run {teacher_run_id} requires a synthetic source kind")]
    TeacherRequiresSyntheticSource { teacher_run_id: String },
    #[error("curriculum {curriculum_id} requires a positive stage size")]
    InvalidStageSize { curriculum_id: String },
    #[error("curriculum {curriculum_id} matched no trajectories")]
    EmptyCurriculum { curriculum_id: String },
    #[error("public repository source {source_id} must use an https URI")]
    InvalidPublicRepositoryUri { source_id: String },
    #[error("source {source_id} requires non-empty license and attribution")]
    MissingAttribution { source_id: String },
    #[error("repository sample {sample_id} requires at least one normalized changed path")]
    InvalidChangedPaths { sample_id: String },
    #[error("trajectory sample {sample_id} requires at least one non-empty turn")]
    InvalidTrajectoryTurns { sample_id: String },
    #[error("dataset {dataset_id} has no trajectories to snapshot")]
    EmptyDatasetVersion { dataset_id: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeacherOrchestrationSpec {
    pub teacher_run_id: String,
    pub teacher_model_version_id: String,
    pub inference_mode: TeacherInferenceMode,
    pub prompt_contract_id: String,
    pub decoding_profile: String,
    pub trace_uri: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepositoryExample {
    pub sample_id: String,
    pub task_category: String,
    pub language: String,
    pub instruction: String,
    pub response: String,
    pub changed_paths: Vec<String>,
    pub tool_call_count: u32,
    pub token_count: u64,
    pub failure_tags: Vec<String>,
    pub difficulty_hint: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepositoryIngestionRequest {
    pub source_id: String,
    pub dataset_id: String,
    pub source_kind: CorpusSourceKind,
    pub source_uri: String,
    pub source_revision: String,
    pub license_label: String,
    pub attribution: String,
    pub examples: Vec<RepositoryExample>,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectoryTurn {
    pub role: String,
    pub content: String,
    pub tool_name: Option<String>,
    pub token_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawTrajectory {
    pub sample_id: String,
    pub task_category: String,
    pub language: String,
    pub turns: Vec<TrajectoryTurn>,
    pub tool_call_count: Option<u32>,
    pub token_count: Option<u64>,
    pub failure_tags: Vec<String>,
    pub difficulty_hint: Option<u32>,
    pub quality_hint: Option<TrajectoryQualityLabel>,
    pub storage_uri: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectoryIngestionRequest {
    pub source_id: String,
    pub dataset_id: String,
    pub source_kind: CorpusSourceKind,
    pub source_uri: String,
    pub source_revision: String,
    pub license_label: String,
    pub attribution: String,
    pub teacher: Option<TeacherOrchestrationSpec>,
    pub trajectories: Vec<RawTrajectory>,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardNegativeMiningPolicy {
    pub violation_priority: Vec<HardNegativeViolationKind>,
    pub minimum_margin: i32,
}

impl Default for HardNegativeMiningPolicy {
    fn default() -> Self {
        Self {
            violation_priority: vec![
                HardNegativeViolationKind::FalseFinish,
                HardNegativeViolationKind::WrongTool,
                HardNegativeViolationKind::SchemaViolation,
                HardNegativeViolationKind::RetrySpiral,
                HardNegativeViolationKind::UnsafeAction,
                HardNegativeViolationKind::Other,
            ],
            minimum_margin: 6,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestionReport {
    pub source_id: String,
    pub trajectory_ids: Vec<String>,
    pub hard_negative_ids: Vec<String>,
    pub counterexample_ids: Vec<String>,
    pub teacher_run_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CurriculumBuildRequest {
    pub curriculum_id: String,
    pub workload_kind: WorkloadKind,
    pub strategy: CurriculumStrategy,
    pub source_dataset_ids: Vec<String>,
    pub seed: u64,
    pub stage_size: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CurriculumBuildReport {
    pub curriculum_id: String,
    pub stage_ids: Vec<String>,
    pub trajectory_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetVersionRequest {
    pub dataset_version_id: String,
    pub dataset_id: String,
    pub workload_kind: WorkloadKind,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetVersionReport {
    pub dataset_version_id: String,
    pub dataset_id: String,
    pub trajectory_ids: Vec<String>,
    pub hard_negative_ids: Vec<String>,
    pub counterexample_ids: Vec<String>,
    pub content_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticCorpusGenerationRequest {
    pub source_id: String,
    pub dataset_id: String,
    pub source_uri: String,
    pub source_revision: String,
    pub license_label: String,
    pub attribution: String,
    pub teacher: TeacherOrchestrationSpec,
    pub trajectories: Vec<RawTrajectory>,
    pub dataset_version_id: String,
    pub workload_kind: WorkloadKind,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticCorpusGenerationReport {
    pub ingestion: IngestionReport,
    pub dataset_version: DatasetVersionReport,
}
