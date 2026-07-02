use shared::{
    CorpusSourceKind, CorpusSourceRecord, CorpusTransformKind, CurriculumSnapshotRecord,
    CurriculumStageRecord, CurriculumStrategy, DatasetLineageRecordRow, HardNegativeRecordRow,
    HardNegativeViolationKind, NormalizedTrajectoryRecord, TeacherOrchestrationRunRecord,
    TrajectoryQualityLabel,
};

use crate::backend::{CorpusCatalog, InMemoryCorpusCatalog};
use crate::types::{
    CurriculumBuildReport, CurriculumBuildRequest, DataRuntimeError, HardNegativeMiningPolicy,
    IngestionReport, RawTrajectory, RepositoryExample, RepositoryIngestionRequest,
    TeacherOrchestrationSpec, TrajectoryIngestionRequest,
};

#[derive(Debug, Clone)]
pub struct DataIngestionRuntime<C = InMemoryCorpusCatalog> {
    catalog: C,
    hard_negative_policy: HardNegativeMiningPolicy,
}

impl Default for DataIngestionRuntime<InMemoryCorpusCatalog> {
    fn default() -> Self {
        Self {
            catalog: InMemoryCorpusCatalog::default(),
            hard_negative_policy: HardNegativeMiningPolicy::default(),
        }
    }
}

impl<C> DataIngestionRuntime<C> {
    pub fn new(catalog: C, hard_negative_policy: HardNegativeMiningPolicy) -> Self {
        Self {
            catalog,
            hard_negative_policy,
        }
    }

    pub fn catalog(&self) -> &C {
        &self.catalog
    }
}

impl<C> DataIngestionRuntime<C>
where
    C: CorpusCatalog + AsRef<InMemoryCorpusCatalog>,
{
    pub fn ingest_repository(
        &mut self,
        request: RepositoryIngestionRequest,
    ) -> Result<IngestionReport, DataRuntimeError> {
        if request.examples.is_empty() {
            return Err(DataRuntimeError::EmptySource {
                source_id: request.source_id,
            });
        }
        if !matches!(
            request.source_kind,
            CorpusSourceKind::LocalRepository | CorpusSourceKind::PublicRepository
        ) {
            return Err(DataRuntimeError::InvalidSourceKind {
                source_id: request.source_id,
                expected: "local_repository or public_repository",
                actual: request.source_kind,
            });
        }

        let source = build_source_record(
            &request.source_id,
            &request.dataset_id,
            request.source_kind,
            &request.source_uri,
            &request.source_revision,
            &request.license_label,
            &request.attribution,
            &request.created_at,
        );
        self.catalog.upsert_source(source.clone());

        let trajectories: Vec<_> = request
            .examples
            .iter()
            .map(|example| normalize_repository_example(example, &source, &request.created_at))
            .collect();
        let lineage: Vec<_> = trajectories
            .iter()
            .map(|trajectory| {
                build_lineage_record(trajectory, None, CorpusTransformKind::RepositoryImport)
            })
            .collect();
        let hard_negatives = mine_hard_negatives(
            &trajectories,
            &self.hard_negative_policy,
            &request.created_at,
        );

        for trajectory in &trajectories {
            self.catalog.upsert_trajectory(trajectory.clone());
        }
        for record in &lineage {
            self.catalog.upsert_lineage(record.clone());
        }
        for record in &hard_negatives {
            self.catalog.upsert_hard_negative(record.clone());
        }

        Ok(IngestionReport {
            source_id: source.source_id,
            trajectory_ids: trajectories
                .into_iter()
                .map(|trajectory| trajectory.trajectory_id)
                .collect(),
            hard_negative_ids: hard_negatives
                .into_iter()
                .map(|record| record.hard_negative_id)
                .collect(),
            teacher_run_id: None,
        })
    }

    pub fn ingest_trajectories(
        &mut self,
        request: TrajectoryIngestionRequest,
    ) -> Result<IngestionReport, DataRuntimeError> {
        if request.trajectories.is_empty() {
            return Err(DataRuntimeError::EmptySource {
                source_id: request.source_id,
            });
        }
        if matches!(
            request.source_kind,
            CorpusSourceKind::LocalRepository | CorpusSourceKind::PublicRepository
        ) {
            return Err(DataRuntimeError::InvalidSourceKind {
                source_id: request.source_id,
                expected: "human_trajectory, synthetic_trajectory, or replay_trace",
                actual: request.source_kind,
            });
        }
        if let Some(teacher) = &request.teacher {
            if request.source_kind != CorpusSourceKind::SyntheticTrajectory {
                return Err(DataRuntimeError::TeacherRequiresSyntheticSource {
                    teacher_run_id: teacher.teacher_run_id.clone(),
                });
            }
        }

        let source = build_source_record(
            &request.source_id,
            &request.dataset_id,
            request.source_kind,
            &request.source_uri,
            &request.source_revision,
            &request.license_label,
            &request.attribution,
            &request.created_at,
        );
        self.catalog.upsert_source(source.clone());

        let teacher_run = request.teacher.as_ref().map(|teacher| {
            build_teacher_run(
                teacher,
                &source,
                request.trajectories.len() as u64,
                request
                    .trajectories
                    .iter()
                    .map(trajectory_token_count)
                    .sum(),
                &request.created_at,
            )
        });

        if let Some(teacher_run) = &teacher_run {
            self.catalog.upsert_teacher_run(teacher_run.clone());
        }

        let transform_kind = if teacher_run.is_some() {
            CorpusTransformKind::TeacherSynthesis
        } else {
            CorpusTransformKind::TrajectoryNormalization
        };
        let trajectories: Vec<_> = request
            .trajectories
            .iter()
            .map(|trajectory| normalize_raw_trajectory(trajectory, &source, &request.created_at))
            .collect();
        let lineage: Vec<_> = trajectories
            .iter()
            .map(|trajectory| {
                build_lineage_record(
                    trajectory,
                    teacher_run
                        .as_ref()
                        .map(|record| record.teacher_run_id.as_str()),
                    transform_kind,
                )
            })
            .collect();
        let hard_negatives = mine_hard_negatives(
            &trajectories,
            &self.hard_negative_policy,
            &request.created_at,
        );

        for trajectory in &trajectories {
            self.catalog.upsert_trajectory(trajectory.clone());
        }
        for record in &lineage {
            self.catalog.upsert_lineage(record.clone());
        }
        for record in &hard_negatives {
            self.catalog.upsert_hard_negative(record.clone());
        }

        Ok(IngestionReport {
            source_id: source.source_id,
            trajectory_ids: trajectories
                .into_iter()
                .map(|trajectory| trajectory.trajectory_id)
                .collect(),
            hard_negative_ids: hard_negatives
                .into_iter()
                .map(|record| record.hard_negative_id)
                .collect(),
            teacher_run_id: teacher_run.map(|record| record.teacher_run_id),
        })
    }

    pub fn build_curriculum(
        &mut self,
        request: CurriculumBuildRequest,
    ) -> Result<CurriculumBuildReport, DataRuntimeError> {
        if request.stage_size == 0 {
            return Err(DataRuntimeError::InvalidStageSize {
                curriculum_id: request.curriculum_id,
            });
        }

        let mut eligible: Vec<_> = self
            .catalog
            .as_ref()
            .trajectories
            .iter()
            .filter(|trajectory| {
                request.source_dataset_ids.contains(&trajectory.dataset_id)
                    && trajectory.quality_label != TrajectoryQualityLabel::Quarantined
            })
            .cloned()
            .collect();

        if eligible.is_empty() {
            return Err(DataRuntimeError::EmptyCurriculum {
                curriculum_id: request.curriculum_id,
            });
        }

        sort_for_curriculum(&mut eligible, request.strategy, request.seed);

        let hard_negative_count = eligible
            .iter()
            .filter(|trajectory| trajectory.quality_label == TrajectoryQualityLabel::HardNegative)
            .count() as u64;
        let snapshot = CurriculumSnapshotRecord {
            curriculum_id: request.curriculum_id.clone(),
            workload_kind: request.workload_kind,
            strategy: request.strategy,
            source_dataset_ids: request.source_dataset_ids.clone(),
            seed: request.seed,
            stage_count: eligible.len().div_ceil(request.stage_size) as u32,
            materialized_sample_count: eligible.len() as u64,
            hard_negative_count,
            content_hash: stable_hash(
                std::iter::once(request.curriculum_id.as_str())
                    .chain(std::iter::once(request.created_at.as_str()))
                    .chain(
                        eligible
                            .iter()
                            .map(|trajectory| trajectory.trajectory_id.as_str()),
                    ),
            ),
            created_at: request.created_at.clone(),
        };
        self.catalog.upsert_curriculum(snapshot.clone());

        let mut stage_ids = Vec::new();
        let mut trajectory_ids = Vec::new();
        for (stage_index, chunk) in eligible.chunks(request.stage_size).enumerate() {
            let stage_id = format!("{}:{stage_index}", request.curriculum_id);
            let minimum_difficulty = chunk
                .iter()
                .map(|trajectory| trajectory.difficulty_score)
                .min()
                .unwrap_or(0);
            let maximum_difficulty = chunk
                .iter()
                .map(|trajectory| trajectory.difficulty_score)
                .max()
                .unwrap_or(0);
            let hard_negative_ratio_bps = ((chunk
                .iter()
                .filter(|trajectory| {
                    trajectory.quality_label == TrajectoryQualityLabel::HardNegative
                })
                .count() as u64)
                * 10_000
                / chunk.len() as u64) as u32;
            let dataset_id = chunk
                .first()
                .map(|trajectory| trajectory.dataset_id.clone())
                .unwrap_or_default();
            let stage = CurriculumStageRecord {
                stage_id: stage_id.clone(),
                curriculum_id: request.curriculum_id.clone(),
                stage_index: stage_index as u32,
                dataset_id,
                minimum_difficulty,
                maximum_difficulty,
                sample_budget: chunk.len() as u64,
                hard_negative_ratio_bps,
                trajectory_ids: chunk
                    .iter()
                    .map(|trajectory| trajectory.trajectory_id.clone())
                    .collect(),
            };
            trajectory_ids.extend(stage.trajectory_ids.iter().cloned());
            stage_ids.push(stage.stage_id.clone());
            self.catalog.upsert_curriculum_stage(stage);
        }

        Ok(CurriculumBuildReport {
            curriculum_id: snapshot.curriculum_id,
            stage_ids,
            trajectory_ids,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_source_record(
    source_id: &str,
    dataset_id: &str,
    source_kind: CorpusSourceKind,
    source_uri: &str,
    source_revision: &str,
    license_label: &str,
    attribution: &str,
    created_at: &str,
) -> CorpusSourceRecord {
    CorpusSourceRecord {
        source_id: source_id.to_string(),
        dataset_id: dataset_id.to_string(),
        source_kind,
        source_uri: source_uri.to_string(),
        source_revision: source_revision.to_string(),
        content_hash: stable_hash([
            source_id,
            dataset_id,
            source_uri,
            source_revision,
            license_label,
            attribution,
        ]),
        license_label: license_label.to_string(),
        attribution: attribution.to_string(),
        created_at: created_at.to_string(),
    }
}

fn build_teacher_run(
    teacher: &TeacherOrchestrationSpec,
    source: &CorpusSourceRecord,
    sample_count: u64,
    token_count: u64,
    created_at: &str,
) -> TeacherOrchestrationRunRecord {
    TeacherOrchestrationRunRecord {
        teacher_run_id: teacher.teacher_run_id.clone(),
        dataset_id: source.dataset_id.clone(),
        source_id: source.source_id.clone(),
        teacher_model_version_id: teacher.teacher_model_version_id.clone(),
        inference_mode: teacher.inference_mode,
        prompt_contract_id: teacher.prompt_contract_id.clone(),
        decoding_profile: teacher.decoding_profile.clone(),
        sample_count,
        token_count,
        trace_uri: teacher.trace_uri.clone(),
        created_at: created_at.to_string(),
    }
}

fn normalize_repository_example(
    example: &RepositoryExample,
    source: &CorpusSourceRecord,
    created_at: &str,
) -> NormalizedTrajectoryRecord {
    let quality_label = if example.failure_tags.is_empty() {
        TrajectoryQualityLabel::Canonical
    } else {
        TrajectoryQualityLabel::HardNegative
    };
    let difficulty_score = example.difficulty_hint.unwrap_or_else(|| {
        ((example.token_count / 64) as u32)
            .saturating_add(example.tool_call_count.saturating_mul(7))
            .saturating_add((example.changed_paths.len() as u32).saturating_mul(3))
            .saturating_add((example.failure_tags.len() as u32).saturating_mul(5))
            .min(100)
    });
    let lineage_id = format!("lineage:{}:{}", source.source_id, example.sample_id);

    NormalizedTrajectoryRecord {
        trajectory_id: format!("traj:{}:{}", source.source_id, example.sample_id),
        dataset_id: source.dataset_id.clone(),
        source_id: source.source_id.clone(),
        source_kind: source.source_kind,
        quality_label,
        task_category: example.task_category.clone(),
        language: example.language.clone(),
        turn_count: 2,
        tool_call_count: example.tool_call_count,
        token_count: example.token_count,
        difficulty_score,
        failure_tags: example.failure_tags.clone(),
        lineage_id,
        content_hash: stable_hash([
            source.source_id.as_str(),
            example.sample_id.as_str(),
            example.instruction.as_str(),
            example.response.as_str(),
        ]),
        storage_uri: format!("{}#{}", source.source_uri, example.sample_id),
        created_at: created_at.to_string(),
    }
}

fn normalize_raw_trajectory(
    trajectory: &RawTrajectory,
    source: &CorpusSourceRecord,
    created_at: &str,
) -> NormalizedTrajectoryRecord {
    let tool_call_count = trajectory.tool_call_count.unwrap_or_else(|| {
        trajectory
            .turns
            .iter()
            .filter(|turn| turn.tool_name.is_some())
            .count() as u32
    });
    let token_count = trajectory_token_count(trajectory);
    let quality_label = trajectory.quality_hint.unwrap_or_else(|| {
        if !trajectory.failure_tags.is_empty() {
            TrajectoryQualityLabel::HardNegative
        } else if source.source_kind == CorpusSourceKind::SyntheticTrajectory {
            TrajectoryQualityLabel::Synthetic
        } else {
            TrajectoryQualityLabel::Canonical
        }
    });
    let difficulty_score = trajectory.difficulty_hint.unwrap_or_else(|| {
        ((token_count / 96) as u32)
            .saturating_add(tool_call_count.saturating_mul(8))
            .saturating_add((trajectory.turns.len() as u32).saturating_mul(2))
            .saturating_add((trajectory.failure_tags.len() as u32).saturating_mul(5))
            .min(100)
    });
    let lineage_id = format!("lineage:{}:{}", source.source_id, trajectory.sample_id);

    NormalizedTrajectoryRecord {
        trajectory_id: format!("traj:{}:{}", source.source_id, trajectory.sample_id),
        dataset_id: source.dataset_id.clone(),
        source_id: source.source_id.clone(),
        source_kind: source.source_kind,
        quality_label,
        task_category: trajectory.task_category.clone(),
        language: trajectory.language.clone(),
        turn_count: trajectory.turns.len() as u32,
        tool_call_count,
        token_count,
        difficulty_score,
        failure_tags: trajectory.failure_tags.clone(),
        lineage_id,
        content_hash: stable_hash(
            std::iter::once(source.source_id.as_str())
                .chain(std::iter::once(trajectory.sample_id.as_str()))
                .chain(trajectory.turns.iter().map(|turn| turn.content.as_str())),
        ),
        storage_uri: trajectory
            .storage_uri
            .clone()
            .unwrap_or_else(|| format!("{}#{}", source.source_uri, trajectory.sample_id)),
        created_at: created_at.to_string(),
    }
}

fn trajectory_token_count(trajectory: &RawTrajectory) -> u64 {
    trajectory
        .token_count
        .unwrap_or_else(|| trajectory.turns.iter().map(|turn| turn.token_count).sum())
}

fn build_lineage_record(
    trajectory: &NormalizedTrajectoryRecord,
    teacher_run_id: Option<&str>,
    transform_kind: CorpusTransformKind,
) -> DatasetLineageRecordRow {
    DatasetLineageRecordRow {
        lineage_id: trajectory.lineage_id.clone(),
        dataset_id: trajectory.dataset_id.clone(),
        dataset_shard_id: None,
        source_id: trajectory.source_id.clone(),
        source_kind: trajectory.source_kind,
        trajectory_id: Some(trajectory.trajectory_id.clone()),
        teacher_run_id: teacher_run_id.map(ToOwned::to_owned),
        transform_kind,
        transform_fingerprint: stable_hash([
            trajectory.lineage_id.as_str(),
            trajectory.content_hash.as_str(),
            trajectory.created_at.as_str(),
        ]),
        content_hash: stable_hash([
            trajectory.dataset_id.as_str(),
            trajectory.trajectory_id.as_str(),
            trajectory.content_hash.as_str(),
        ]),
        created_at: trajectory.created_at.clone(),
    }
}

fn mine_hard_negatives(
    trajectories: &[NormalizedTrajectoryRecord],
    policy: &HardNegativeMiningPolicy,
    created_at: &str,
) -> Vec<HardNegativeRecordRow> {
    let mut anchors: Vec<_> = trajectories
        .iter()
        .filter(|trajectory| {
            matches!(
                trajectory.quality_label,
                TrajectoryQualityLabel::Canonical | TrajectoryQualityLabel::Synthetic
            )
        })
        .collect();
    anchors.sort_by(|left, right| {
        right
            .difficulty_score
            .cmp(&left.difficulty_score)
            .then_with(|| right.token_count.cmp(&left.token_count))
            .then_with(|| left.trajectory_id.cmp(&right.trajectory_id))
    });

    let mut negatives: Vec<_> = trajectories
        .iter()
        .filter(|trajectory| trajectory.quality_label == TrajectoryQualityLabel::HardNegative)
        .collect();
    negatives.sort_by(|left, right| left.trajectory_id.cmp(&right.trajectory_id));

    let mut records = Vec::new();
    for negative in negatives {
        let Some(anchor) = anchors.iter().copied().find(|anchor| {
            anchor.dataset_id == negative.dataset_id
                && anchor.task_category == negative.task_category
                && anchor.trajectory_id != negative.trajectory_id
        }) else {
            continue;
        };

        let violation_kind = map_violation_kind(&negative.failure_tags, &policy.violation_priority);
        let margin = anchor.difficulty_score as i32 - negative.difficulty_score as i32
            + (negative.failure_tags.len() as i32 * 4);
        if margin < policy.minimum_margin {
            continue;
        }

        records.push(HardNegativeRecordRow {
            hard_negative_id: format!("hn:{}:{}", anchor.trajectory_id, negative.trajectory_id),
            dataset_id: negative.dataset_id.clone(),
            anchor_trajectory_id: anchor.trajectory_id.clone(),
            negative_trajectory_id: negative.trajectory_id.clone(),
            violation_kind,
            mining_strategy: "category_margin".to_string(),
            score_margin: margin,
            created_at: created_at.to_string(),
        });
    }

    records
}

fn map_violation_kind(
    tags: &[String],
    priority: &[HardNegativeViolationKind],
) -> HardNegativeViolationKind {
    for candidate in priority {
        let matched = match candidate {
            HardNegativeViolationKind::FalseFinish => tags.iter().any(|tag| tag == "false_finish"),
            HardNegativeViolationKind::WrongTool => tags.iter().any(|tag| tag == "wrong_tool"),
            HardNegativeViolationKind::RetrySpiral => tags.iter().any(|tag| tag == "retry_spiral"),
            HardNegativeViolationKind::SchemaViolation => {
                tags.iter().any(|tag| tag == "schema_violation")
            }
            HardNegativeViolationKind::UnsafeAction => {
                tags.iter().any(|tag| tag == "unsafe_action")
            }
            HardNegativeViolationKind::Other => true,
        };
        if matched {
            return *candidate;
        }
    }

    HardNegativeViolationKind::Other
}

fn sort_for_curriculum(
    trajectories: &mut [NormalizedTrajectoryRecord],
    strategy: CurriculumStrategy,
    seed: u64,
) {
    trajectories.sort_by(|left, right| {
        curriculum_rank(left, strategy)
            .cmp(&curriculum_rank(right, strategy))
            .then_with(|| {
                seeded_tiebreak(seed, &left.trajectory_id)
                    .cmp(&seeded_tiebreak(seed, &right.trajectory_id))
            })
            .then_with(|| left.trajectory_id.cmp(&right.trajectory_id))
    });
}

fn curriculum_rank(
    trajectory: &NormalizedTrajectoryRecord,
    strategy: CurriculumStrategy,
) -> (u8, u32, u8) {
    match strategy {
        CurriculumStrategy::StableDifficulty => (
            quality_rank(trajectory.quality_label),
            trajectory.difficulty_score,
            source_rank(trajectory.source_kind),
        ),
        CurriculumStrategy::InterleaveHardNegatives => (
            if trajectory.quality_label == TrajectoryQualityLabel::HardNegative {
                1
            } else {
                0
            },
            trajectory.difficulty_score,
            source_rank(trajectory.source_kind),
        ),
        CurriculumStrategy::ReplayBootstrap => (
            if trajectory.source_kind == CorpusSourceKind::ReplayTrace {
                0
            } else {
                1
            },
            trajectory.difficulty_score,
            quality_rank(trajectory.quality_label),
        ),
    }
}

fn quality_rank(label: TrajectoryQualityLabel) -> u8 {
    match label {
        TrajectoryQualityLabel::Canonical => 0,
        TrajectoryQualityLabel::Synthetic => 1,
        TrajectoryQualityLabel::HardNegative => 2,
        TrajectoryQualityLabel::Quarantined => 3,
    }
}

fn source_rank(kind: CorpusSourceKind) -> u8 {
    match kind {
        CorpusSourceKind::LocalRepository => 0,
        CorpusSourceKind::PublicRepository => 1,
        CorpusSourceKind::HumanTrajectory => 2,
        CorpusSourceKind::SyntheticTrajectory => 3,
        CorpusSourceKind::ReplayTrace => 4,
    }
}

fn seeded_tiebreak(seed: u64, trajectory_id: &str) -> u64 {
    stable_hash_value(
        [seed.to_string(), trajectory_id.to_string()]
            .iter()
            .map(|value| value.as_str()),
    )
}

fn stable_hash(parts: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    format!("fnv1a:{:016x}", stable_hash_value(parts))
}

fn stable_hash_value(parts: impl IntoIterator<Item = impl AsRef<str>>) -> u64 {
    const OFFSET: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    let mut state = OFFSET;
    for part in parts {
        for byte in part.as_ref().as_bytes() {
            state ^= u64::from(*byte);
            state = state.wrapping_mul(PRIME);
        }
        state ^= u64::from(b'|');
        state = state.wrapping_mul(PRIME);
    }
    state
}

impl AsRef<InMemoryCorpusCatalog> for InMemoryCorpusCatalog {
    fn as_ref(&self) -> &InMemoryCorpusCatalog {
        self
    }
}
