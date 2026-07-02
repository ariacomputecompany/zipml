use shared::{
    CorpusSourceRecord, CounterexamplePairRecord, CurriculumSnapshotRecord, CurriculumStageRecord,
    DatasetLineageRecordRow, DatasetVersionSnapshotRecord, HardNegativeRecordRow,
    NormalizedTrajectoryRecord, TeacherOrchestrationRunRecord,
};

pub trait CorpusCatalog {
    fn upsert_source(&mut self, source: CorpusSourceRecord);
    fn upsert_teacher_run(&mut self, teacher_run: TeacherOrchestrationRunRecord);
    fn upsert_trajectory(&mut self, trajectory: NormalizedTrajectoryRecord);
    fn upsert_lineage(&mut self, lineage: DatasetLineageRecordRow);
    fn upsert_hard_negative(&mut self, record: HardNegativeRecordRow);
    fn upsert_counterexample(&mut self, record: CounterexamplePairRecord);
    fn upsert_curriculum(&mut self, snapshot: CurriculumSnapshotRecord);
    fn upsert_curriculum_stage(&mut self, stage: CurriculumStageRecord);
    fn upsert_dataset_version(&mut self, snapshot: DatasetVersionSnapshotRecord);
}

#[derive(Debug, Default, Clone)]
pub struct InMemoryCorpusCatalog {
    pub sources: Vec<CorpusSourceRecord>,
    pub teacher_runs: Vec<TeacherOrchestrationRunRecord>,
    pub trajectories: Vec<NormalizedTrajectoryRecord>,
    pub lineage_records: Vec<DatasetLineageRecordRow>,
    pub hard_negatives: Vec<HardNegativeRecordRow>,
    pub counterexamples: Vec<CounterexamplePairRecord>,
    pub curricula: Vec<CurriculumSnapshotRecord>,
    pub curriculum_stages: Vec<CurriculumStageRecord>,
    pub dataset_versions: Vec<DatasetVersionSnapshotRecord>,
}

fn upsert_by<T, K, F>(items: &mut Vec<T>, item: T, key: F)
where
    K: PartialEq,
    F: Fn(&T) -> K,
{
    let item_key = key(&item);
    if let Some(slot) = items.iter_mut().find(|existing| key(existing) == item_key) {
        *slot = item;
    } else {
        items.push(item);
    }
}

impl CorpusCatalog for InMemoryCorpusCatalog {
    fn upsert_source(&mut self, source: CorpusSourceRecord) {
        upsert_by(&mut self.sources, source, |item| item.source_id.clone());
    }

    fn upsert_teacher_run(&mut self, teacher_run: TeacherOrchestrationRunRecord) {
        upsert_by(&mut self.teacher_runs, teacher_run, |item| {
            item.teacher_run_id.clone()
        });
    }

    fn upsert_trajectory(&mut self, trajectory: NormalizedTrajectoryRecord) {
        upsert_by(&mut self.trajectories, trajectory, |item| {
            item.trajectory_id.clone()
        });
    }

    fn upsert_lineage(&mut self, lineage: DatasetLineageRecordRow) {
        upsert_by(&mut self.lineage_records, lineage, |item| {
            item.lineage_id.clone()
        });
    }

    fn upsert_hard_negative(&mut self, record: HardNegativeRecordRow) {
        upsert_by(&mut self.hard_negatives, record, |item| {
            item.hard_negative_id.clone()
        });
    }

    fn upsert_counterexample(&mut self, record: CounterexamplePairRecord) {
        upsert_by(&mut self.counterexamples, record, |item| {
            item.counterexample_id.clone()
        });
    }

    fn upsert_curriculum(&mut self, snapshot: CurriculumSnapshotRecord) {
        upsert_by(&mut self.curricula, snapshot, |item| {
            item.curriculum_id.clone()
        });
    }

    fn upsert_curriculum_stage(&mut self, stage: CurriculumStageRecord) {
        upsert_by(&mut self.curriculum_stages, stage, |item| {
            item.stage_id.clone()
        });
    }

    fn upsert_dataset_version(&mut self, snapshot: DatasetVersionSnapshotRecord) {
        upsert_by(&mut self.dataset_versions, snapshot, |item| {
            item.dataset_version_id.clone()
        });
    }
}
