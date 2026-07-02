use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use shared::{
    DataLeaseState, DatasetProgressCursorRecord, DatasetShard, DatasetShardLeaseRecord,
    RoleAssignment,
};

use crate::types::{BatchWindow, SftRuntimeError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetShardAssignment {
    pub shard: DatasetShard,
    pub start_sample: u64,
    pub end_sample_exclusive: u64,
}

impl DatasetShardAssignment {
    pub fn validate(&self) -> Result<(), SftRuntimeError> {
        if self.start_sample >= self.end_sample_exclusive
            || self.end_sample_exclusive > self.shard.sample_count
        {
            return Err(SftRuntimeError::InvalidDatasetRange {
                dataset_shard_id: self.shard.dataset_shard_id.clone(),
                start_sample: self.start_sample,
                end_sample_exclusive: self.end_sample_exclusive,
                sample_count: self.shard.sample_count,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetCursorSnapshot {
    pub positions: Vec<DatasetCursorPosition>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetCursorPosition {
    pub dataset_shard_id: String,
    pub next_sample: u64,
    pub end_sample_exclusive: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DatasetCursorEntry {
    assignment: DatasetShardAssignment,
    next_sample: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetCursor {
    entries: VecDeque<DatasetCursorEntry>,
}

impl DatasetCursor {
    pub fn new(assignments: Vec<DatasetShardAssignment>) -> Result<Self, SftRuntimeError> {
        if assignments.is_empty() {
            return Err(SftRuntimeError::EmptyDatasetAssignments);
        }

        let mut entries = VecDeque::with_capacity(assignments.len());
        for assignment in assignments {
            assignment.validate()?;
            entries.push_back(DatasetCursorEntry {
                next_sample: assignment.start_sample,
                assignment,
            });
        }

        Ok(Self { entries })
    }

    pub fn snapshot(&self) -> DatasetCursorSnapshot {
        DatasetCursorSnapshot {
            positions: self
                .entries
                .iter()
                .map(|entry| DatasetCursorPosition {
                    dataset_shard_id: entry.assignment.shard.dataset_shard_id.clone(),
                    next_sample: entry.next_sample,
                    end_sample_exclusive: entry.assignment.end_sample_exclusive,
                })
                .collect(),
        }
    }

    pub fn restore(&mut self, snapshot: &DatasetCursorSnapshot) -> Result<(), SftRuntimeError> {
        if snapshot.positions.len() != self.entries.len() {
            return Err(SftRuntimeError::ResumeCheckpointMismatch);
        }

        for (entry, position) in self.entries.iter_mut().zip(snapshot.positions.iter()) {
            if entry.assignment.shard.dataset_shard_id != position.dataset_shard_id
                || position.next_sample < entry.assignment.start_sample
                || position.next_sample > entry.assignment.end_sample_exclusive
                || position.end_sample_exclusive != entry.assignment.end_sample_exclusive
            {
                return Err(SftRuntimeError::ResumeCheckpointMismatch);
            }
            entry.next_sample = position.next_sample;
        }

        Ok(())
    }

    pub fn remaining_samples(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| entry.assignment.end_sample_exclusive - entry.next_sample)
            .sum()
    }

    pub fn next_window(
        &self,
        job_id: &str,
        optimizer_step: u64,
        samples_per_window: u64,
        micro_batch_size: u32,
        gradient_accumulation_steps: u32,
        remaining_budget: Option<u64>,
    ) -> Option<BatchWindow> {
        let budget = remaining_budget.unwrap_or(samples_per_window);
        let target = samples_per_window.min(budget);
        if target == 0 {
            return None;
        }

        self.entries.iter().find_map(|entry| {
            let remaining = entry.assignment.end_sample_exclusive - entry.next_sample;
            if remaining == 0 {
                return None;
            }
            let sample_count = remaining.min(target);
            Some(BatchWindow {
                window_id: format!(
                    "{job_id}:{}:{}-{}",
                    entry.assignment.shard.dataset_shard_id,
                    entry.next_sample,
                    entry.next_sample + sample_count
                ),
                dataset_shard_id: entry.assignment.shard.dataset_shard_id.clone(),
                storage_uri: entry.assignment.shard.storage_uri.clone(),
                start_sample: entry.next_sample,
                sample_count,
                micro_batch_size,
                gradient_accumulation_steps,
                optimizer_step,
            })
        })
    }

    pub fn commit_window(&mut self, window: &BatchWindow) -> Result<(), SftRuntimeError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.assignment.shard.dataset_shard_id == window.dataset_shard_id)
            .ok_or(SftRuntimeError::ResumeCheckpointMismatch)?;

        if entry.next_sample != window.start_sample {
            return Err(SftRuntimeError::ResumeCheckpointMismatch);
        }

        entry.next_sample =
            (entry.next_sample + window.sample_count).min(entry.assignment.end_sample_exclusive);
        Ok(())
    }
}

pub fn derive_assignments_from_persisted_state(
    assignment: &RoleAssignment,
    shards: &[DatasetShard],
    leases: &[DatasetShardLeaseRecord],
    cursors: &[DatasetProgressCursorRecord],
) -> Result<Vec<DatasetShardAssignment>, SftRuntimeError> {
    let mut assignments = Vec::with_capacity(assignment.active_segment.dataset_shard_ids.len());

    for dataset_shard_id in &assignment.active_segment.dataset_shard_ids {
        let shard = shards
            .iter()
            .find(|shard| &shard.dataset_shard_id == dataset_shard_id)
            .ok_or_else(|| {
                SftRuntimeError::Backend(format!(
                    "dataset shard {dataset_shard_id} is missing from persisted shard catalog"
                ))
            })?
            .clone();

        let lease = leases
            .iter()
            .filter(|lease| &lease.dataset_shard_id == dataset_shard_id)
            .max_by(|left, right| left.updated_at.cmp(&right.updated_at))
            .ok_or_else(|| SftRuntimeError::MissingDatasetLease {
                dataset_shard_id: dataset_shard_id.clone(),
            })?;

        if lease.owner_device_id != assignment.device_id {
            return Err(SftRuntimeError::DatasetLeaseOwnerMismatch {
                dataset_shard_id: dataset_shard_id.clone(),
                expected_device_id: assignment.device_id.clone(),
                actual_device_id: lease.owner_device_id.clone(),
            });
        }
        if lease.assignment_id != assignment.assignment_id {
            return Err(SftRuntimeError::DatasetLeaseAssignmentMismatch {
                dataset_shard_id: dataset_shard_id.clone(),
                expected_assignment_id: assignment.assignment_id.clone(),
                actual_assignment_id: lease.assignment_id.clone(),
            });
        }
        if !matches!(
            lease.state,
            DataLeaseState::Active | DataLeaseState::Released
        ) {
            return Err(SftRuntimeError::InvalidDatasetLeaseState {
                dataset_shard_id: dataset_shard_id.clone(),
                state: lease.state,
            });
        }

        let start_sample = if let Some(cursor_id) = lease.cursor_id.as_deref() {
            let cursor = cursors
                .iter()
                .find(|cursor| cursor.cursor_id == cursor_id)
                .ok_or_else(|| {
                    SftRuntimeError::Backend(format!(
                        "dataset cursor {cursor_id} referenced by shard {dataset_shard_id} is missing"
                    ))
                })?;

            if cursor.owner_device_id != assignment.device_id {
                return Err(SftRuntimeError::DatasetCursorOwnerMismatch {
                    cursor_id: cursor.cursor_id.clone(),
                    expected_device_id: assignment.device_id.clone(),
                    actual_device_id: cursor.owner_device_id.clone(),
                });
            }
            if cursor.assignment_id != assignment.assignment_id {
                return Err(SftRuntimeError::DatasetCursorAssignmentMismatch {
                    cursor_id: cursor.cursor_id.clone(),
                    expected_assignment_id: assignment.assignment_id.clone(),
                    actual_assignment_id: cursor.assignment_id.clone(),
                });
            }
            if cursor.dataset_shard_id != *dataset_shard_id {
                return Err(SftRuntimeError::Backend(format!(
                    "dataset cursor {} points at shard {}, expected {}",
                    cursor.cursor_id, cursor.dataset_shard_id, dataset_shard_id
                )));
            }
            cursor.next_sample_offset
        } else {
            0
        };

        assignments.push(DatasetShardAssignment {
            shard,
            start_sample,
            end_sample_exclusive: 0,
        });
    }

    for assignment in &mut assignments {
        assignment.end_sample_exclusive = assignment.shard.sample_count;
        assignment.validate()?;
    }

    Ok(assignments)
}
