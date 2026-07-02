use serde::{Deserialize, Serialize};
use shared::{RoleKind, SchedulerBlockedReason, WorkloadKind};

use crate::WorkerRuntimeError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementRequest {
    pub assignment_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
    pub required_capacity_units: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_worker_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_version_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementWorkerState {
    pub worker_id: String,
    pub device_id: String,
    pub online: bool,
    pub capacity_units: u32,
    pub active_capacity_units: u32,
    pub inflight_samples: u32,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
    #[serde(default)]
    pub loaded_model_version_ids: Vec<String>,
}

impl PlacementWorkerState {
    pub fn available_capacity_units(&self) -> u32 {
        self.capacity_units
            .saturating_sub(self.active_capacity_units)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementCandidate {
    pub worker_id: String,
    pub score: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<SchedulerBlockedReason>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlacementDecision {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_worker_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<SchedulerBlockedReason>,
    #[serde(default)]
    pub candidates: Vec<PlacementCandidate>,
}

pub fn place_assignment(
    request: &PlacementRequest,
    workers: &[PlacementWorkerState],
) -> Result<PlacementDecision, WorkerRuntimeError> {
    if request.required_capacity_units == 0 {
        return Err(WorkerRuntimeError::InvalidSpec(
            "required_capacity_units must be positive".to_string(),
        ));
    }

    let mut candidates = Vec::new();
    let mut best = None::<(String, i64)>;
    let mut blocked_reason = None;

    for worker in workers {
        let reason = blocked_reason_for_worker(request, worker);
        let score = worker_score(request, worker);
        candidates.push(PlacementCandidate {
            worker_id: worker.worker_id.clone(),
            score,
            blocked_reason: reason,
        });
    }

    candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then(left.worker_id.cmp(&right.worker_id))
    });

    for candidate in &candidates {
        if candidate.blocked_reason.is_none() {
            best = Some((candidate.worker_id.clone(), candidate.score));
            break;
        }
        blocked_reason = blocked_reason.or(candidate.blocked_reason);
    }

    Ok(PlacementDecision {
        selected_worker_id: best.map(|(worker_id, _)| worker_id),
        blocked_reason,
        candidates,
    })
}

fn blocked_reason_for_worker(
    request: &PlacementRequest,
    worker: &PlacementWorkerState,
) -> Option<SchedulerBlockedReason> {
    if !worker.online {
        return Some(SchedulerBlockedReason::WorkerOffline);
    }
    if !worker.supported_roles.contains(&request.role) {
        return Some(SchedulerBlockedReason::RoleMismatch);
    }
    if let Some(required_device_id) = &request.required_device_id {
        if &worker.device_id != required_device_id {
            return Some(SchedulerBlockedReason::NotEligible);
        }
    }
    if worker.available_capacity_units() < request.required_capacity_units {
        return Some(SchedulerBlockedReason::InsufficientCapacity);
    }
    None
}

fn worker_score(request: &PlacementRequest, worker: &PlacementWorkerState) -> i64 {
    let preferred_bonus =
        if request.preferred_worker_id.as_deref() == Some(worker.worker_id.as_str()) {
            1_000
        } else {
            0
        };
    let pinned_device_bonus =
        if request.required_device_id.as_deref() == Some(worker.device_id.as_str()) {
            500
        } else {
            0
        };
    let loaded_model_bonus = if request.model_version_id.as_ref().is_some_and(|model| {
        worker
            .loaded_model_version_ids
            .iter()
            .any(|loaded| loaded == model)
    }) {
        100
    } else {
        0
    };

    preferred_bonus
        + pinned_device_bonus
        + loaded_model_bonus
        + i64::from(worker.available_capacity_units()) * 10
        - i64::from(worker.inflight_samples) * 5
}
