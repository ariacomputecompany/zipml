use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::connectivity::WorkSchedulingPolicy;
use crate::data::{DataLeaseState, ReplayIntegrityStatus, ReplayTraceState};
use crate::failover::StaleWorkAction;
use crate::lifecycle::ClaimWorkAssignmentRequest;
use crate::persistence::{
    DatasetShardLeaseRecord, ReplayTraceIndexRecord, ReplayTraceIngestionRecord,
};
use crate::runtime::{RoleKind, RuntimeMode, WorkClaimMode, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerPolicyMode {
    #[default]
    FitFirst,
    ThroughputFirst,
    LatencyFirst,
    ResilientEdge,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerQueueKind {
    Rollout,
    Learner,
    Verifier,
    Evaluation,
    Checkpoint,
}

impl SchedulerQueueKind {
    pub fn for_role_and_workload(role: RoleKind, workload_kind: WorkloadKind) -> Self {
        if workload_kind == WorkloadKind::Evaluation {
            return Self::Evaluation;
        }

        match role {
            RoleKind::Actor | RoleKind::Environment => Self::Rollout,
            RoleKind::Verifier | RoleKind::RewardModel => Self::Verifier,
            RoleKind::CheckpointStore | RoleKind::DatasetCache => Self::Checkpoint,
            RoleKind::Learner | RoleKind::ReferenceModel | RoleKind::Aggregator => Self::Learner,
        }
    }

    pub fn is_compatible_with_claim_mode(self, claim_mode: WorkClaimMode) -> bool {
        match claim_mode {
            WorkClaimMode::Any => true,
            WorkClaimMode::Rollout => self == Self::Rollout,
            WorkClaimMode::Learner => {
                matches!(self, Self::Learner | Self::Verifier | Self::Checkpoint)
            }
            WorkClaimMode::Evaluation => self == Self::Evaluation,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerBlockedReason {
    QueueMissing,
    WaitingForDataset,
    WaitingForReplay,
    WaitingForCheckpoint,
    WaitingForPolicy,
    WaitingForTransfer,
    WaitingForCohort,
    WaitingForRecovery,
    WaitingForTopology,
    LeaseHeldByPeer,
    AlreadyRunning,
    NotEligible,
    RoleMismatch,
    QueueMismatch,
    ClaimModeMismatch,
    WorkerOffline,
    WorkerBusy,
    InsufficientCapacity,
    FairnessSubmitterCap,
    FairnessPoolCap,
    FairnessWorkloadCap,
    FairnessModelCap,
    StaleVersion,
    StalePolicy,
    RestartRequired,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerBlockedWorkSession {
    pub session_id: String,
    pub job_id: String,
    pub assignment_id: String,
    pub reason: SchedulerBlockedReason,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerDatasetBindingState {
    #[serde(default)]
    pub required_dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub lease_owner_device_ids: Vec<String>,
    #[serde(default)]
    pub missing_dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub stale_dataset_shard_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerReplayBindingState {
    #[serde(default)]
    pub required_replay_trace_ids: Vec<String>,
    #[serde(default)]
    pub ready_replay_trace_ids: Vec<String>,
    #[serde(default)]
    pub missing_replay_trace_ids: Vec<String>,
    #[serde(default)]
    pub stale_replay_trace_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerDecision {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_assignment_id: Option<String>,
    #[serde(default)]
    pub blocked: Vec<SchedulerBlockedWorkSession>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerClaimContext {
    pub request: ClaimWorkAssignmentRequest,
    pub policy: WorkSchedulingPolicy,
    pub mode: SchedulerPolicyMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_mode: Option<RuntimeMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claim_mode: Option<WorkClaimMode>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerPressureSnapshot {
    pub online_worker_count: u32,
    pub online_capacity_units: u32,
    pub runnable_assignments: u32,
    pub blocked_assignments: u32,
    pub leased_assignments: u32,
    pub active_assignments: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerFairnessSnapshot {
    pub submitter_active_job_soft_cap: u32,
    pub pool_active_job_soft_cap: u32,
    pub workload_active_job_soft_cap: u32,
    pub model_active_job_soft_cap: u32,
    pub capacity_unit_soft_cap: u32,
    #[serde(default)]
    pub active_jobs_by_submitter: Vec<(String, u32)>,
    #[serde(default)]
    pub active_jobs_by_pool: Vec<(String, u32)>,
    #[serde(default)]
    pub active_jobs_by_workload: Vec<(WorkloadKind, u32)>,
    #[serde(default)]
    pub active_jobs_by_model: Vec<(String, u32)>,
    #[serde(default)]
    pub active_capacity_by_model: Vec<(String, u32)>,
}

impl SchedulerFairnessSnapshot {
    pub fn from_state(
        policy: &WorkSchedulingPolicy,
        workers: &[SchedulerWorkerState],
        assignments: &[SchedulerAssignmentState],
    ) -> Self {
        let online_worker_count = workers.iter().filter(|worker| worker.online).count() as u32;
        let online_capacity_units = workers
            .iter()
            .filter(|worker| worker.online)
            .map(|worker| worker.capacity_units)
            .sum::<u32>();

        let model_divisor = policy.model_active_job_soft_cap_divisor.max(1);
        let capacity_divisor = policy.capacity_unit_soft_cap_divisor.max(1);

        let mut jobs_by_submitter = BTreeMap::<String, BTreeSet<String>>::new();
        let mut jobs_by_pool = BTreeMap::<String, BTreeSet<String>>::new();
        let mut jobs_by_workload = BTreeMap::<WorkloadKind, BTreeSet<String>>::new();
        let mut jobs_by_model = BTreeMap::<String, BTreeSet<String>>::new();
        let mut capacity_by_model = BTreeMap::<String, u32>::new();

        for assignment in assignments
            .iter()
            .filter(|assignment| assignment.is_active_or_leased())
        {
            jobs_by_submitter
                .entry(assignment.submitter_id.clone())
                .or_default()
                .insert(assignment.candidate.job_id.clone());
            jobs_by_pool
                .entry(assignment.pool_id.clone())
                .or_default()
                .insert(assignment.candidate.job_id.clone());
            jobs_by_workload
                .entry(assignment.candidate.workload_kind)
                .or_default()
                .insert(assignment.candidate.job_id.clone());
            jobs_by_model
                .entry(assignment.model_key.clone())
                .or_default()
                .insert(assignment.candidate.job_id.clone());
            *capacity_by_model
                .entry(assignment.model_key.clone())
                .or_default() += assignment.required_capacity_units;
        }

        Self {
            submitter_active_job_soft_cap: policy.submitter_active_job_soft_cap.max(1),
            pool_active_job_soft_cap: (online_worker_count / 2).max(2),
            workload_active_job_soft_cap: (online_worker_count / 2).max(2),
            model_active_job_soft_cap: (online_worker_count / model_divisor).max(2),
            capacity_unit_soft_cap: (online_capacity_units / capacity_divisor).max(1),
            active_jobs_by_submitter: map_job_counts(jobs_by_submitter),
            active_jobs_by_pool: map_job_counts(jobs_by_pool),
            active_jobs_by_workload: jobs_by_workload
                .into_iter()
                .map(|(workload_kind, jobs)| (workload_kind, jobs.len() as u32))
                .collect(),
            active_jobs_by_model: map_job_counts(jobs_by_model),
            active_capacity_by_model: capacity_by_model.into_iter().collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerWorkCandidate {
    pub assignment_id: String,
    pub job_id: String,
    pub session_id: String,
    pub workload_kind: WorkloadKind,
    pub runtime_mode: RuntimeMode,
    pub submitted_by_device_id: String,
    pub created_at: String,
    pub assigned_at: String,
    pub claim_mode: WorkClaimMode,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerWorkerState {
    pub device_id: String,
    pub pool_id: String,
    pub online: bool,
    pub capacity_units: u32,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
    #[serde(default)]
    pub loaded_model_version_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_policy_version: Option<String>,
    pub active_assignment_count: u32,
    pub active_capacity_units: u32,
    pub restart_epoch: u64,
}

impl SchedulerWorkerState {
    pub fn available_capacity_units(&self) -> u32 {
        self.capacity_units
            .saturating_sub(self.active_capacity_units)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerAssignmentState {
    pub candidate: SchedulerWorkCandidate,
    pub queue: SchedulerQueueKind,
    pub required_role: RoleKind,
    pub required_model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_policy_version: Option<String>,
    pub submitter_id: String,
    pub pool_id: String,
    pub model_key: String,
    pub required_capacity_units: u32,
    #[serde(default)]
    pub required_dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub required_replay_trace_ids: Vec<String>,
    pub queue_present: bool,
    pub dataset_ready: bool,
    pub replay_ready: bool,
    pub checkpoint_ready: bool,
    pub policy_ready: bool,
    pub transfer_ready: bool,
    pub cohort_ready: bool,
    pub recovery_ready: bool,
    pub topology_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_binding: Option<SchedulerDatasetBindingState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_binding: Option<SchedulerReplayBindingState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leased_to_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_epoch: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_on_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_device_id: Option<String>,
    #[serde(default)]
    pub eligible_device_ids: Vec<String>,
}

impl SchedulerAssignmentState {
    pub fn is_active_or_leased(&self) -> bool {
        self.active_on_device_id.is_some() || self.leased_to_device_id.is_some()
    }

    fn readiness_blocked_reason(&self) -> Option<SchedulerBlockedReason> {
        if !self.queue_present {
            Some(SchedulerBlockedReason::QueueMissing)
        } else if !self.dataset_ready {
            Some(SchedulerBlockedReason::WaitingForDataset)
        } else if !self.replay_ready {
            Some(SchedulerBlockedReason::WaitingForReplay)
        } else if !self.checkpoint_ready {
            Some(SchedulerBlockedReason::WaitingForCheckpoint)
        } else if !self.policy_ready {
            Some(SchedulerBlockedReason::WaitingForPolicy)
        } else if !self.transfer_ready {
            Some(SchedulerBlockedReason::WaitingForTransfer)
        } else if !self.cohort_ready {
            Some(SchedulerBlockedReason::WaitingForCohort)
        } else if !self.recovery_ready {
            Some(SchedulerBlockedReason::WaitingForRecovery)
        } else if !self.topology_ready {
            Some(SchedulerBlockedReason::WaitingForTopology)
        } else {
            None
        }
    }

    pub fn is_runnable(&self) -> bool {
        self.readiness_blocked_reason().is_none()
            && self.leased_to_device_id.is_none()
            && self.active_on_device_id.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerQueueDepth {
    pub queue: SchedulerQueueKind,
    pub queued: u32,
    pub runnable: u32,
    pub blocked: u32,
    pub leased: u32,
    pub active: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerBlockedReasonCount {
    pub queue: SchedulerQueueKind,
    pub reason: SchedulerBlockedReason,
    pub count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerRankedCandidate {
    pub assignment_id: String,
    pub queue: SchedulerQueueKind,
    pub score: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerSnapshot {
    pub pressure: SchedulerPressureSnapshot,
    pub fairness: SchedulerFairnessSnapshot,
    #[serde(default)]
    pub queue_depths: Vec<SchedulerQueueDepth>,
    #[serde(default)]
    pub blocked_reasons: Vec<SchedulerBlockedReasonCount>,
    #[serde(default)]
    pub ranked_candidates: Vec<SchedulerRankedCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerTelemetry {
    pub runnable_assignments: u32,
    pub blocked_assignments: u32,
    pub stale_version_blocks: u32,
    pub stale_policy_blocks: u32,
    pub fairness_blocks: u32,
    pub requeued_after_loss: u32,
    pub requeued_after_restart: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerEventEmission {
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub event_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stale_work_action: Option<StaleWorkAction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerClaimResult {
    pub decision: SchedulerDecision,
    pub snapshot: SchedulerSnapshot,
    pub telemetry: SchedulerTelemetry,
    #[serde(default)]
    pub events: Vec<SchedulerEventEmission>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerReconciliation {
    #[serde(default)]
    pub assignments: Vec<SchedulerAssignmentState>,
    pub telemetry: SchedulerTelemetry,
    #[serde(default)]
    pub events: Vec<SchedulerEventEmission>,
}

pub fn build_scheduler_snapshot(
    policy: &WorkSchedulingPolicy,
    workers: &[SchedulerWorkerState],
    assignments: &[SchedulerAssignmentState],
) -> SchedulerSnapshot {
    let fairness = SchedulerFairnessSnapshot::from_state(policy, workers, assignments);
    let pressure = SchedulerPressureSnapshot {
        online_worker_count: workers.iter().filter(|worker| worker.online).count() as u32,
        online_capacity_units: workers
            .iter()
            .filter(|worker| worker.online)
            .map(|worker| worker.capacity_units)
            .sum(),
        runnable_assignments: assignments
            .iter()
            .filter(|assignment| assignment.is_runnable())
            .count() as u32,
        blocked_assignments: assignments
            .iter()
            .filter(|assignment| assignment.readiness_blocked_reason().is_some())
            .count() as u32,
        leased_assignments: assignments
            .iter()
            .filter(|assignment| assignment.leased_to_device_id.is_some())
            .count() as u32,
        active_assignments: assignments
            .iter()
            .filter(|assignment| assignment.active_on_device_id.is_some())
            .count() as u32,
    };

    let mut queue_counts = BTreeMap::<SchedulerQueueKind, SchedulerQueueDepth>::new();
    let mut blocked_reasons = BTreeMap::<(SchedulerQueueKind, SchedulerBlockedReason), u32>::new();
    let mut ranked_candidates = Vec::new();

    for assignment in assignments {
        let entry = queue_counts
            .entry(assignment.queue)
            .or_insert(SchedulerQueueDepth {
                queue: assignment.queue,
                queued: 0,
                runnable: 0,
                blocked: 0,
                leased: 0,
                active: 0,
            });
        entry.queued += 1;
        if assignment.active_on_device_id.is_some() {
            entry.active += 1;
        } else if assignment.leased_to_device_id.is_some() {
            entry.leased += 1;
        } else if let Some(reason) = assignment.readiness_blocked_reason() {
            entry.blocked += 1;
            *blocked_reasons
                .entry((assignment.queue, reason))
                .or_default() += 1;
        } else {
            entry.runnable += 1;
            ranked_candidates.push(SchedulerRankedCandidate {
                assignment_id: assignment.candidate.assignment_id.clone(),
                queue: assignment.queue,
                score: rank_assignment_score(
                    &SchedulerPolicyMode::FitFirst,
                    assignment,
                    None,
                    assignments,
                ),
            });
        }
    }

    ranked_candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then(left.assignment_id.cmp(&right.assignment_id))
    });

    SchedulerSnapshot {
        pressure,
        fairness,
        queue_depths: queue_counts.into_values().collect(),
        blocked_reasons: blocked_reasons
            .into_iter()
            .map(|((queue, reason), count)| SchedulerBlockedReasonCount {
                queue,
                reason,
                count,
            })
            .collect(),
        ranked_candidates,
    }
}

pub fn schedule_claim(
    context: &SchedulerClaimContext,
    worker: &SchedulerWorkerState,
    assignments: &[SchedulerAssignmentState],
) -> SchedulerClaimResult {
    let snapshot =
        build_scheduler_snapshot(&context.policy, std::slice::from_ref(worker), assignments);
    let fairness = SchedulerFairnessSnapshot::from_state(
        &context.policy,
        std::slice::from_ref(worker),
        assignments,
    );
    let claim_mode = context.claim_mode.unwrap_or(context.request.claim_mode);

    let mut blocked = Vec::new();
    let mut runnable = Vec::<(&SchedulerAssignmentState, i64)>::new();
    let mut telemetry = SchedulerTelemetry {
        runnable_assignments: 0,
        blocked_assignments: 0,
        stale_version_blocks: 0,
        stale_policy_blocks: 0,
        fairness_blocks: 0,
        requeued_after_loss: 0,
        requeued_after_restart: 0,
    };

    for assignment in assignments {
        match blocked_reason_for_assignment(worker, assignment, claim_mode, &fairness) {
            Some(reason) => {
                telemetry.blocked_assignments += 1;
                if reason == SchedulerBlockedReason::StaleVersion {
                    telemetry.stale_version_blocks += 1;
                }
                if reason == SchedulerBlockedReason::StalePolicy {
                    telemetry.stale_policy_blocks += 1;
                }
                if matches!(
                    reason,
                    SchedulerBlockedReason::FairnessSubmitterCap
                        | SchedulerBlockedReason::FairnessPoolCap
                        | SchedulerBlockedReason::FairnessWorkloadCap
                        | SchedulerBlockedReason::FairnessModelCap
                ) {
                    telemetry.fairness_blocks += 1;
                }
                blocked.push(SchedulerBlockedWorkSession {
                    session_id: assignment.candidate.session_id.clone(),
                    job_id: assignment.candidate.job_id.clone(),
                    assignment_id: assignment.candidate.assignment_id.clone(),
                    reason,
                });
            }
            None => {
                telemetry.runnable_assignments += 1;
                runnable.push((
                    assignment,
                    rank_assignment_score(&context.mode, assignment, Some(worker), assignments),
                ));
            }
        }
    }

    runnable.sort_by(|left, right| {
        right
            .1
            .cmp(&left.1)
            .then(
                left.0
                    .candidate
                    .created_at
                    .cmp(&right.0.candidate.created_at),
            )
            .then(
                left.0
                    .candidate
                    .assignment_id
                    .cmp(&right.0.candidate.assignment_id),
            )
    });

    let selected_assignment_id = runnable
        .first()
        .map(|(assignment, _)| assignment.candidate.assignment_id.clone());

    let mut events = Vec::new();
    if let Some(assignment_id) = &selected_assignment_id {
        if let Some(assignment) = assignments
            .iter()
            .find(|assignment| &assignment.candidate.assignment_id == assignment_id)
        {
            events.push(SchedulerEventEmission {
                network_id: context.request.network_id.clone(),
                job_id: Some(assignment.candidate.job_id.clone()),
                session_id: Some(assignment.candidate.session_id.clone()),
                event_kind: "assignment_selected".to_string(),
                stale_work_action: None,
                detail: Some(format!(
                    "{} selected for {}",
                    assignment.candidate.assignment_id, worker.device_id
                )),
                created_at: assignment.candidate.assigned_at.clone(),
            });
        }
    }

    SchedulerClaimResult {
        decision: SchedulerDecision {
            selected_assignment_id,
            blocked,
        },
        snapshot,
        telemetry,
        events,
    }
}

pub fn schedule_claim_with_resource_state(
    context: &SchedulerClaimContext,
    worker: &SchedulerWorkerState,
    assignments: &[SchedulerAssignmentState],
    dataset_leases: &[DatasetShardLeaseRecord],
    replay_ingestions: &[ReplayTraceIngestionRecord],
    replay_indexes: &[ReplayTraceIndexRecord],
) -> SchedulerClaimResult {
    let hydrated = hydrate_resource_state(
        assignments,
        dataset_leases,
        replay_ingestions,
        replay_indexes,
    );
    schedule_claim(context, worker, &hydrated)
}

pub fn reconcile_assignments(
    network_id: &str,
    observed_at: &str,
    workers: &[SchedulerWorkerState],
    assignments: &[SchedulerAssignmentState],
) -> SchedulerReconciliation {
    let worker_by_device = workers
        .iter()
        .map(|worker| (worker.device_id.as_str(), worker))
        .collect::<BTreeMap<_, _>>();

    let mut next_assignments = Vec::with_capacity(assignments.len());
    let mut events = Vec::new();
    let mut telemetry = SchedulerTelemetry {
        runnable_assignments: 0,
        blocked_assignments: 0,
        stale_version_blocks: 0,
        stale_policy_blocks: 0,
        fairness_blocks: 0,
        requeued_after_loss: 0,
        requeued_after_restart: 0,
    };

    for assignment in assignments {
        let mut next = assignment.clone();

        if assignment_lease_expired(assignment, observed_at) {
            reclaim_assignment(
                network_id,
                observed_at,
                &mut next,
                &mut telemetry,
                &mut events,
                ReclaimReason {
                    event_kind: "assignment_requeued_after_lease_expiry",
                    stale_work_action: Some(StaleWorkAction::ReleaseLease),
                    detail: "lease expired before assignment was acknowledged".to_string(),
                },
            );
        }

        if let Some(device_id) = next.leased_to_device_id.clone() {
            match worker_by_device.get(device_id.as_str()) {
                Some(worker) if worker.online => {
                    if next.lease_epoch != Some(worker.restart_epoch) {
                        reclaim_assignment(
                            network_id,
                            observed_at,
                            &mut next,
                            &mut telemetry,
                            &mut events,
                            ReclaimReason {
                                event_kind: "assignment_requeued_after_restart",
                                stale_work_action: Some(StaleWorkAction::ReleaseLease),
                                detail: format!(
                                    "{} restarted before claim completion",
                                    worker.device_id
                                ),
                            },
                        );
                    }
                }
                _ => {
                    reclaim_assignment(
                        network_id,
                        observed_at,
                        &mut next,
                        &mut telemetry,
                        &mut events,
                        ReclaimReason {
                            event_kind: "assignment_requeued_after_loss",
                            stale_work_action: Some(StaleWorkAction::ReleaseLease),
                            detail: format!("{} lost during lease", device_id),
                        },
                    );
                }
            }
        }

        if let Some(device_id) = next.active_on_device_id.clone() {
            match worker_by_device.get(device_id.as_str()) {
                Some(worker) if worker.online && next.lease_epoch == Some(worker.restart_epoch) => {
                }
                Some(worker) if worker.online => {
                    reclaim_assignment(
                        network_id,
                        observed_at,
                        &mut next,
                        &mut telemetry,
                        &mut events,
                        ReclaimReason {
                            event_kind: "assignment_requeued_after_active_restart",
                            stale_work_action: Some(StaleWorkAction::RequeueSegment),
                            detail: format!(
                                "{} restarted while assignment was active",
                                worker.device_id
                            ),
                        },
                    );
                }
                _ => {
                    reclaim_assignment(
                        network_id,
                        observed_at,
                        &mut next,
                        &mut telemetry,
                        &mut events,
                        ReclaimReason {
                            event_kind: "assignment_requeued_after_active_loss",
                            stale_work_action: Some(StaleWorkAction::RequeueSegment),
                            detail: format!("{} lost while assignment was active", device_id),
                        },
                    );
                }
            }
        }

        if next.is_runnable() {
            telemetry.runnable_assignments += 1;
        }
        if next.readiness_blocked_reason().is_some() {
            telemetry.blocked_assignments += 1;
        }

        next_assignments.push(next);
    }

    SchedulerReconciliation {
        assignments: next_assignments,
        telemetry,
        events,
    }
}

pub fn reconcile_assignments_with_resource_state(
    network_id: &str,
    observed_at: &str,
    workers: &[SchedulerWorkerState],
    assignments: &[SchedulerAssignmentState],
    dataset_leases: &[DatasetShardLeaseRecord],
    replay_ingestions: &[ReplayTraceIngestionRecord],
    replay_indexes: &[ReplayTraceIndexRecord],
) -> SchedulerReconciliation {
    let hydrated = hydrate_resource_state(
        assignments,
        dataset_leases,
        replay_ingestions,
        replay_indexes,
    );
    reconcile_assignments(network_id, observed_at, workers, &hydrated)
}

fn assignment_lease_expired(assignment: &SchedulerAssignmentState, observed_at: &str) -> bool {
    assignment
        .lease_expires_at
        .as_deref()
        .map(|lease_expires_at| lease_expires_at <= observed_at)
        .unwrap_or(false)
        && assignment.leased_to_device_id.is_some()
        && assignment.active_on_device_id.is_none()
}

struct ReclaimReason {
    event_kind: &'static str,
    stale_work_action: Option<StaleWorkAction>,
    detail: String,
}

fn reclaim_assignment(
    network_id: &str,
    observed_at: &str,
    assignment: &mut SchedulerAssignmentState,
    telemetry: &mut SchedulerTelemetry,
    events: &mut Vec<SchedulerEventEmission>,
    reason: ReclaimReason,
) {
    assignment.active_on_device_id = None;
    assignment.leased_to_device_id = None;
    assignment.lease_epoch = None;
    assignment.lease_expires_at = None;
    assignment.candidate.status = "queued".to_string();

    if reason.event_kind.contains("restart") {
        telemetry.requeued_after_restart += 1;
    } else {
        telemetry.requeued_after_loss += 1;
    }

    events.push(SchedulerEventEmission {
        network_id: network_id.to_string(),
        job_id: Some(assignment.candidate.job_id.clone()),
        session_id: Some(assignment.candidate.session_id.clone()),
        event_kind: reason.event_kind.to_string(),
        stale_work_action: reason.stale_work_action,
        detail: Some(reason.detail),
        created_at: observed_at.to_string(),
    });
}

fn blocked_reason_for_assignment(
    worker: &SchedulerWorkerState,
    assignment: &SchedulerAssignmentState,
    claim_mode: WorkClaimMode,
    fairness: &SchedulerFairnessSnapshot,
) -> Option<SchedulerBlockedReason> {
    if !worker.online {
        return Some(SchedulerBlockedReason::WorkerOffline);
    }
    if !assignment.queue.is_compatible_with_claim_mode(claim_mode)
        || !assignment
            .queue
            .is_compatible_with_claim_mode(assignment.candidate.claim_mode)
    {
        return Some(SchedulerBlockedReason::ClaimModeMismatch);
    }
    if assignment.queue
        != SchedulerQueueKind::for_role_and_workload(
            assignment.required_role,
            assignment.candidate.workload_kind,
        )
    {
        return Some(SchedulerBlockedReason::QueueMismatch);
    }
    if !worker.supported_roles.contains(&assignment.required_role) {
        return Some(SchedulerBlockedReason::RoleMismatch);
    }
    if let Some(reason) = assignment.readiness_blocked_reason() {
        return Some(reason);
    }
    if let Some(lease_owner) = assignment.leased_to_device_id.as_deref() {
        if lease_owner != worker.device_id {
            return Some(SchedulerBlockedReason::LeaseHeldByPeer);
        }
    }
    if assignment.active_on_device_id.is_some() {
        return Some(SchedulerBlockedReason::AlreadyRunning);
    }
    if assignment.required_capacity_units > worker.available_capacity_units() {
        return Some(SchedulerBlockedReason::InsufficientCapacity);
    }
    if let Some(preferred_device_id) = assignment.preferred_device_id.as_deref() {
        if preferred_device_id != worker.device_id {
            return Some(SchedulerBlockedReason::NotEligible);
        }
    }
    if !assignment.eligible_device_ids.is_empty()
        && !assignment
            .eligible_device_ids
            .iter()
            .any(|device_id| device_id == &worker.device_id)
    {
        return Some(SchedulerBlockedReason::NotEligible);
    }
    if !worker
        .loaded_model_version_ids
        .iter()
        .any(|model_version_id| model_version_id == &assignment.required_model_version_id)
    {
        return Some(SchedulerBlockedReason::StaleVersion);
    }
    if assignment.required_policy_version.is_some()
        && assignment.required_policy_version != worker.active_policy_version
    {
        return Some(SchedulerBlockedReason::StalePolicy);
    }
    if worker.active_assignment_count > 0
        && assignment.queue == SchedulerQueueKind::Rollout
        && worker.available_capacity_units() < assignment.required_capacity_units
    {
        return Some(SchedulerBlockedReason::WorkerBusy);
    }
    fairness_block_reason(assignment, fairness)
}

fn hydrate_resource_state(
    assignments: &[SchedulerAssignmentState],
    dataset_leases: &[DatasetShardLeaseRecord],
    replay_ingestions: &[ReplayTraceIngestionRecord],
    replay_indexes: &[ReplayTraceIndexRecord],
) -> Vec<SchedulerAssignmentState> {
    assignments
        .iter()
        .cloned()
        .map(|assignment| {
            hydrate_assignment_resource_state(
                assignment,
                dataset_leases,
                replay_ingestions,
                replay_indexes,
            )
        })
        .collect()
}

fn hydrate_assignment_resource_state(
    mut assignment: SchedulerAssignmentState,
    dataset_leases: &[DatasetShardLeaseRecord],
    replay_ingestions: &[ReplayTraceIngestionRecord],
    replay_indexes: &[ReplayTraceIndexRecord],
) -> SchedulerAssignmentState {
    let mut dataset_binding = SchedulerDatasetBindingState {
        required_dataset_shard_ids: Vec::new(),
        lease_owner_device_ids: Vec::new(),
        missing_dataset_shard_ids: Vec::new(),
        stale_dataset_shard_ids: Vec::new(),
    };
    let mut replay_binding = SchedulerReplayBindingState {
        required_replay_trace_ids: Vec::new(),
        ready_replay_trace_ids: Vec::new(),
        missing_replay_trace_ids: Vec::new(),
        stale_replay_trace_ids: Vec::new(),
    };

    if !assignment.candidate.assignment_id.is_empty() {
        let required_shards = assignment.required_dataset_shard_ids.clone();
        dataset_binding.required_dataset_shard_ids = required_shards.clone();
        for dataset_shard_id in required_shards {
            match latest_dataset_lease(
                dataset_leases,
                &assignment.candidate.job_id,
                &assignment.candidate.session_id,
                &assignment.candidate.assignment_id,
                &dataset_shard_id,
            ) {
                Some(lease)
                    if matches!(
                        lease.state,
                        DataLeaseState::Active | DataLeaseState::Released
                    ) =>
                {
                    dataset_binding
                        .lease_owner_device_ids
                        .push(lease.owner_device_id.clone());
                }
                Some(_) => dataset_binding
                    .stale_dataset_shard_ids
                    .push(dataset_shard_id),
                None => dataset_binding
                    .missing_dataset_shard_ids
                    .push(dataset_shard_id),
            }
        }

        dataset_binding.lease_owner_device_ids.sort();
        dataset_binding.lease_owner_device_ids.dedup();

        if !dataset_binding.required_dataset_shard_ids.is_empty() {
            assignment.dataset_ready = dataset_binding.missing_dataset_shard_ids.is_empty()
                && dataset_binding.stale_dataset_shard_ids.is_empty()
                && dataset_binding.lease_owner_device_ids.len() == 1;
            if assignment.dataset_ready {
                if let Some(owner_device_id) = dataset_binding.lease_owner_device_ids.first() {
                    assignment.preferred_device_id = Some(owner_device_id.clone());
                    assignment.eligible_device_ids = vec![owner_device_id.clone()];
                }
            }
            assignment.dataset_binding = Some(dataset_binding);
        }

        let required_replays = assignment.required_replay_trace_ids.clone();
        replay_binding.required_replay_trace_ids = required_replays.clone();
        for replay_trace_id in required_replays {
            match (
                latest_replay_ingestion_record(
                    replay_ingestions,
                    &assignment.candidate.job_id,
                    &replay_trace_id,
                ),
                latest_replay_index_record(
                    replay_indexes,
                    &assignment.candidate.job_id,
                    &replay_trace_id,
                ),
            ) {
                (Some(ingestion), Some(index))
                    if ingestion.state == ReplayTraceState::Ready
                        && ingestion.integrity_status == ReplayIntegrityStatus::Verified
                        && index.state == ReplayTraceState::Ready
                        && index.integrity_status == ReplayIntegrityStatus::Verified =>
                {
                    replay_binding.ready_replay_trace_ids.push(replay_trace_id);
                }
                (None, _) | (_, None) => replay_binding
                    .missing_replay_trace_ids
                    .push(replay_trace_id),
                _ => replay_binding.stale_replay_trace_ids.push(replay_trace_id),
            }
        }

        if !replay_binding.required_replay_trace_ids.is_empty() {
            assignment.replay_ready = replay_binding.missing_replay_trace_ids.is_empty()
                && replay_binding.stale_replay_trace_ids.is_empty();
            assignment.replay_binding = Some(replay_binding);
        }
    }

    assignment
}
fn latest_dataset_lease<'a>(
    dataset_leases: &'a [DatasetShardLeaseRecord],
    job_id: &str,
    session_id: &str,
    assignment_id: &str,
    dataset_shard_id: &str,
) -> Option<&'a DatasetShardLeaseRecord> {
    dataset_leases
        .iter()
        .filter(|lease| {
            lease.job_id == job_id
                && lease.session_id == session_id
                && lease.assignment_id == assignment_id
                && lease.dataset_shard_id == dataset_shard_id
        })
        .max_by(|left, right| left.updated_at.cmp(&right.updated_at))
}

fn latest_replay_ingestion_record<'a>(
    replay_ingestions: &'a [ReplayTraceIngestionRecord],
    job_id: &str,
    replay_trace_id: &str,
) -> Option<&'a ReplayTraceIngestionRecord> {
    replay_ingestions
        .iter()
        .filter(|record| record.job_id == job_id && record.replay_trace_id == replay_trace_id)
        .max_by(|left, right| left.updated_at.cmp(&right.updated_at))
}

fn latest_replay_index_record<'a>(
    replay_indexes: &'a [ReplayTraceIndexRecord],
    job_id: &str,
    replay_trace_id: &str,
) -> Option<&'a ReplayTraceIndexRecord> {
    replay_indexes
        .iter()
        .filter(|record| record.job_id == job_id && record.replay_trace_id == replay_trace_id)
        .max_by(|left, right| left.created_at.cmp(&right.created_at))
}

fn fairness_block_reason(
    assignment: &SchedulerAssignmentState,
    fairness: &SchedulerFairnessSnapshot,
) -> Option<SchedulerBlockedReason> {
    let submitter_jobs = fairness
        .active_jobs_by_submitter
        .iter()
        .find(|(submitter_id, _)| submitter_id == &assignment.submitter_id)
        .map(|(_, count)| *count)
        .unwrap_or_default();
    if submitter_jobs >= fairness.submitter_active_job_soft_cap {
        return Some(SchedulerBlockedReason::FairnessSubmitterCap);
    }

    let pool_jobs = fairness
        .active_jobs_by_pool
        .iter()
        .find(|(pool_id, _)| pool_id == &assignment.pool_id)
        .map(|(_, count)| *count)
        .unwrap_or_default();
    if pool_jobs >= fairness.pool_active_job_soft_cap {
        return Some(SchedulerBlockedReason::FairnessPoolCap);
    }

    let workload_jobs = fairness
        .active_jobs_by_workload
        .iter()
        .find(|(workload_kind, _)| workload_kind == &assignment.candidate.workload_kind)
        .map(|(_, count)| *count)
        .unwrap_or_default();
    if workload_jobs >= fairness.workload_active_job_soft_cap {
        return Some(SchedulerBlockedReason::FairnessWorkloadCap);
    }

    let model_jobs = fairness
        .active_jobs_by_model
        .iter()
        .find(|(model_key, _)| model_key == &assignment.model_key)
        .map(|(_, count)| *count)
        .unwrap_or_default();
    if model_jobs >= fairness.model_active_job_soft_cap {
        return Some(SchedulerBlockedReason::FairnessModelCap);
    }

    let model_capacity = fairness
        .active_capacity_by_model
        .iter()
        .find(|(model_key, _)| model_key == &assignment.model_key)
        .map(|(_, count)| *count)
        .unwrap_or_default();
    if model_capacity.saturating_add(assignment.required_capacity_units)
        > fairness.capacity_unit_soft_cap
    {
        return Some(SchedulerBlockedReason::FairnessModelCap);
    }

    None
}

fn rank_assignment_score(
    mode: &SchedulerPolicyMode,
    assignment: &SchedulerAssignmentState,
    worker: Option<&SchedulerWorkerState>,
    assignments: &[SchedulerAssignmentState],
) -> i64 {
    let age_bonus = assignments
        .iter()
        .filter(|other| other.candidate.created_at >= assignment.candidate.created_at)
        .count() as i64;
    let queue_bonus = match assignment.queue {
        SchedulerQueueKind::Checkpoint => 500,
        SchedulerQueueKind::Learner => 450,
        SchedulerQueueKind::Verifier => 425,
        SchedulerQueueKind::Rollout => 400,
        SchedulerQueueKind::Evaluation => 350,
    };
    let locality_bonus = worker
        .and_then(|worker| {
            assignment
                .preferred_device_id
                .as_ref()
                .map(|preferred| preferred == &worker.device_id)
        })
        .map(|is_preferred| if is_preferred { 40 } else { 0 })
        .unwrap_or(0);
    let capacity_bonus = worker
        .map(|worker| {
            let spare = worker
                .available_capacity_units()
                .saturating_sub(assignment.required_capacity_units);
            -(spare as i64)
        })
        .unwrap_or(0);

    let mode_bonus = match mode {
        SchedulerPolicyMode::FitFirst => capacity_bonus,
        SchedulerPolicyMode::ThroughputFirst => (assignment.required_capacity_units as i64) * 4,
        SchedulerPolicyMode::LatencyFirst => 100 - (assignment.required_capacity_units as i64),
        SchedulerPolicyMode::ResilientEdge => {
            if assignment.recovery_ready && assignment.transfer_ready {
                120
            } else {
                0
            }
        }
    };

    queue_bonus + age_bonus + locality_bonus + mode_bonus
}

fn map_job_counts(map: BTreeMap<String, BTreeSet<String>>) -> Vec<(String, u32)> {
    map.into_iter()
        .map(|(key, jobs)| (key, jobs.len() as u32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{DataLeaseState, ReplayIntegrityStatus, ReplayTraceState};
    use crate::persistence::{
        DatasetShardLeaseRecord, ReplayTraceIndexRecord, ReplayTraceIngestionRecord,
    };

    fn worker(
        device_id: &str,
        pool_id: &str,
        roles: Vec<RoleKind>,
        models: Vec<&str>,
    ) -> SchedulerWorkerState {
        SchedulerWorkerState {
            device_id: device_id.to_string(),
            pool_id: pool_id.to_string(),
            online: true,
            capacity_units: 8,
            supported_roles: roles,
            loaded_model_version_ids: models.into_iter().map(str::to_string).collect(),
            active_policy_version: Some("policy-v2".to_string()),
            active_assignment_count: 0,
            active_capacity_units: 0,
            restart_epoch: 7,
        }
    }

    fn candidate(
        assignment_id: &str,
        job_id: &str,
        session_id: &str,
        workload_kind: WorkloadKind,
        created_at: &str,
    ) -> SchedulerWorkCandidate {
        SchedulerWorkCandidate {
            assignment_id: assignment_id.to_string(),
            job_id: job_id.to_string(),
            session_id: session_id.to_string(),
            workload_kind,
            runtime_mode: RuntimeMode::ThroughputFirst,
            submitted_by_device_id: "submitter-a".to_string(),
            created_at: created_at.to_string(),
            assigned_at: "2026-07-01T12:00:00Z".to_string(),
            claim_mode: WorkClaimMode::Any,
            status: "queued".to_string(),
        }
    }

    fn assignment(
        candidate: SchedulerWorkCandidate,
        submitter_id: &str,
        pool_id: &str,
        role: RoleKind,
        model_key: &str,
    ) -> SchedulerAssignmentState {
        SchedulerAssignmentState {
            queue: SchedulerQueueKind::for_role_and_workload(role, candidate.workload_kind),
            required_role: role,
            required_model_version_id: model_key.to_string(),
            required_policy_version: Some("policy-v2".to_string()),
            submitter_id: submitter_id.to_string(),
            pool_id: pool_id.to_string(),
            model_key: model_key.to_string(),
            required_capacity_units: 2,
            required_dataset_shard_ids: Vec::new(),
            required_replay_trace_ids: Vec::new(),
            queue_present: true,
            dataset_ready: true,
            replay_ready: true,
            checkpoint_ready: true,
            policy_ready: true,
            transfer_ready: true,
            candidate,
            cohort_ready: true,
            recovery_ready: true,
            topology_ready: true,
            dataset_binding: None,
            replay_binding: None,
            leased_to_device_id: None,
            lease_epoch: None,
            lease_expires_at: None,
            active_on_device_id: None,
            preferred_device_id: None,
            eligible_device_ids: Vec::new(),
        }
    }

    fn context(claim_mode: WorkClaimMode) -> SchedulerClaimContext {
        SchedulerClaimContext {
            request: ClaimWorkAssignmentRequest {
                device_id: "worker-1".to_string(),
                network_id: "net-1".to_string(),
                claim_mode,
                include_queue_state: true,
                include_work_session: true,
            },
            policy: WorkSchedulingPolicy::default(),
            mode: SchedulerPolicyMode::FitFirst,
            runtime_mode: Some(RuntimeMode::ThroughputFirst),
            claim_mode: Some(claim_mode),
        }
    }

    #[test]
    fn fairness_blocks_repeat_submitter_and_selects_other_ready_work() {
        let worker = worker(
            "worker-1",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        let mut active = assignment(
            candidate(
                "assign-active",
                "job-active",
                "session-active",
                WorkloadKind::Sft,
                "2026-07-01T10:00:00Z",
            ),
            "submitter-a",
            "pool-a",
            RoleKind::Learner,
            "model-b",
        );
        active.leased_to_device_id = Some("worker-9".to_string());

        let blocked = assignment(
            candidate(
                "assign-blocked",
                "job-blocked",
                "session-blocked",
                WorkloadKind::Sft,
                "2026-07-01T10:01:00Z",
            ),
            "submitter-a",
            "pool-b",
            RoleKind::Learner,
            "model-a",
        );
        let selected = assignment(
            candidate(
                "assign-selected",
                "job-selected",
                "session-selected",
                WorkloadKind::Sft,
                "2026-07-01T10:02:00Z",
            ),
            "submitter-b",
            "pool-b",
            RoleKind::Learner,
            "model-a",
        );

        let result = schedule_claim(
            &context(WorkClaimMode::Learner),
            &worker,
            &[active, blocked, selected],
        );

        assert_eq!(
            result.decision.selected_assignment_id.as_deref(),
            Some("assign-selected")
        );
        assert!(result.decision.blocked.iter().any(|entry| {
            entry.assignment_id == "assign-blocked"
                && entry.reason == SchedulerBlockedReason::FairnessSubmitterCap
        }));
    }

    #[test]
    fn claim_logic_surfaces_role_and_version_mismatches() {
        let worker = worker(
            "worker-1",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        let role_mismatch = assignment(
            candidate(
                "assign-actor",
                "job-actor",
                "session-actor",
                WorkloadKind::RlRollout,
                "2026-07-01T10:00:00Z",
            ),
            "submitter-a",
            "pool-a",
            RoleKind::Actor,
            "model-a",
        );
        let stale_version = assignment(
            candidate(
                "assign-stale",
                "job-stale",
                "session-stale",
                WorkloadKind::Sft,
                "2026-07-01T10:01:00Z",
            ),
            "submitter-b",
            "pool-a",
            RoleKind::Learner,
            "model-b",
        );

        let result = schedule_claim(
            &context(WorkClaimMode::Any),
            &worker,
            &[role_mismatch, stale_version],
        );

        assert!(result.decision.selected_assignment_id.is_none());
        assert!(result.decision.blocked.iter().any(|entry| {
            entry.assignment_id == "assign-actor"
                && entry.reason == SchedulerBlockedReason::RoleMismatch
        }));
        assert!(result.decision.blocked.iter().any(|entry| {
            entry.assignment_id == "assign-stale"
                && entry.reason == SchedulerBlockedReason::StaleVersion
        }));
    }

    #[test]
    fn reconciliation_requeues_after_worker_loss_and_restart() {
        let lost_worker = worker(
            "worker-lost",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        let mut lost_worker = lost_worker;
        lost_worker.online = false;
        let mut lost_assignment = assignment(
            candidate(
                "assign-lost",
                "job-lost",
                "session-lost",
                WorkloadKind::Sft,
                "2026-07-01T10:00:00Z",
            ),
            "submitter-a",
            "pool-a",
            RoleKind::Learner,
            "model-a",
        );
        lost_assignment.leased_to_device_id = Some("worker-lost".to_string());
        lost_assignment.lease_epoch = Some(7);
        lost_assignment.candidate.status = "leased".to_string();

        let mut restarted_assignment = assignment(
            candidate(
                "assign-restart",
                "job-restart",
                "session-restart",
                WorkloadKind::Sft,
                "2026-07-01T10:01:00Z",
            ),
            "submitter-b",
            "pool-a",
            RoleKind::Learner,
            "model-a",
        );
        restarted_assignment.active_on_device_id = Some("worker-live".to_string());
        restarted_assignment.lease_epoch = Some(2);
        restarted_assignment.candidate.status = "active".to_string();

        let mut restarted_worker = worker(
            "worker-live",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        restarted_worker.restart_epoch = 3;

        let reconciliation = reconcile_assignments(
            "net-1",
            "2026-07-01T12:05:00Z",
            &[restarted_worker, lost_worker],
            &[lost_assignment, restarted_assignment],
        );

        assert_eq!(reconciliation.telemetry.requeued_after_loss, 1);
        assert_eq!(reconciliation.telemetry.requeued_after_restart, 1);
        assert!(reconciliation.assignments.iter().all(|assignment| {
            assignment.leased_to_device_id.is_none() && assignment.active_on_device_id.is_none()
        }));
        assert!(reconciliation
            .events
            .iter()
            .any(|event| event.event_kind == "assignment_requeued_after_active_restart"));
        assert!(reconciliation.events.iter().any(|event| {
            event.event_kind == "assignment_requeued_after_loss"
                && event.stale_work_action == Some(StaleWorkAction::ReleaseLease)
        }));
        assert!(reconciliation.events.iter().any(|event| {
            event.event_kind == "assignment_requeued_after_active_restart"
                && event.stale_work_action == Some(StaleWorkAction::RequeueSegment)
        }));
    }

    #[test]
    fn reconciliation_reclaims_expired_leases_for_reassignment() {
        let worker = worker(
            "worker-1",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        let mut expired_assignment = assignment(
            candidate(
                "assign-expired",
                "job-expired",
                "session-expired",
                WorkloadKind::Sft,
                "2026-07-01T10:00:00Z",
            ),
            "submitter-a",
            "pool-a",
            RoleKind::Learner,
            "model-a",
        );
        expired_assignment.leased_to_device_id = Some("worker-1".to_string());
        expired_assignment.lease_epoch = Some(7);
        expired_assignment.lease_expires_at = Some("2026-07-01T12:04:59Z".to_string());
        expired_assignment.candidate.status = "leased".to_string();

        let reconciliation = reconcile_assignments(
            "net-1",
            "2026-07-01T12:05:00Z",
            &[worker],
            &[expired_assignment],
        );

        assert_eq!(reconciliation.telemetry.requeued_after_loss, 1);
        assert_eq!(reconciliation.telemetry.requeued_after_restart, 0);
        assert_eq!(reconciliation.telemetry.runnable_assignments, 1);
        assert_eq!(reconciliation.assignments[0].candidate.status, "queued");
        assert!(reconciliation.assignments[0].leased_to_device_id.is_none());
        assert!(reconciliation.assignments[0].lease_expires_at.is_none());
        assert!(reconciliation.events.iter().any(|event| {
            event.event_kind == "assignment_requeued_after_lease_expiry"
                && event.stale_work_action == Some(StaleWorkAction::ReleaseLease)
        }));
    }

    #[test]
    fn snapshot_counts_queue_depths_and_blocked_reasons() {
        let workers = vec![
            worker(
                "worker-1",
                "pool-a",
                vec![RoleKind::Learner],
                vec!["model-a"],
            ),
            worker("worker-2", "pool-a", vec![RoleKind::Actor], vec!["model-b"]),
        ];
        let ready = assignment(
            candidate(
                "assign-ready",
                "job-ready",
                "session-ready",
                WorkloadKind::Sft,
                "2026-07-01T10:00:00Z",
            ),
            "submitter-a",
            "pool-a",
            RoleKind::Learner,
            "model-a",
        );
        let mut blocked = assignment(
            candidate(
                "assign-blocked",
                "job-blocked",
                "session-blocked",
                WorkloadKind::RlRollout,
                "2026-07-01T10:01:00Z",
            ),
            "submitter-b",
            "pool-a",
            RoleKind::Actor,
            "model-b",
        );
        blocked.dataset_ready = false;

        let snapshot = build_scheduler_snapshot(
            &WorkSchedulingPolicy::default(),
            &workers,
            &[ready, blocked],
        );

        assert_eq!(snapshot.pressure.runnable_assignments, 1);
        assert_eq!(snapshot.pressure.blocked_assignments, 1);
        assert!(snapshot.blocked_reasons.iter().any(|entry| {
            entry.queue == SchedulerQueueKind::Rollout
                && entry.reason == SchedulerBlockedReason::WaitingForDataset
                && entry.count == 1
        }));
    }

    #[test]
    fn persisted_dataset_lease_owner_constrains_scheduler_claim() {
        let worker_1 = worker(
            "worker-1",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        let worker_2 = worker(
            "worker-2",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        let mut assignment = assignment(
            candidate(
                "assign-dataset",
                "job-dataset",
                "session-dataset",
                WorkloadKind::Sft,
                "2026-07-01T10:00:00Z",
            ),
            "submitter-a",
            "pool-a",
            RoleKind::Learner,
            "model-a",
        );
        assignment.required_dataset_shard_ids = vec!["dataset-1".to_string()];
        assignment.dataset_ready = false;

        let leases = vec![DatasetShardLeaseRecord {
            lease_id: "lease-1".to_string(),
            dataset_shard_id: "dataset-1".to_string(),
            job_id: "job-dataset".to_string(),
            session_id: "session-dataset".to_string(),
            assignment_id: "assign-dataset".to_string(),
            owner_device_id: "worker-2".to_string(),
            owner_role: RoleKind::Learner,
            state: DataLeaseState::Active,
            lease_epoch: 1,
            cursor_id: Some("cursor-1".to_string()),
            lease_expires_at: Some("2026-07-01T12:10:00Z".to_string()),
            last_heartbeat_at: Some("2026-07-01T12:00:00Z".to_string()),
            requeue_reason: None,
            requeue_count: 0,
            updated_at: "2026-07-01T12:00:00Z".to_string(),
        }];

        let result_wrong = schedule_claim_with_resource_state(
            &context(WorkClaimMode::Learner),
            &worker_1,
            &[assignment.clone()],
            &leases,
            &[],
            &[],
        );
        assert!(result_wrong.decision.selected_assignment_id.is_none());
        assert!(result_wrong.decision.blocked.iter().any(|entry| {
            entry.assignment_id == "assign-dataset"
                && entry.reason == SchedulerBlockedReason::NotEligible
        }));

        let result_right = schedule_claim_with_resource_state(
            &context(WorkClaimMode::Learner),
            &worker_2,
            &[assignment],
            &leases,
            &[],
            &[],
        );
        assert_eq!(
            result_right.decision.selected_assignment_id.as_deref(),
            Some("assign-dataset")
        );
    }

    #[test]
    fn persisted_replay_index_gates_scheduler_readiness() {
        let worker = worker(
            "worker-1",
            "pool-a",
            vec![RoleKind::Learner],
            vec!["model-a"],
        );
        let mut assignment = assignment(
            candidate(
                "assign-replay",
                "job-replay",
                "session-replay",
                WorkloadKind::RlLearn,
                "2026-07-01T10:00:00Z",
            ),
            "submitter-a",
            "pool-a",
            RoleKind::Learner,
            "model-a",
        );
        assignment.required_replay_trace_ids = vec!["replay-1".to_string()];
        assignment.replay_ready = false;

        let blocked = schedule_claim_with_resource_state(
            &context(WorkClaimMode::Learner),
            &worker,
            &[assignment.clone()],
            &[],
            &[ReplayTraceIngestionRecord {
                ingestion_id: "ingest-1".to_string(),
                replay_trace_id: "replay-1".to_string(),
                job_id: "job-replay".to_string(),
                state: ReplayTraceState::Indexing,
                integrity_status: ReplayIntegrityStatus::Pending,
                sample_count: 128,
                token_count: 4096,
                actor_model_version_id: "model-a".to_string(),
                reference_model_version_id: None,
                reward_model_version_id: None,
                content_hash: "hash".to_string(),
                storage_uri: "s3://replay-1".to_string(),
                indexed_at: None,
                created_at: "2026-07-01T10:00:00Z".to_string(),
                updated_at: "2026-07-01T10:01:00Z".to_string(),
            }],
            &[],
        );
        assert!(blocked.decision.selected_assignment_id.is_none());
        assert!(blocked.decision.blocked.iter().any(|entry| {
            entry.assignment_id == "assign-replay"
                && entry.reason == SchedulerBlockedReason::WaitingForReplay
        }));

        let ready = schedule_claim_with_resource_state(
            &context(WorkClaimMode::Learner),
            &worker,
            &[assignment],
            &[],
            &[ReplayTraceIngestionRecord {
                ingestion_id: "ingest-1".to_string(),
                replay_trace_id: "replay-1".to_string(),
                job_id: "job-replay".to_string(),
                state: ReplayTraceState::Ready,
                integrity_status: ReplayIntegrityStatus::Verified,
                sample_count: 128,
                token_count: 4096,
                actor_model_version_id: "model-a".to_string(),
                reference_model_version_id: None,
                reward_model_version_id: None,
                content_hash: "hash".to_string(),
                storage_uri: "s3://replay-1".to_string(),
                indexed_at: Some("2026-07-01T10:02:00Z".to_string()),
                created_at: "2026-07-01T10:00:00Z".to_string(),
                updated_at: "2026-07-01T10:02:00Z".to_string(),
            }],
            &[ReplayTraceIndexRecord {
                index_id: "index-1".to_string(),
                replay_trace_id: "replay-1".to_string(),
                job_id: "job-replay".to_string(),
                state: ReplayTraceState::Ready,
                integrity_status: ReplayIntegrityStatus::Verified,
                actor_model_version_id: "model-a".to_string(),
                reference_model_version_id: None,
                reward_model_version_id: None,
                sample_count: 128,
                token_count: 4096,
                content_hash: "hash".to_string(),
                dedup_key: "job-replay:hash".to_string(),
                created_at: "2026-07-01T10:02:00Z".to_string(),
            }],
        );
        assert_eq!(
            ready.decision.selected_assignment_id.as_deref(),
            Some("assign-replay")
        );
    }
}
