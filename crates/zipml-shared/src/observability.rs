use serde::{Deserialize, Serialize};

use crate::runtime::{RoleKind, WorkloadKind};
use crate::scheduler::SchedulerBlockedReason;
use crate::transport::TransportDataplaneStatus;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    Counter,
    Gauge,
    Histogram,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MetricUnit {
    Count,
    Bytes,
    Milliseconds,
    Ratio,
    TokensPerSecond,
    Items,
    Versions,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryScope {
    Job,
    Role,
    Planner,
    Scheduler,
    Provider,
    Transport,
    Checkpoint,
    Recovery,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EventSeverity {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EventCategory {
    Lifecycle,
    BlockedReason,
    Versioning,
    Replay,
    Checkpoint,
    Recovery,
    Planner,
    Scheduler,
    Provider,
    Transport,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    SchedulerStall,
    ReplayPressure,
    CheckpointPressure,
    ProviderRejection,
    TransportCongestion,
    RecoveryChurn,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MetricDefinition {
    pub name: String,
    pub summary: String,
    pub kind: MetricKind,
    pub unit: MetricUnit,
    #[serde(default)]
    pub scopes: Vec<TelemetryScope>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alert_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StructuredEventField {
    pub key: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StructuredEvent {
    pub event_name: String,
    pub severity: EventSeverity,
    pub category: EventCategory,
    pub observed_at: String,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workload_kind: Option<WorkloadKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<RoleKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<SchedulerBlockedReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_trace_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<StructuredEventField>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JobTelemetrySnapshot {
    pub job_id: String,
    pub network_id: String,
    pub workload_kind: WorkloadKind,
    pub version_skew_count: u32,
    pub replay_lag_items: u64,
    pub checkpoint_backlog_count: u32,
    pub recovery_inflight_count: u32,
    pub scheduler_blocked_count: u32,
    pub planner_replan_count: u32,
    pub tokens_per_second: Option<f64>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoleTelemetrySnapshot {
    pub network_id: String,
    pub job_id: String,
    pub role: RoleKind,
    pub group_id: String,
    pub scheduled_workers: u32,
    pub active_workers: u32,
    pub blocked_workers: u32,
    pub replay_lag_items: u64,
    pub version_skew_count: u32,
    pub mean_batch_latency_ms: Option<u64>,
    pub mean_tokens_per_second: Option<f64>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlannerTelemetrySnapshot {
    pub network_id: String,
    pub planning_attempt_count: u32,
    pub invalid_plan_rejection_count: u32,
    pub mixed_provider_plan_count: u32,
    pub checkpoint_locality_mismatch_count: u32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerTelemetrySnapshot {
    pub network_id: String,
    pub runnable_work_items: u32,
    pub blocked_work_items: u32,
    pub leased_work_items: u32,
    pub fairness_soft_cap_hits: u32,
    pub stale_policy_rejection_count: u32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProviderTelemetrySnapshot {
    pub network_id: String,
    pub provider: String,
    pub compatibility_class: String,
    pub rejection_count: u32,
    pub low_vram_rejection_count: u32,
    pub runtime_bind_failure_count: u32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportTelemetrySnapshot {
    pub network_id: String,
    pub queue_depth: u32,
    pub dropped_payload_count: u32,
    pub throttled_payload_count: u32,
    pub bytes_in_flight: u64,
    pub updated_at: String,
}

impl TransportTelemetrySnapshot {
    pub fn from_dataplane(status: &TransportDataplaneStatus) -> Self {
        let queue_depth = status
            .classes
            .iter()
            .map(|class| {
                class
                    .ingress_depth_items
                    .saturating_add(class.egress_depth_items)
            })
            .sum();
        let dropped_payload_count = status
            .classes
            .iter()
            .map(|class| class.dropped_items)
            .sum::<u64>()
            .min(u64::from(u32::MAX)) as u32;
        let throttled_payload_count = status
            .classes
            .iter()
            .filter(|class| class.current_bandwidth_bytes_per_sec.is_some())
            .count()
            .min(usize::try_from(u32::MAX).unwrap_or(usize::MAX))
            as u32;
        let bytes_in_flight = status
            .classes
            .iter()
            .map(|class| {
                class
                    .ingress_depth_bytes
                    .saturating_add(class.egress_depth_bytes)
            })
            .sum();

        Self {
            network_id: status.network_id.clone(),
            queue_depth,
            dropped_payload_count,
            throttled_payload_count,
            bytes_in_flight,
            updated_at: status.observed_at.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointTelemetrySnapshot {
    pub network_id: String,
    pub published_checkpoint_count: u32,
    pub failed_checkpoint_count: u32,
    pub fallback_transfer_count: u32,
    pub restore_failure_count: u32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveryTelemetrySnapshot {
    pub network_id: String,
    pub inflight_recoveries: u32,
    pub failed_recoveries: u32,
    pub cooldown_count: u32,
    pub recent_role_loss_count: u32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TelemetryCoverageRequirement {
    pub surface: String,
    #[serde(default)]
    pub required_metrics: Vec<String>,
    #[serde(default)]
    pub required_event_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunbookReference {
    pub slug: String,
    pub title: String,
    pub path: String,
    #[serde(default)]
    pub failure_classes: Vec<FailureClass>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ObservabilityCoverageManifest {
    pub schema_version: u32,
    #[serde(default)]
    pub metrics: Vec<MetricDefinition>,
    #[serde(default)]
    pub required_event_names: Vec<String>,
    #[serde(default)]
    pub blocked_reason_labels: Vec<String>,
    #[serde(default)]
    pub runbooks: Vec<RunbookReference>,
    #[serde(default)]
    pub coverage_requirements: Vec<TelemetryCoverageRequirement>,
}

impl SchedulerBlockedReason {
    pub fn observability_label(&self) -> &'static str {
        match self {
            Self::QueueMissing => "queue_missing",
            Self::WaitingForDataset => "waiting_for_dataset",
            Self::WaitingForReplay => "waiting_for_replay",
            Self::WaitingForCheckpoint => "waiting_for_checkpoint",
            Self::WaitingForPolicy => "waiting_for_policy",
            Self::WaitingForTransfer => "waiting_for_transfer",
            Self::WaitingForCohort => "waiting_for_cohort",
            Self::WaitingForRecovery => "waiting_for_recovery",
            Self::WaitingForTopology => "waiting_for_topology",
            Self::LeaseHeldByPeer => "lease_held_by_peer",
            Self::AlreadyRunning => "already_running",
            Self::NotEligible => "not_eligible",
            Self::RoleMismatch => "role_mismatch",
            Self::QueueMismatch => "queue_mismatch",
            Self::ClaimModeMismatch => "claim_mode_mismatch",
            Self::WorkerOffline => "worker_offline",
            Self::WorkerBusy => "worker_busy",
            Self::InsufficientCapacity => "insufficient_capacity",
            Self::FairnessSubmitterCap => "fairness_submitter_cap",
            Self::FairnessPoolCap => "fairness_pool_cap",
            Self::FairnessWorkloadCap => "fairness_workload_cap",
            Self::FairnessModelCap => "fairness_model_cap",
            Self::StaleVersion => "stale_version",
            Self::StalePolicy => "stale_policy",
            Self::RestartRequired => "restart_required",
        }
    }
}

pub fn canonical_metrics_dictionary() -> Vec<MetricDefinition> {
    vec![
        metric(
            "zipml_job_version_skew_total",
            "Counts role/job version skew incidents across active workloads.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Job, TelemetryScope::Role],
            &["network_id", "job_id", "role", "model_version_id"],
            Some("alert when non-zero on sync or learner-critical workloads"),
        ),
        metric(
            "zipml_job_replay_lag_items",
            "Tracks unconsumed replay items that are ready but not yet bound to learner windows.",
            MetricKind::Gauge,
            MetricUnit::Items,
            &[TelemetryScope::Job, TelemetryScope::Role],
            &["network_id", "job_id", "role"],
            Some("alert on sustained upward slope during active rl_learn jobs"),
        ),
        metric(
            "zipml_job_checkpoint_backlog_total",
            "Counts checkpoints waiting for publish, transfer, or retention action.",
            MetricKind::Gauge,
            MetricUnit::Count,
            &[TelemetryScope::Job, TelemetryScope::Checkpoint],
            &["network_id", "job_id", "workload_kind"],
            Some("alert when checkpoint backlog grows while learners remain active"),
        ),
        metric(
            "zipml_job_recovery_inflight_total",
            "Counts inflight recovery actions across active sessions.",
            MetricKind::Gauge,
            MetricUnit::Count,
            &[TelemetryScope::Job, TelemetryScope::Recovery],
            &["network_id", "job_id", "role"],
            Some("alert when recoveries remain inflight longer than checkpoint SLA"),
        ),
        metric(
            "zipml_role_tokens_per_second",
            "Observed role throughput from hot-path execution telemetry.",
            MetricKind::Gauge,
            MetricUnit::TokensPerSecond,
            &[TelemetryScope::Role],
            &["network_id", "job_id", "role", "group_id", "device_id"],
            None,
        ),
        metric(
            "zipml_role_batch_latency_ms",
            "Batch execution latency emitted directly by actor and learner roles.",
            MetricKind::Histogram,
            MetricUnit::Milliseconds,
            &[TelemetryScope::Role],
            &["network_id", "job_id", "role", "group_id"],
            Some("alert on p95 regression against provider-specific baseline"),
        ),
        metric(
            "zipml_environment_transitions_per_second",
            "Observed vectorized environment transition throughput bound to replay-safe observation/action traces.",
            MetricKind::Gauge,
            MetricUnit::Items,
            &[TelemetryScope::Role],
            &["network_id", "job_id", "role", "device_id", "environment_id"],
            Some("alert when rollout demand is healthy but environment transitions fall below baseline"),
        ),
        metric(
            "zipml_environment_crash_total",
            "Counts environment worker crashes that triggered reset or resume handling.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Role, TelemetryScope::Recovery],
            &["network_id", "job_id", "device_id", "failure_kind"],
            Some("alert on repeated crashes for the same environment contract"),
        ),
        metric(
            "zipml_scheduler_blocked_work_items",
            "Work items blocked at claim time, partitioned by canonical blocked reason.",
            MetricKind::Gauge,
            MetricUnit::Count,
            &[TelemetryScope::Scheduler],
            &["network_id", "blocked_reason"],
            Some("all blocked reasons must map to an operator-visible label"),
        ),
        metric(
            "zipml_scheduler_fairness_soft_cap_hits_total",
            "Counts jobs or models rejected or delayed by fairness soft caps.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Scheduler],
            &["network_id", "submitter_id", "model_version_id"],
            None,
        ),
        metric(
            "zipml_scheduler_stale_policy_rejections_total",
            "Counts scheduling rejections caused by stale policy or stale version state.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Scheduler],
            &["network_id", "job_id", "role"],
            None,
        ),
        metric(
            "zipml_planner_attempts_total",
            "Counts planner attempts across admission, replan, and recovery placement flows.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Planner],
            &["network_id", "intent", "workload_kind"],
            None,
        ),
        metric(
            "zipml_planner_invalid_plan_rejections_total",
            "Counts explicit planner rejections for impossible or unsafe workload requests.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Planner],
            &["network_id", "intent", "workload_kind"],
            Some("planner must reject impossible workloads instead of soft-invalid plans"),
        ),
        metric(
            "zipml_planner_checkpoint_locality_mismatches_total",
            "Counts checkpoint locality mismatches discovered during planning.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Planner, TelemetryScope::Checkpoint],
            &["network_id", "job_id", "role"],
            None,
        ),
        metric(
            "zipml_provider_rejections_total",
            "Counts explicit provider admission rejections surfaced to operators.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Provider],
            &["network_id", "provider", "reason"],
            Some("never silently coerce to a different provider"),
        ),
        metric(
            "zipml_provider_low_vram_rejections_total",
            "Counts role placements rejected by low-VRAM policy.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Provider],
            &["network_id", "provider", "role"],
            None,
        ),
        metric(
            "zipml_provider_runtime_bind_failures_total",
            "Counts failures while binding a role to its declared provider runtime.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Provider],
            &["network_id", "provider", "role"],
            None,
        ),
        metric(
            "zipml_transport_queue_depth",
            "Current bounded transport queue depth across traffic classes.",
            MetricKind::Gauge,
            MetricUnit::Count,
            &[TelemetryScope::Transport],
            &["network_id", "traffic_class"],
            Some("alert before queue saturation causes payload drop"),
        ),
        metric(
            "zipml_transport_dropped_payloads_total",
            "Counts payload drops caused by transport budget enforcement.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Transport],
            &["network_id", "traffic_class", "drop_reason"],
            None,
        ),
        metric(
            "zipml_transport_bytes_in_flight",
            "Measures transport bytes currently resident in active bounded queues.",
            MetricKind::Gauge,
            MetricUnit::Bytes,
            &[TelemetryScope::Transport],
            &["network_id", "traffic_class"],
            None,
        ),
        metric(
            "zipml_transport_throttled_payloads_total",
            "Counts payloads or classes forced below requested throughput by transport governors.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Transport],
            &["network_id", "traffic_class"],
            Some("alert when sustained throttling affects control or model_sync classes"),
        ),
        metric(
            "zipml_checkpoint_publish_total",
            "Counts successful checkpoint publications.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Checkpoint],
            &["network_id", "job_id", "role"],
            None,
        ),
        metric(
            "zipml_checkpoint_failures_total",
            "Counts checkpoint publish or restore failures.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Checkpoint],
            &["network_id", "job_id", "role", "failure_stage"],
            Some("checkpoint failures must be surfaced with explicit stage attribution"),
        ),
        metric(
            "zipml_checkpoint_fallback_transfers_total",
            "Counts checkpoint fallback transfers used instead of preferred live handoff.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Checkpoint, TelemetryScope::Recovery],
            &["network_id", "job_id", "role"],
            None,
        ),
        metric(
            "zipml_recovery_role_loss_total",
            "Counts observed role loss events entering the recovery state machine.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Recovery],
            &["network_id", "job_id", "role", "group_id"],
            None,
        ),
        metric(
            "zipml_recovery_cooldown_total",
            "Counts bounded retry cooldown activations during recovery handling.",
            MetricKind::Counter,
            MetricUnit::Count,
            &[TelemetryScope::Recovery],
            &["network_id", "job_id", "role"],
            None,
        ),
        metric(
            "zipml_recovery_latency_ms",
            "Measures end-to-end recovery latency from role loss to resumed readiness.",
            MetricKind::Histogram,
            MetricUnit::Milliseconds,
            &[TelemetryScope::Recovery],
            &["network_id", "job_id", "role"],
            Some("alert on degraded recovery latency before churn cascades"),
        ),
    ]
}

pub fn canonical_observability_manifest() -> ObservabilityCoverageManifest {
    ObservabilityCoverageManifest {
        schema_version: 1,
        metrics: canonical_metrics_dictionary(),
        required_event_names: vec![
            "planner.plan_rejected".to_string(),
            "scheduler.work_blocked".to_string(),
            "scheduler.assignment_leased".to_string(),
            "provider.runtime_rejected".to_string(),
            "transport.payload_dropped".to_string(),
            "checkpoint.publish_failed".to_string(),
            "checkpoint.restore_started".to_string(),
            "recovery.role_loss_detected".to_string(),
            "recovery.session_resumed".to_string(),
            "replay.lag_threshold_exceeded".to_string(),
            "version.skew_detected".to_string(),
        ],
        blocked_reason_labels: vec![
            SchedulerBlockedReason::QueueMissing,
            SchedulerBlockedReason::WaitingForDataset,
            SchedulerBlockedReason::WaitingForReplay,
            SchedulerBlockedReason::WaitingForCheckpoint,
            SchedulerBlockedReason::WaitingForPolicy,
            SchedulerBlockedReason::WaitingForTransfer,
            SchedulerBlockedReason::WaitingForCohort,
            SchedulerBlockedReason::WaitingForRecovery,
            SchedulerBlockedReason::WaitingForTopology,
            SchedulerBlockedReason::LeaseHeldByPeer,
            SchedulerBlockedReason::AlreadyRunning,
            SchedulerBlockedReason::NotEligible,
            SchedulerBlockedReason::RoleMismatch,
            SchedulerBlockedReason::QueueMismatch,
            SchedulerBlockedReason::ClaimModeMismatch,
            SchedulerBlockedReason::WorkerOffline,
            SchedulerBlockedReason::WorkerBusy,
            SchedulerBlockedReason::InsufficientCapacity,
            SchedulerBlockedReason::FairnessSubmitterCap,
            SchedulerBlockedReason::FairnessPoolCap,
            SchedulerBlockedReason::FairnessWorkloadCap,
            SchedulerBlockedReason::FairnessModelCap,
            SchedulerBlockedReason::StaleVersion,
            SchedulerBlockedReason::StalePolicy,
            SchedulerBlockedReason::RestartRequired,
        ]
        .into_iter()
        .map(|reason| reason.observability_label().to_string())
        .collect(),
        runbooks: vec![
            RunbookReference {
                slug: "scheduler-stalls".to_string(),
                title: "Scheduler Stall Runbook".to_string(),
                path: "docs/runbooks/scheduler-stalls.md".to_string(),
                failure_classes: vec![FailureClass::SchedulerStall],
            },
            RunbookReference {
                slug: "replay-pressure".to_string(),
                title: "Replay Pressure Runbook".to_string(),
                path: "docs/runbooks/replay-pressure.md".to_string(),
                failure_classes: vec![FailureClass::ReplayPressure],
            },
            RunbookReference {
                slug: "checkpoint-pressure".to_string(),
                title: "Checkpoint Pressure Runbook".to_string(),
                path: "docs/runbooks/checkpoint-pressure.md".to_string(),
                failure_classes: vec![FailureClass::CheckpointPressure],
            },
            RunbookReference {
                slug: "provider-rejection".to_string(),
                title: "Provider Rejection Runbook".to_string(),
                path: "docs/runbooks/provider-rejection.md".to_string(),
                failure_classes: vec![FailureClass::ProviderRejection],
            },
            RunbookReference {
                slug: "transport-congestion".to_string(),
                title: "Transport Congestion Runbook".to_string(),
                path: "docs/runbooks/transport-congestion.md".to_string(),
                failure_classes: vec![FailureClass::TransportCongestion],
            },
            RunbookReference {
                slug: "recovery-churn".to_string(),
                title: "Recovery Churn Runbook".to_string(),
                path: "docs/runbooks/recovery-churn.md".to_string(),
                failure_classes: vec![FailureClass::RecoveryChurn],
            },
        ],
        coverage_requirements: vec![
            coverage_requirement(
                "job_status",
                &[
                    "zipml_job_version_skew_total",
                    "zipml_job_replay_lag_items",
                    "zipml_job_checkpoint_backlog_total",
                    "zipml_job_recovery_inflight_total",
                ],
                &["version.skew_detected", "replay.lag_threshold_exceeded"],
            ),
            coverage_requirement(
                "role_status",
                &[
                    "zipml_role_tokens_per_second",
                    "zipml_role_batch_latency_ms",
                    "zipml_environment_transitions_per_second",
                    "zipml_environment_crash_total",
                ],
                &["scheduler.assignment_leased"],
            ),
            coverage_requirement(
                "planner",
                &[
                    "zipml_planner_attempts_total",
                    "zipml_planner_invalid_plan_rejections_total",
                    "zipml_planner_checkpoint_locality_mismatches_total",
                ],
                &["planner.plan_rejected"],
            ),
            coverage_requirement(
                "scheduler",
                &[
                    "zipml_scheduler_blocked_work_items",
                    "zipml_scheduler_fairness_soft_cap_hits_total",
                    "zipml_scheduler_stale_policy_rejections_total",
                ],
                &["scheduler.work_blocked", "scheduler.assignment_leased"],
            ),
            coverage_requirement(
                "provider",
                &[
                    "zipml_provider_rejections_total",
                    "zipml_provider_low_vram_rejections_total",
                    "zipml_provider_runtime_bind_failures_total",
                ],
                &["provider.runtime_rejected"],
            ),
            coverage_requirement(
                "transport",
                &[
                    "zipml_transport_queue_depth",
                    "zipml_transport_dropped_payloads_total",
                    "zipml_transport_bytes_in_flight",
                    "zipml_transport_throttled_payloads_total",
                ],
                &["transport.payload_dropped", "transport.bandwidth_throttled"],
            ),
            coverage_requirement(
                "checkpoint_and_recovery",
                &[
                    "zipml_checkpoint_publish_total",
                    "zipml_checkpoint_failures_total",
                    "zipml_checkpoint_fallback_transfers_total",
                    "zipml_recovery_role_loss_total",
                    "zipml_recovery_cooldown_total",
                    "zipml_recovery_latency_ms",
                ],
                &[
                    "checkpoint.publish_failed",
                    "checkpoint.restore_started",
                    "recovery.role_loss_detected",
                    "recovery.session_resumed",
                ],
            ),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{
        TransportClassTelemetry, TransportDataplaneStatus, TransportDropAccounting,
        TransportDropReason, TransportPathKind, TransportPeerPathStatus, TransportQueueDirection,
        TransportTrafficClass,
    };

    #[test]
    fn transport_telemetry_snapshot_rolls_up_dataplane_status() {
        let dataplane = TransportDataplaneStatus {
            network_id: "net-1".to_string(),
            observed_at: "2026-07-02T00:00:00Z".to_string(),
            classes: vec![
                TransportClassTelemetry {
                    traffic_class: TransportTrafficClass::Control,
                    ingress_depth_items: 3,
                    ingress_depth_bytes: 1_000,
                    egress_depth_items: 2,
                    egress_depth_bytes: 2_000,
                    admitted_items: 10,
                    admitted_bytes: 10_000,
                    dropped_items: 1,
                    dropped_bytes: 512,
                    active_peers: 2,
                    current_bandwidth_bytes_per_sec: Some(4_096),
                },
                TransportClassTelemetry {
                    traffic_class: TransportTrafficClass::Replay,
                    ingress_depth_items: 5,
                    ingress_depth_bytes: 3_000,
                    egress_depth_items: 7,
                    egress_depth_bytes: 5_000,
                    admitted_items: 20,
                    admitted_bytes: 20_000,
                    dropped_items: 2,
                    dropped_bytes: 1_024,
                    active_peers: 1,
                    current_bandwidth_bytes_per_sec: None,
                },
            ],
            drops: vec![TransportDropAccounting {
                traffic_class: TransportTrafficClass::Replay,
                direction: TransportQueueDirection::Egress,
                reason: TransportDropReason::QueueOverflow,
                dropped_items: 2,
                dropped_bytes: 1_024,
            }],
            peer_paths: vec![TransportPeerPathStatus {
                source_device_id: "device-1".to_string(),
                target_device_id: "device-2".to_string(),
                traffic_class: TransportTrafficClass::Control,
                selected_path: TransportPathKind::Relay,
                tier: crate::runtime::TransportCapabilityTier::RelayFallback,
                healthy: true,
                last_error: None,
            }],
        };

        let snapshot = TransportTelemetrySnapshot::from_dataplane(&dataplane);

        assert_eq!(snapshot.network_id, "net-1");
        assert_eq!(snapshot.queue_depth, 17);
        assert_eq!(snapshot.dropped_payload_count, 3);
        assert_eq!(snapshot.throttled_payload_count, 1);
        assert_eq!(snapshot.bytes_in_flight, 11_000);
    }
}

fn metric(
    name: &str,
    summary: &str,
    kind: MetricKind,
    unit: MetricUnit,
    scopes: &[TelemetryScope],
    labels: &[&str],
    alert_hint: Option<&str>,
) -> MetricDefinition {
    MetricDefinition {
        name: name.to_string(),
        summary: summary.to_string(),
        kind,
        unit,
        scopes: scopes.to_vec(),
        labels: labels.iter().map(|label| label.to_string()).collect(),
        alert_hint: alert_hint.map(|hint| hint.to_string()),
    }
}

fn coverage_requirement(
    surface: &str,
    required_metrics: &[&str],
    required_event_names: &[&str],
) -> TelemetryCoverageRequirement {
    TelemetryCoverageRequirement {
        surface: surface.to_string(),
        required_metrics: required_metrics
            .iter()
            .map(|metric| metric.to_string())
            .collect(),
        required_event_names: required_event_names
            .iter()
            .map(|event| event.to_string())
            .collect(),
    }
}
