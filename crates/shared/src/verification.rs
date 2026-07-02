use serde::{Deserialize, Serialize};

use crate::runtime::{RoleKind, RuntimeMode, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VerificationScenarioClass {
    Deterministic,
    HostBackedEndToEnd,
    FailureInjection,
    MixedPoolValidation,
    PerformanceGate,
    SoakGate,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VerificationProviderShape {
    CpuOnly,
    MetalOnly,
    CudaOnly,
    MixedProvider,
    MixedCapacity,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FailureInjectionKind {
    ActorLoss,
    LearnerRestart,
    VerifierSlowness,
    EnvironmentWorkerCrash,
    RoleHeartbeatExpiry,
    CheckpointWriterLoss,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReadinessGateKind {
    DeterministicScenarioSuite,
    TraceCaptureAndReplay,
    HostBackedEndToEnd,
    FailureInjectionRecovery,
    MixedProviderValidation,
    PerformanceReadiness,
    SoakReadiness,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GateEnforcement {
    Required,
    Advisory,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GateStatus {
    Passing,
    Failing,
    Blocked,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseStage {
    PullRequest,
    PreMerge,
    ReleaseCandidate,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VerificationRunnerKind {
    FozzyDoctor,
    FozzyTest,
    FozzyRun,
    FozzyTraceVerify,
    FozzyReplay,
    FozzyCi,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct VerificationMetricSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout_items_per_second: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learner_steps_per_hour: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_time_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soak_duration_minutes: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restart_events: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed_runs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema_break_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrong_tool_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub false_finish_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_success_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_attempt_count: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeterministicPolicy {
    pub seed: u64,
    pub required_runs: u32,
    pub strict_mode: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TraceReplayPolicy {
    pub record_path: String,
    pub require_trace_verify: bool,
    pub require_trace_replay: bool,
    pub require_ci_bundle: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HostBackendPolicy {
    pub process_backend: String,
    pub filesystem_backend: String,
    pub http_backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FailureInjectionPlan {
    pub injection_kind: FailureInjectionKind,
    pub target_role: RoleKind,
    pub expected_recovery_state: String,
    pub expected_blocked_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PerformanceBudget {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_rollout_items_per_second: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_learner_steps_per_hour: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_recovery_time_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SoakBudget {
    pub minimum_duration_minutes: u32,
    pub max_restart_events: u32,
    pub max_failed_runs: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationScenario {
    pub scenario_id: String,
    pub workload_kind: WorkloadKind,
    pub runtime_mode: RuntimeMode,
    pub class: VerificationScenarioClass,
    pub description: String,
    #[serde(default)]
    pub required_roles: Vec<RoleKind>,
    #[serde(default)]
    pub provider_shapes: Vec<VerificationProviderShape>,
    pub deterministic: DeterministicPolicy,
    pub trace: TraceReplayPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_backends: Option<HostBackendPolicy>,
    #[serde(default)]
    pub failure_injections: Vec<FailureInjectionPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub performance_budget: Option<PerformanceBudget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soak_budget: Option<SoakBudget>,
    #[serde(default)]
    pub required_gates: Vec<ReadinessGateKind>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScenarioMatrix {
    pub schema_version: u32,
    #[serde(default)]
    pub scenarios: Vec<VerificationScenario>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseGateRequirement {
    pub gate: ReadinessGateKind,
    pub enforcement: GateEnforcement,
    #[serde(default)]
    pub applies_to: Vec<WorkloadKind>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseReadinessPolicy {
    pub policy_version: u32,
    pub release_stage: ReleaseStage,
    #[serde(default)]
    pub requirements: Vec<ReleaseGateRequirement>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationRunSummary {
    pub run_id: String,
    pub scenario_id: String,
    pub workload_kind: WorkloadKind,
    pub runner: VerificationRunnerKind,
    pub status: GateStatus,
    pub deterministic_seed: u64,
    pub provider_shape: VerificationProviderShape,
    pub host_backed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_record_path: Option<String>,
    #[serde(default, skip_serializing_if = "verification_metrics_are_empty")]
    pub metrics: VerificationMetricSnapshot,
    pub observed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReadinessGateResult {
    pub gate: ReadinessGateKind,
    pub enforcement: GateEnforcement,
    pub status: GateStatus,
    pub detail: String,
    #[serde(default)]
    pub verification_run_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseReadinessReport {
    pub report_id: String,
    pub release_stage: ReleaseStage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workload_kind: Option<WorkloadKind>,
    pub status: GateStatus,
    #[serde(default)]
    pub gate_results: Vec<ReadinessGateResult>,
    pub generated_at: String,
}

pub(crate) fn verification_metrics_are_empty(metrics: &VerificationMetricSnapshot) -> bool {
    metrics == &VerificationMetricSnapshot::default()
}

fn run_is_passing_for_scenario<'a>(
    runs: &'a [crate::VerificationRunRecord],
    scenario: &'a VerificationScenario,
) -> Vec<&'a crate::VerificationRunRecord> {
    runs.iter()
        .filter(move |run| {
            run.scenario_id == scenario.scenario_id
                && run.workload_kind == scenario.workload_kind
                && run.status == GateStatus::Passing
        })
        .collect()
}

fn supports_mixed_provider_validation(
    run: &crate::VerificationRunRecord,
    scenario: &VerificationScenario,
) -> bool {
    scenario.provider_shapes.contains(&run.provider_shape)
        && matches!(
            run.provider_shape,
            VerificationProviderShape::MixedProvider | VerificationProviderShape::MixedCapacity
        )
}

fn performance_budget_satisfied(
    run: &crate::VerificationRunRecord,
    budget: &PerformanceBudget,
) -> bool {
    let metrics = &run.metrics;
    let rollout_ok = budget.min_rollout_items_per_second.is_none_or(|minimum| {
        metrics
            .rollout_items_per_second
            .is_some_and(|value| value >= minimum)
    });
    let learner_ok = budget.min_learner_steps_per_hour.is_none_or(|minimum| {
        metrics
            .learner_steps_per_hour
            .is_some_and(|value| value >= minimum)
    });
    let recovery_ok = budget.max_recovery_time_ms.is_none_or(|maximum| {
        metrics
            .recovery_time_ms
            .is_some_and(|value| value <= maximum)
    });
    let schema_ok = metrics.schema_break_count.unwrap_or_default() == 0;
    let wrong_tool_ok = metrics.wrong_tool_count.unwrap_or_default() == 0;
    let false_finish_ok = metrics.false_finish_count.unwrap_or_default() == 0;
    let recovery_ok_rate = metrics.recovery_attempt_count.unwrap_or_default() == 0
        || metrics.recovery_success_count.unwrap_or_default()
            >= metrics.recovery_attempt_count.unwrap_or_default();

    rollout_ok
        && learner_ok
        && recovery_ok
        && schema_ok
        && wrong_tool_ok
        && false_finish_ok
        && recovery_ok_rate
}

fn soak_budget_satisfied(run: &crate::VerificationRunRecord, budget: &SoakBudget) -> bool {
    let metrics = &run.metrics;
    metrics
        .soak_duration_minutes
        .is_some_and(|value| value >= budget.minimum_duration_minutes)
        && metrics
            .restart_events
            .is_some_and(|value| value <= budget.max_restart_events)
        && metrics
            .failed_runs
            .is_some_and(|value| value <= budget.max_failed_runs)
        && metrics.schema_break_count.unwrap_or_default() == 0
        && metrics.wrong_tool_count.unwrap_or_default() == 0
        && metrics.false_finish_count.unwrap_or_default() == 0
}

fn scenario_satisfies_gate(
    scenario: &VerificationScenario,
    gate: ReadinessGateKind,
    runs: &[crate::VerificationRunRecord],
) -> (GateStatus, Vec<String>, String) {
    let passing_runs = run_is_passing_for_scenario(runs, scenario);

    if passing_runs.is_empty() {
        return (
            GateStatus::Blocked,
            Vec::new(),
            format!(
                "{} is missing passing verification runs",
                scenario.scenario_id
            ),
        );
    }

    match gate {
        ReadinessGateKind::DeterministicScenarioSuite => {
            let has_doctor = passing_runs.iter().any(|run| {
                run.runner_kind == VerificationRunnerKind::FozzyDoctor
                    && run.deterministic_seed == scenario.deterministic.seed
            });
            let has_test = passing_runs.iter().any(|run| {
                run.runner_kind == VerificationRunnerKind::FozzyTest
                    && run.deterministic_seed == scenario.deterministic.seed
            });

            if has_doctor && has_test {
                (
                    GateStatus::Passing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} satisfied deterministic doctor+test coverage",
                        scenario.scenario_id
                    ),
                )
            } else {
                let mut missing = Vec::new();
                if !has_doctor {
                    missing.push("doctor");
                }
                if !has_test {
                    missing.push("test");
                }
                (
                    GateStatus::Blocked,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} is missing deterministic {} coverage",
                        scenario.scenario_id,
                        missing.join("+")
                    ),
                )
            }
        }
        ReadinessGateKind::TraceCaptureAndReplay => {
            let has_run = passing_runs.iter().any(|run| {
                run.runner_kind == VerificationRunnerKind::FozzyRun
                    && run.trace_record_path.is_some()
            });
            let has_verify = passing_runs
                .iter()
                .any(|run| run.runner_kind == VerificationRunnerKind::FozzyTraceVerify);
            let has_replay = passing_runs
                .iter()
                .any(|run| run.runner_kind == VerificationRunnerKind::FozzyReplay);
            let has_ci = !scenario.trace.require_ci_bundle
                || passing_runs
                    .iter()
                    .any(|run| run.runner_kind == VerificationRunnerKind::FozzyCi);

            if has_run && has_verify && has_replay && has_ci {
                (
                    GateStatus::Passing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} recorded, verified, replayed, and CI-checked a trace",
                        scenario.scenario_id
                    ),
                )
            } else {
                let mut missing = Vec::new();
                if !has_run {
                    missing.push("run");
                }
                if !has_verify {
                    missing.push("trace_verify");
                }
                if !has_replay {
                    missing.push("replay");
                }
                if !has_ci {
                    missing.push("ci");
                }
                (
                    GateStatus::Blocked,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} is missing trace {} coverage",
                        scenario.scenario_id,
                        missing.join("+")
                    ),
                )
            }
        }
        ReadinessGateKind::HostBackedEndToEnd => {
            if passing_runs.iter().any(|run| run.host_backed) {
                (
                    GateStatus::Passing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} satisfied host-backed execution coverage",
                        scenario.scenario_id
                    ),
                )
            } else {
                (
                    GateStatus::Blocked,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} is missing host-backed execution coverage",
                        scenario.scenario_id
                    ),
                )
            }
        }
        ReadinessGateKind::FailureInjectionRecovery => {
            let eligible = passing_runs.iter().any(|run| {
                matches!(
                    run.runner_kind,
                    VerificationRunnerKind::FozzyTest | VerificationRunnerKind::FozzyRun
                ) && run.metrics.recovery_attempt_count.unwrap_or_default() > 0
                    && run.metrics.recovery_success_count.unwrap_or_default()
                        >= run.metrics.recovery_attempt_count.unwrap_or_default()
                    && run.metrics.false_finish_count.unwrap_or_default() == 0
            });

            if eligible {
                (
                    GateStatus::Passing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} recovered all injected failures without false finishes",
                        scenario.scenario_id
                    ),
                )
            } else {
                (
                    GateStatus::Failing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} is missing recovery-success evidence for injected failures",
                        scenario.scenario_id
                    ),
                )
            }
        }
        ReadinessGateKind::MixedProviderValidation => {
            if passing_runs
                .iter()
                .any(|run| supports_mixed_provider_validation(run, scenario))
            {
                (
                    GateStatus::Passing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} validated mixed-provider or mixed-capacity execution",
                        scenario.scenario_id
                    ),
                )
            } else {
                (
                    GateStatus::Blocked,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} is missing mixed-provider or mixed-capacity coverage",
                        scenario.scenario_id
                    ),
                )
            }
        }
        ReadinessGateKind::PerformanceReadiness => {
            let Some(budget) = scenario.performance_budget.as_ref() else {
                return (
                    GateStatus::Blocked,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} has no configured performance budget",
                        scenario.scenario_id
                    ),
                );
            };

            if passing_runs
                .iter()
                .any(|run| performance_budget_satisfied(run, budget))
            {
                (
                    GateStatus::Passing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!("{} met release performance budgets", scenario.scenario_id),
                )
            } else {
                (
                    GateStatus::Failing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!(
                        "{} missed release performance budgets",
                        scenario.scenario_id
                    ),
                )
            }
        }
        ReadinessGateKind::SoakReadiness => {
            let Some(budget) = scenario.soak_budget.as_ref() else {
                return (
                    GateStatus::Blocked,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!("{} has no configured soak budget", scenario.scenario_id),
                );
            };

            if passing_runs
                .iter()
                .any(|run| soak_budget_satisfied(run, budget))
            {
                (
                    GateStatus::Passing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!("{} met soak and restart budgets", scenario.scenario_id),
                )
            } else {
                (
                    GateStatus::Failing,
                    passing_runs.iter().map(|run| run.run_id.clone()).collect(),
                    format!("{} missed soak or restart budgets", scenario.scenario_id),
                )
            }
        }
    }
}

pub fn evaluate_release_readiness(
    policy: &ReleaseReadinessPolicy,
    matrix: &ScenarioMatrix,
    runs: &[crate::VerificationRunRecord],
    workload_kind: Option<WorkloadKind>,
    report_id: impl Into<String>,
    generated_at: impl Into<String>,
) -> ReleaseReadinessReport {
    let applicable_requirements = policy.requirements.iter().filter(|requirement| {
        workload_kind.is_none_or(|workload| requirement.applies_to.contains(&workload))
    });

    let mut gate_results = Vec::new();
    for requirement in applicable_requirements {
        let relevant_scenarios: Vec<_> = matrix
            .scenarios
            .iter()
            .filter(|scenario| scenario.required_gates.contains(&requirement.gate))
            .filter(|scenario| {
                workload_kind.is_none_or(|workload| scenario.workload_kind == workload)
            })
            .collect();

        if relevant_scenarios.is_empty() {
            gate_results.push(ReadinessGateResult {
                gate: requirement.gate,
                enforcement: requirement.enforcement,
                status: GateStatus::Blocked,
                detail: "no matching scenarios found".to_string(),
                verification_run_ids: Vec::new(),
            });
            continue;
        }

        let mut scenario_ids = Vec::new();
        let mut details = Vec::new();
        let mut gate_status = GateStatus::Passing;

        for scenario in relevant_scenarios {
            let (scenario_status, run_ids, detail) =
                scenario_satisfies_gate(scenario, requirement.gate, runs);
            scenario_ids.extend(run_ids);
            details.push(detail);

            gate_status = match (gate_status, scenario_status) {
                (GateStatus::Failing, _) | (_, GateStatus::Failing) => GateStatus::Failing,
                (GateStatus::Blocked, _) | (_, GateStatus::Blocked) => GateStatus::Blocked,
                _ => GateStatus::Passing,
            };
        }

        gate_results.push(ReadinessGateResult {
            gate: requirement.gate,
            enforcement: requirement.enforcement,
            status: gate_status,
            detail: details.join("; "),
            verification_run_ids: scenario_ids,
        });
    }

    let status = if gate_results.iter().any(|gate| {
        gate.enforcement == GateEnforcement::Required && gate.status == GateStatus::Failing
    }) {
        GateStatus::Failing
    } else if gate_results.iter().any(|gate| {
        gate.enforcement == GateEnforcement::Required && gate.status == GateStatus::Blocked
    }) {
        GateStatus::Blocked
    } else {
        GateStatus::Passing
    };

    ReleaseReadinessReport {
        report_id: report_id.into(),
        release_stage: policy.release_stage,
        workload_kind,
        status,
        gate_results,
        generated_at: generated_at.into(),
    }
}

pub fn canonical_scenario_matrix() -> ScenarioMatrix {
    let shared_host_backends = Some(HostBackendPolicy {
        process_backend: "host".to_string(),
        filesystem_backend: "host".to_string(),
        http_backend: "host".to_string(),
    });

    let shared_gates = vec![
        ReadinessGateKind::DeterministicScenarioSuite,
        ReadinessGateKind::TraceCaptureAndReplay,
        ReadinessGateKind::HostBackedEndToEnd,
        ReadinessGateKind::MixedProviderValidation,
    ];

    ScenarioMatrix {
        schema_version: 1,
        scenarios: vec![
            VerificationScenario {
                scenario_id: "environment-vector-fanout".to_string(),
                workload_kind: WorkloadKind::RlRollout,
                runtime_mode: RuntimeMode::ThroughputFirst,
                class: VerificationScenarioClass::HostBackedEndToEnd,
                description: "Validate vectorized environment throughput, observation/action binding, and crash recovery across local and remote environment workers.".to_string(),
                required_roles: vec![
                    RoleKind::Actor,
                    RoleKind::Environment,
                    RoleKind::Verifier,
                    RoleKind::Aggregator,
                ],
                provider_shapes: vec![
                    VerificationProviderShape::MetalOnly,
                    VerificationProviderShape::MixedProvider,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 18,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/environment-vector-fanout.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![FailureInjectionPlan {
                    injection_kind: FailureInjectionKind::EnvironmentWorkerCrash,
                    target_role: RoleKind::Environment,
                    expected_recovery_state: "rebind_environment_worker".to_string(),
                    expected_blocked_reason: "awaiting_environment_capacity".to_string(),
                }],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: Some(1_024),
                    min_learner_steps_per_hour: None,
                    max_recovery_time_ms: Some(30_000),
                }),
                soak_budget: Some(SoakBudget {
                    minimum_duration_minutes: 20,
                    max_restart_events: 2,
                    max_failed_runs: 0,
                }),
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates.push(ReadinessGateKind::PerformanceReadiness);
                    gates.push(ReadinessGateKind::SoakReadiness);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "rollout-throughput".to_string(),
                workload_kind: WorkloadKind::RlRollout,
                runtime_mode: RuntimeMode::ThroughputFirst,
                class: VerificationScenarioClass::HostBackedEndToEnd,
                description: "Record rollout traces under published actor versions and verify paused-generation recovery, refit rollback, parity recycling, and actor recovery after verifier slowness.".to_string(),
                required_roles: vec![RoleKind::Actor, RoleKind::Verifier, RoleKind::Aggregator],
                provider_shapes: vec![
                    VerificationProviderShape::MetalOnly,
                    VerificationProviderShape::MixedProvider,
                ],
                deterministic: DeterministicPolicy {
                    seed: 18,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/rollout-throughput.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![FailureInjectionPlan {
                    injection_kind: FailureInjectionKind::VerifierSlowness,
                    target_role: RoleKind::Verifier,
                    expected_recovery_state: "degraded".to_string(),
                    expected_blocked_reason: "verifier_backpressure".to_string(),
                }],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: Some(512),
                    min_learner_steps_per_hour: None,
                    max_recovery_time_ms: Some(45_000),
                }),
                soak_budget: Some(SoakBudget {
                    minimum_duration_minutes: 30,
                    max_restart_events: 1,
                    max_failed_runs: 0,
                }),
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::PerformanceReadiness);
                    gates.push(ReadinessGateKind::SoakReadiness);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "agent-tool-loop".to_string(),
                workload_kind: WorkloadKind::RlRollout,
                runtime_mode: RuntimeMode::ResilientEdge,
                class: VerificationScenarioClass::FailureInjection,
                description: "Validate coding-task environment tool execution, JSON-only response contracts, false-finish detection, and retry recovery scoring under injected faults.".to_string(),
                required_roles: vec![
                    RoleKind::Actor,
                    RoleKind::Environment,
                    RoleKind::Verifier,
                    RoleKind::Aggregator,
                ],
                provider_shapes: vec![
                    VerificationProviderShape::CpuOnly,
                    VerificationProviderShape::MixedProvider,
                ],
                deterministic: DeterministicPolicy {
                    seed: 41,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/agent-tool-loop.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![
                    FailureInjectionPlan {
                        injection_kind: FailureInjectionKind::EnvironmentWorkerCrash,
                        target_role: RoleKind::Environment,
                        expected_recovery_state: "retry_tool_and_persist_goal".to_string(),
                        expected_blocked_reason: "tool_fault_injected".to_string(),
                    },
                    FailureInjectionPlan {
                        injection_kind: FailureInjectionKind::VerifierSlowness,
                        target_role: RoleKind::Verifier,
                        expected_recovery_state: "schema_recheck".to_string(),
                        expected_blocked_reason: "verifier_backpressure".to_string(),
                    },
                ],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: Some(1),
                    min_learner_steps_per_hour: None,
                    max_recovery_time_ms: Some(30_000),
                }),
                soak_budget: None,
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "transport-class-governance".to_string(),
                workload_kind: WorkloadKind::RlRollout,
                runtime_mode: RuntimeMode::ResilientEdge,
                class: VerificationScenarioClass::Deterministic,
                description: "Validate traffic-class queue bounds, peer-path fallback, bandwidth throttling, and oversized payload rejection under mixed transport capability.".to_string(),
                required_roles: vec![
                    RoleKind::Actor,
                    RoleKind::Aggregator,
                    RoleKind::CheckpointStore,
                ],
                provider_shapes: vec![
                    VerificationProviderShape::CpuOnly,
                    VerificationProviderShape::MixedProvider,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 12,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/transport-class-governance.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![FailureInjectionPlan {
                    injection_kind: FailureInjectionKind::RoleHeartbeatExpiry,
                    target_role: RoleKind::Aggregator,
                    expected_recovery_state: "relay_fallback_and_requeue".to_string(),
                    expected_blocked_reason: "transport_backpressure".to_string(),
                }],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: Some(256),
                    min_learner_steps_per_hour: None,
                    max_recovery_time_ms: Some(20_000),
                }),
                soak_budget: None,
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "adapter-sft-resume".to_string(),
                workload_kind: WorkloadKind::AdapterSft,
                runtime_mode: RuntimeMode::SyncTrain,
                class: VerificationScenarioClass::FailureInjection,
                description: "Exercise deterministic batch windows, checkpoint resume, merged export publication, and fixed-layout checkpoint restore contracts for adapter SFT.".to_string(),
                required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore, RoleKind::DatasetCache],
                provider_shapes: vec![
                    VerificationProviderShape::MetalOnly,
                    VerificationProviderShape::CudaOnly,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 18,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/adapter-sft-resume.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![FailureInjectionPlan {
                    injection_kind: FailureInjectionKind::LearnerRestart,
                    target_role: RoleKind::Learner,
                    expected_recovery_state: "checkpoint_resume".to_string(),
                    expected_blocked_reason: "awaiting_checkpoint_restore".to_string(),
                }],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: None,
                    min_learner_steps_per_hour: Some(2_048),
                    max_recovery_time_ms: Some(90_000),
                }),
                soak_budget: None,
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates.push(ReadinessGateKind::PerformanceReadiness);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "data-corpus-versioning".to_string(),
                workload_kind: WorkloadKind::AdapterSft,
                runtime_mode: RuntimeMode::FitFirst,
                class: VerificationScenarioClass::HostBackedEndToEnd,
                description: "Validate public-repo ingestion hardening, teacher-synthesized corpus generation, counterexample mining, and reproducible dataset-version publication for adapter SFT.".to_string(),
                required_roles: vec![RoleKind::Learner, RoleKind::DatasetCache],
                provider_shapes: vec![
                    VerificationProviderShape::CpuOnly,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 41,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/data-ingestion.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: Vec::new(),
                performance_budget: None,
                soak_budget: None,
                required_gates: shared_gates.clone(),
            },
            VerificationScenario {
                scenario_id: "preference-window-determinism".to_string(),
                workload_kind: WorkloadKind::Dpo,
                runtime_mode: RuntimeMode::FitFirst,
                class: VerificationScenarioClass::Deterministic,
                description: "Validate stale reference rejection, deterministic preference window formation, and replay-safe restarts.".to_string(),
                required_roles: vec![RoleKind::Learner, RoleKind::ReferenceModel, RoleKind::DatasetCache],
                provider_shapes: vec![
                    VerificationProviderShape::CpuOnly,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 18,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/preference-window-determinism.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![FailureInjectionPlan {
                    injection_kind: FailureInjectionKind::RoleHeartbeatExpiry,
                    target_role: RoleKind::ReferenceModel,
                    expected_recovery_state: "blocked".to_string(),
                    expected_blocked_reason: "stale_reference_version".to_string(),
                }],
                performance_budget: None,
                soak_budget: None,
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "artifact-checkpoint-promotion".to_string(),
                workload_kind: WorkloadKind::AdapterSft,
                runtime_mode: RuntimeMode::SyncTrain,
                class: VerificationScenarioClass::HostBackedEndToEnd,
                description: "Verify checkpoint materialization, Hugging Face publication plans, layout-aware restore, custody failover, retention demotion, and cleanup for learner-produced artifacts.".to_string(),
                required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
                provider_shapes: vec![
                    VerificationProviderShape::CpuOnly,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 23,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/artifact-runtime.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![FailureInjectionPlan {
                    injection_kind: FailureInjectionKind::CheckpointWriterLoss,
                    target_role: RoleKind::CheckpointStore,
                    expected_recovery_state: "awaiting_checkpoint_restore".to_string(),
                    expected_blocked_reason: "checkpoint_writer_lost".to_string(),
                }],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: None,
                    min_learner_steps_per_hour: Some(512),
                    max_recovery_time_ms: Some(60_000),
                }),
                soak_budget: Some(SoakBudget {
                    minimum_duration_minutes: 15,
                    max_restart_events: 1,
                    max_failed_runs: 0,
                }),
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates.push(ReadinessGateKind::PerformanceReadiness);
                    gates.push(ReadinessGateKind::SoakReadiness);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "worker-supervisor-runtime".to_string(),
                workload_kind: WorkloadKind::AdapterSft,
                runtime_mode: RuntimeMode::SyncTrain,
                class: VerificationScenarioClass::HostBackedEndToEnd,
                description: "Exercise the Rust worker supervisor, trainer-worker bootstrap, heartbeat recovery, bounded queueing, and persisted runtime-home state under host-backed execution.".to_string(),
                required_roles: vec![
                    RoleKind::Learner,
                    RoleKind::CheckpointStore,
                    RoleKind::DatasetCache,
                ],
                provider_shapes: vec![
                    VerificationProviderShape::CpuOnly,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 51,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/worker-runtime.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends.clone(),
                failure_injections: vec![FailureInjectionPlan {
                    injection_kind: FailureInjectionKind::LearnerRestart,
                    target_role: RoleKind::Learner,
                    expected_recovery_state: "supervisor_restart_worker".to_string(),
                    expected_blocked_reason: "heartbeat_timeout".to_string(),
                }],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: None,
                    min_learner_steps_per_hour: Some(1_024),
                    max_recovery_time_ms: Some(30_000),
                }),
                soak_budget: Some(SoakBudget {
                    minimum_duration_minutes: 20,
                    max_restart_events: 2,
                    max_failed_runs: 0,
                }),
                required_gates: {
                    let mut gates = shared_gates.clone();
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates.push(ReadinessGateKind::PerformanceReadiness);
                    gates.push(ReadinessGateKind::SoakReadiness);
                    gates
                },
            },
            VerificationScenario {
                scenario_id: "rl-learner-restart".to_string(),
                workload_kind: WorkloadKind::RlLearn,
                runtime_mode: RuntimeMode::AsyncTrain,
                class: VerificationScenarioClass::MixedPoolValidation,
                description: "Verify actor-learner skew accounting, stale-replay correction, checkpoint layout compatibility, and learner restart safety across mixed provider pools.".to_string(),
                required_roles: vec![RoleKind::Learner, RoleKind::Actor, RoleKind::Verifier],
                provider_shapes: vec![
                    VerificationProviderShape::MixedProvider,
                    VerificationProviderShape::MixedCapacity,
                ],
                deterministic: DeterministicPolicy {
                    seed: 18,
                    required_runs: 5,
                    strict_mode: true,
                },
                trace: TraceReplayPolicy {
                    record_path: "artifacts/fozzy/rl-learner-restart.trace.fozzy".to_string(),
                    require_trace_verify: true,
                    require_trace_replay: true,
                    require_ci_bundle: true,
                },
                host_backends: shared_host_backends,
                failure_injections: vec![
                    FailureInjectionPlan {
                        injection_kind: FailureInjectionKind::LearnerRestart,
                        target_role: RoleKind::Learner,
                        expected_recovery_state: "resume_update".to_string(),
                        expected_blocked_reason: "rebuilding_optimizer_state".to_string(),
                    },
                    FailureInjectionPlan {
                        injection_kind: FailureInjectionKind::ActorLoss,
                        target_role: RoleKind::Actor,
                        expected_recovery_state: "requeue_rollout".to_string(),
                        expected_blocked_reason: "waiting_for_actor_capacity".to_string(),
                    },
                ],
                performance_budget: Some(PerformanceBudget {
                    min_rollout_items_per_second: Some(256),
                    min_learner_steps_per_hour: Some(1_024),
                    max_recovery_time_ms: Some(120_000),
                }),
                soak_budget: Some(SoakBudget {
                    minimum_duration_minutes: 45,
                    max_restart_events: 2,
                    max_failed_runs: 0,
                }),
                required_gates: {
                    let mut gates = shared_gates;
                    gates.push(ReadinessGateKind::FailureInjectionRecovery);
                    gates.push(ReadinessGateKind::PerformanceReadiness);
                    gates.push(ReadinessGateKind::SoakReadiness);
                    gates
                },
            },
        ],
    }
}

pub fn canonical_release_readiness_policy() -> ReleaseReadinessPolicy {
    let workloads = vec![
        WorkloadKind::RlRollout,
        WorkloadKind::AdapterSft,
        WorkloadKind::Dpo,
        WorkloadKind::RlLearn,
    ];

    ReleaseReadinessPolicy {
        policy_version: 1,
        release_stage: ReleaseStage::PreMerge,
        requirements: vec![
            ReleaseGateRequirement {
                gate: ReadinessGateKind::DeterministicScenarioSuite,
                enforcement: GateEnforcement::Required,
                applies_to: workloads.clone(),
            },
            ReleaseGateRequirement {
                gate: ReadinessGateKind::TraceCaptureAndReplay,
                enforcement: GateEnforcement::Required,
                applies_to: workloads.clone(),
            },
            ReleaseGateRequirement {
                gate: ReadinessGateKind::HostBackedEndToEnd,
                enforcement: GateEnforcement::Required,
                applies_to: workloads.clone(),
            },
            ReleaseGateRequirement {
                gate: ReadinessGateKind::FailureInjectionRecovery,
                enforcement: GateEnforcement::Required,
                applies_to: vec![
                    WorkloadKind::AdapterSft,
                    WorkloadKind::Dpo,
                    WorkloadKind::RlLearn,
                ],
            },
            ReleaseGateRequirement {
                gate: ReadinessGateKind::MixedProviderValidation,
                enforcement: GateEnforcement::Required,
                applies_to: workloads.clone(),
            },
            ReleaseGateRequirement {
                gate: ReadinessGateKind::PerformanceReadiness,
                enforcement: GateEnforcement::Required,
                applies_to: vec![
                    WorkloadKind::RlRollout,
                    WorkloadKind::AdapterSft,
                    WorkloadKind::RlLearn,
                ],
            },
            ReleaseGateRequirement {
                gate: ReadinessGateKind::SoakReadiness,
                enforcement: GateEnforcement::Required,
                applies_to: vec![
                    WorkloadKind::RlRollout,
                    WorkloadKind::AdapterSft,
                    WorkloadKind::RlLearn,
                ],
            },
        ],
    }
}
