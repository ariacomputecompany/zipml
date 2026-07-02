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
    FozzyReplay,
    FozzyCi,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_record_path: Option<String>,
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
                enforcement: GateEnforcement::Advisory,
                applies_to: vec![WorkloadKind::RlRollout, WorkloadKind::RlLearn],
            },
        ],
    }
}
