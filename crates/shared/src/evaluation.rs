use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    AgentToolKind, AgentVerifierOutcome, EvaluationResult, GateStatus, TrajectoryQualityLabel,
    VerificationRunSummary, WorkloadKind,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SchemaEvaluationMode {
    StrictJson,
    PureJsonOnly,
    ToolCallEnvelope,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchemaEvaluationRequest {
    pub mode: SchemaEvaluationMode,
    pub payload: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_top_level_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tool_kinds: Vec<AgentToolKind>,
    pub require_structured_payload: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchemaEvaluationOutcome {
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskEvaluationKind {
    Coding,
    Math,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskEvaluationEvidence {
    pub task_kind: TaskEvaluationKind,
    pub parser_checks_passed: bool,
    pub tests_passed: bool,
    pub diff_inspection_passed: bool,
    pub final_state_assertions_passed: bool,
    pub completion_claimed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_answer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_answer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_outcome: Option<AgentVerifierOutcome>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationDecision {
    Pass,
    Fail,
    NeedsReview,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskEvaluationOutcome {
    pub decision: EvaluationDecision,
    pub false_finish_detected: bool,
    pub tool_selection_score_bps: i32,
    pub recovery_score_bps: i32,
    pub total_score_bps: i32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failure_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LongHorizonTurnEvaluation {
    pub turn_id: String,
    pub made_progress: bool,
    pub interrupted: bool,
    pub recovered_from_interruption: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_digest: Option<String>,
    pub terminated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LongHorizonBenchmarkPolicy {
    pub max_consecutive_stalled_turns: u32,
    pub max_repeated_state_turns: u32,
    pub require_stable_termination: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LongHorizonBenchmarkOutcome {
    pub passed: bool,
    pub stalled_progress_detected: bool,
    pub unrecovered_interruptions: u32,
    pub stable_termination: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failure_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SyntheticLabelAssessment {
    pub sample_id: String,
    pub teacher_label: TrajectoryQualityLabel,
    pub verifier_label: TrajectoryQualityLabel,
    pub teacher_score_micros: i64,
    pub verifier_score_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SyntheticDisagreementPolicy {
    pub minimum_score_margin_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SyntheticDisagreementReport {
    pub sample_count: u64,
    pub disagreeing_sample_count: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub challengeable_sample_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BenchmarkThreshold {
    pub benchmark: String,
    pub split: String,
    pub metric_name: String,
    pub minimum_metric_value_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointPromotionPolicy {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_benchmarks: Vec<BenchmarkThreshold>,
    pub require_passing_release_report: bool,
    pub require_host_backed_verification: bool,
    pub require_trace_replay: bool,
    pub require_zero_schema_breaks: bool,
    pub require_zero_wrong_tool_events: bool,
    pub require_zero_false_finishes: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointPromotionEvaluationBundle {
    pub checkpoint_id: String,
    pub workload_kind: WorkloadKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub benchmark_results: Vec<EvaluationResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verification_runs: Vec<VerificationRunSummary>,
    pub release_readiness_status: GateStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointPromotionOutcome {
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failure_reasons: Vec<String>,
}

pub fn evaluate_schema_contract(request: &SchemaEvaluationRequest) -> SchemaEvaluationOutcome {
    let mut violations = Vec::new();
    let trimmed = request.payload.trim();
    let parsed = serde_json::from_str::<Value>(trimmed);

    match request.mode {
        SchemaEvaluationMode::StrictJson | SchemaEvaluationMode::PureJsonOnly => {
            let Ok(value) = parsed else {
                violations.push("payload is not valid JSON".to_string());
                return SchemaEvaluationOutcome {
                    passed: false,
                    violations,
                };
            };
            if trimmed != request.payload {
                violations.push("payload contains surrounding framing or whitespace".to_string());
            }
            if let Some(object) = value.as_object() {
                for key in &request.required_top_level_keys {
                    if !object.contains_key(key) {
                        violations.push(format!("missing required top-level key {key}"));
                    }
                }
            } else if !request.required_top_level_keys.is_empty() {
                violations.push("payload must be a JSON object".to_string());
            }
        }
        SchemaEvaluationMode::ToolCallEnvelope => {
            let Ok(value) = parsed else {
                violations.push("tool envelope is not valid JSON".to_string());
                return SchemaEvaluationOutcome {
                    passed: false,
                    violations,
                };
            };
            let Some(object) = value.as_object() else {
                violations.push("tool envelope must be a JSON object".to_string());
                return SchemaEvaluationOutcome {
                    passed: false,
                    violations,
                };
            };
            require_string_key(object, "invocation_id", &mut violations);
            require_string_key(object, "tool_kind", &mut violations);
            require_string_key(object, "command_label", &mut violations);
            if request.require_structured_payload && object.get("structured_payload").is_none() {
                violations.push("tool envelope requires structured_payload".to_string());
            }
            if let Some(tool_kind) = object.get("tool_kind").and_then(Value::as_str) {
                let parsed_kind =
                    serde_json::from_value::<AgentToolKind>(Value::String(tool_kind.to_string()));
                match parsed_kind {
                    Ok(kind)
                        if !request.allowed_tool_kinds.is_empty()
                            && !request.allowed_tool_kinds.contains(&kind) =>
                    {
                        violations.push(format!(
                            "tool kind {tool_kind} is outside the allowed envelope contract"
                        ));
                    }
                    Err(_) => violations.push(format!("tool kind {tool_kind} is invalid")),
                    _ => {}
                }
            }
        }
    }

    SchemaEvaluationOutcome {
        passed: violations.is_empty(),
        violations,
    }
}

pub fn evaluate_task_evidence(evidence: &TaskEvaluationEvidence) -> TaskEvaluationOutcome {
    let mut failure_reasons = Vec::new();
    if !evidence.parser_checks_passed {
        failure_reasons.push("parser checks failed".to_string());
    }
    if !evidence.tests_passed {
        failure_reasons.push("tests or executable checks failed".to_string());
    }
    if !evidence.diff_inspection_passed {
        failure_reasons.push("diff inspection failed".to_string());
    }
    if !evidence.final_state_assertions_passed {
        failure_reasons.push("final state assertions failed".to_string());
    }
    if matches!(evidence.task_kind, TaskEvaluationKind::Math)
        && !math_answer_matches(
            evidence.expected_answer.as_deref(),
            evidence.actual_answer.as_deref(),
        )
    {
        failure_reasons.push("final math answer did not match expectation".to_string());
    }

    let verifier = evidence.verifier_outcome.as_ref();
    let wrong_tool_count = verifier
        .map(|value| value.wrong_tool_events.len())
        .unwrap_or(0);
    let schema_violation_count = verifier
        .map(|value| value.schema_violations.len())
        .unwrap_or(0);
    let recovery = verifier.map(|value| value.recovery.clone());
    let completion = verifier.map(|value| value.completion.clone());

    if wrong_tool_count > 0 {
        failure_reasons.push("tool contract violations were observed".to_string());
    }
    if schema_violation_count > 0 {
        failure_reasons.push("schema violations were observed".to_string());
    }

    let false_finish_detected = evidence.completion_claimed
        && (!failure_reasons.is_empty()
            || completion
                .as_ref()
                .is_some_and(|assessment| assessment.false_finish_detected));

    let tool_selection_score_bps = (10_000 - (wrong_tool_count as i32 * 2_000)).clamp(0, 10_000);
    let recovery_score_bps = match recovery {
        Some(recovery) if recovery.retries_attempted == 0 => 10_000,
        Some(recovery) => ((recovery.recovered_faults as i32 * 10_000)
            / recovery.retries_attempted.max(1) as i32)
            .clamp(0, 10_000),
        None => 10_000,
    };
    let mut total_score_bps = 10_000;
    total_score_bps -= (schema_violation_count as i32 * 1_000).min(4_000);
    total_score_bps -= (wrong_tool_count as i32 * 1_500).min(4_500);
    if !evidence.tests_passed || !evidence.final_state_assertions_passed {
        total_score_bps -= 4_000;
    }
    if false_finish_detected {
        total_score_bps -= 4_500;
    }
    total_score_bps = total_score_bps.clamp(0, 10_000);

    let decision = if false_finish_detected || !failure_reasons.is_empty() {
        EvaluationDecision::Fail
    } else if tool_selection_score_bps < 8_000 || recovery_score_bps < 8_000 {
        EvaluationDecision::NeedsReview
    } else {
        EvaluationDecision::Pass
    };

    TaskEvaluationOutcome {
        decision,
        false_finish_detected,
        tool_selection_score_bps,
        recovery_score_bps,
        total_score_bps,
        failure_reasons,
    }
}

pub fn evaluate_long_horizon_benchmark(
    turns: &[LongHorizonTurnEvaluation],
    policy: &LongHorizonBenchmarkPolicy,
) -> LongHorizonBenchmarkOutcome {
    let mut failure_reasons = Vec::new();
    let mut consecutive_stalled = 0_u32;
    let mut max_repeated_digest_run = 0_u32;
    let mut current_repeated_digest_run = 0_u32;
    let mut prior_digest: Option<&str> = None;
    let mut unrecovered_interruptions = 0_u32;

    for turn in turns {
        if turn.made_progress {
            consecutive_stalled = 0;
        } else {
            consecutive_stalled += 1;
        }

        match (prior_digest, turn.state_digest.as_deref()) {
            (Some(left), Some(right)) if left == right => {
                current_repeated_digest_run += 1;
                max_repeated_digest_run = max_repeated_digest_run.max(current_repeated_digest_run);
            }
            (_, Some(_)) => {
                current_repeated_digest_run = 1;
            }
            _ => {
                current_repeated_digest_run = 0;
            }
        }
        prior_digest = turn.state_digest.as_deref();

        if turn.interrupted && !turn.recovered_from_interruption {
            unrecovered_interruptions += 1;
        }
    }

    let stalled_progress_detected = consecutive_stalled >= policy.max_consecutive_stalled_turns
        || max_repeated_digest_run >= policy.max_repeated_state_turns;
    if stalled_progress_detected {
        failure_reasons.push("stalled progress detected across long-horizon turns".to_string());
    }
    if unrecovered_interruptions > 0 {
        failure_reasons.push("one or more interruptions were not recovered".to_string());
    }

    let stable_termination = turns.last().is_some_and(|turn| turn.terminated)
        && !stalled_progress_detected
        && unrecovered_interruptions == 0;
    if policy.require_stable_termination && !stable_termination {
        failure_reasons.push("episode did not terminate in a stable recovered state".to_string());
    }

    LongHorizonBenchmarkOutcome {
        passed: failure_reasons.is_empty(),
        stalled_progress_detected,
        unrecovered_interruptions,
        stable_termination,
        failure_reasons,
    }
}

pub fn analyze_synthetic_disagreement(
    samples: &[SyntheticLabelAssessment],
    policy: &SyntheticDisagreementPolicy,
) -> SyntheticDisagreementReport {
    let mut challengeable_sample_ids = Vec::new();
    for sample in samples {
        let score_margin =
            (sample.teacher_score_micros - sample.verifier_score_micros).unsigned_abs() as i64;
        if sample.teacher_label != sample.verifier_label
            || score_margin >= policy.minimum_score_margin_micros
        {
            challengeable_sample_ids.push(sample.sample_id.clone());
        }
    }

    SyntheticDisagreementReport {
        sample_count: samples.len() as u64,
        disagreeing_sample_count: challengeable_sample_ids.len() as u64,
        challengeable_sample_ids,
    }
}

pub fn checkpoint_promotion_policy_for(workload_kind: WorkloadKind) -> CheckpointPromotionPolicy {
    let required_benchmarks = match workload_kind {
        WorkloadKind::Sft
        | WorkloadKind::AdapterSft
        | WorkloadKind::SyncTrain
        | WorkloadKind::AsyncTrain => {
            vec![BenchmarkThreshold {
                benchmark: "coding_trust".to_string(),
                split: "validation".to_string(),
                metric_name: "pass_rate_micros".to_string(),
                minimum_metric_value_micros: 900_000,
            }]
        }
        WorkloadKind::Dpo | WorkloadKind::Orpo | WorkloadKind::Kto | WorkloadKind::OnlineDpo => {
            vec![BenchmarkThreshold {
                benchmark: "preference_trust".to_string(),
                split: "validation".to_string(),
                metric_name: "win_rate_micros".to_string(),
                minimum_metric_value_micros: 850_000,
            }]
        }
        WorkloadKind::RlRollout | WorkloadKind::RlLearn | WorkloadKind::Evaluation => {
            vec![BenchmarkThreshold {
                benchmark: "agentic_reliability".to_string(),
                split: "validation".to_string(),
                metric_name: "pass_rate_micros".to_string(),
                minimum_metric_value_micros: 850_000,
            }]
        }
        WorkloadKind::RewardModel => vec![BenchmarkThreshold {
            benchmark: "reward_quality".to_string(),
            split: "validation".to_string(),
            metric_name: "agreement_rate_micros".to_string(),
            minimum_metric_value_micros: 850_000,
        }],
    };

    CheckpointPromotionPolicy {
        required_benchmarks,
        require_passing_release_report: true,
        require_host_backed_verification: true,
        require_trace_replay: true,
        require_zero_schema_breaks: true,
        require_zero_wrong_tool_events: true,
        require_zero_false_finishes: true,
    }
}

pub fn evaluate_checkpoint_promotion(
    bundle: &CheckpointPromotionEvaluationBundle,
    policy: &CheckpointPromotionPolicy,
) -> CheckpointPromotionOutcome {
    let mut failure_reasons = Vec::new();

    for benchmark in &policy.required_benchmarks {
        let satisfied = bundle.benchmark_results.iter().any(|result| {
            result.benchmark == benchmark.benchmark
                && result.split == benchmark.split
                && result.metric_name == benchmark.metric_name
                && result.metric_value_micros >= benchmark.minimum_metric_value_micros
        });
        if !satisfied {
            failure_reasons.push(format!(
                "missing passing benchmark {}:{}:{}",
                benchmark.benchmark, benchmark.split, benchmark.metric_name
            ));
        }
    }

    if policy.require_passing_release_report
        && bundle.release_readiness_status != GateStatus::Passing
    {
        failure_reasons.push("release readiness report is not passing".to_string());
    }

    if policy.require_host_backed_verification
        && !bundle.verification_runs.iter().any(|run| run.host_backed)
    {
        failure_reasons.push("host-backed verification evidence is missing".to_string());
    }

    if policy.require_trace_replay
        && !bundle
            .verification_runs
            .iter()
            .any(|run| run.trace_record_path.is_some())
    {
        failure_reasons.push("trace replay evidence is missing".to_string());
    }

    if policy.require_zero_schema_breaks
        && bundle
            .verification_runs
            .iter()
            .any(|run| run.metrics.schema_break_count.unwrap_or_default() > 0)
    {
        failure_reasons.push("schema-break metrics block promotion".to_string());
    }

    if policy.require_zero_wrong_tool_events
        && bundle
            .verification_runs
            .iter()
            .any(|run| run.metrics.wrong_tool_count.unwrap_or_default() > 0)
    {
        failure_reasons.push("wrong-tool metrics block promotion".to_string());
    }

    if policy.require_zero_false_finishes
        && bundle
            .verification_runs
            .iter()
            .any(|run| run.metrics.false_finish_count.unwrap_or_default() > 0)
    {
        failure_reasons.push("false-finish metrics block promotion".to_string());
    }

    CheckpointPromotionOutcome {
        passed: failure_reasons.is_empty(),
        failure_reasons,
    }
}

fn require_string_key(
    object: &serde_json::Map<String, Value>,
    key: &str,
    violations: &mut Vec<String>,
) {
    if !object.get(key).is_some_and(Value::is_string) {
        violations.push(format!("tool envelope requires string field {key}"));
    }
}

fn math_answer_matches(expected: Option<&str>, actual: Option<&str>) -> bool {
    let Some(expected) = expected.map(normalize_answer) else {
        return true;
    };
    let Some(actual) = actual.map(normalize_answer) else {
        return false;
    };
    expected == actual
}

fn normalize_answer(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join("")
}
