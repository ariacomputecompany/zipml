use shared::{
    analyze_synthetic_disagreement, checkpoint_promotion_policy_for, evaluate_checkpoint_promotion,
    evaluate_long_horizon_benchmark, evaluate_schema_contract, evaluate_task_evidence,
    AgentCompletionAssessment, AgentRecoveryAssessment, AgentRewardBreakdown, AgentToolKind,
    AgentVerifierOutcome, EvaluationDecision, EvaluationResult, GateStatus,
    LongHorizonBenchmarkPolicy, LongHorizonTurnEvaluation, SchemaEvaluationMode,
    SchemaEvaluationRequest, SyntheticDisagreementPolicy, SyntheticLabelAssessment,
    TaskEvaluationEvidence, TaskEvaluationKind, TrajectoryQualityLabel, VerificationMetricSnapshot,
    VerificationProviderShape, VerificationRunSummary, VerificationRunnerKind, WorkloadKind,
};

#[test]
fn schema_evaluator_enforces_strict_json_and_tool_envelopes() {
    let json_outcome = evaluate_schema_contract(&SchemaEvaluationRequest {
        mode: SchemaEvaluationMode::StrictJson,
        payload: " {\"status\":\"ok\"}".to_string(),
        required_top_level_keys: vec!["status".to_string(), "artifacts".to_string()],
        allowed_tool_kinds: Vec::new(),
        require_structured_payload: false,
    });
    assert!(!json_outcome.passed);
    assert!(json_outcome
        .violations
        .iter()
        .any(|value| value.contains("surrounding framing")));

    let tool_outcome = evaluate_schema_contract(&SchemaEvaluationRequest {
        mode: SchemaEvaluationMode::ToolCallEnvelope,
        payload: serde_json::json!({
            "invocation_id": "tool-1",
            "tool_kind": "shell",
            "command_label": "shell"
        })
        .to_string(),
        required_top_level_keys: Vec::new(),
        allowed_tool_kinds: vec![AgentToolKind::Patch],
        require_structured_payload: true,
    });
    assert!(!tool_outcome.passed);
    assert!(tool_outcome
        .violations
        .iter()
        .any(|value| value.contains("structured_payload")));
    assert!(tool_outcome
        .violations
        .iter()
        .any(|value| value.contains("outside the allowed envelope contract")));
}

#[test]
fn task_evaluator_detects_false_finish_and_scores_recovery() {
    let outcome = evaluate_task_evidence(&TaskEvaluationEvidence {
        task_kind: TaskEvaluationKind::Coding,
        parser_checks_passed: true,
        tests_passed: false,
        diff_inspection_passed: true,
        final_state_assertions_passed: false,
        completion_claimed: true,
        expected_answer: None,
        actual_answer: None,
        verifier_outcome: Some(agent_verifier_outcome(1, 2, true)),
    });

    assert_eq!(outcome.decision, EvaluationDecision::Fail);
    assert!(outcome.false_finish_detected);
    assert!(outcome.tool_selection_score_bps < 10_000);
    assert!(outcome.recovery_score_bps < 10_000);
}

#[test]
fn math_evaluator_requires_exact_normalized_answer() {
    let passing = evaluate_task_evidence(&TaskEvaluationEvidence {
        task_kind: TaskEvaluationKind::Math,
        parser_checks_passed: true,
        tests_passed: true,
        diff_inspection_passed: true,
        final_state_assertions_passed: true,
        completion_claimed: true,
        expected_answer: Some(" 42 ".to_string()),
        actual_answer: Some("42".to_string()),
        verifier_outcome: None,
    });
    assert_eq!(passing.decision, EvaluationDecision::Pass);

    let failing = evaluate_task_evidence(&TaskEvaluationEvidence {
        task_kind: TaskEvaluationKind::Math,
        parser_checks_passed: true,
        tests_passed: true,
        diff_inspection_passed: true,
        final_state_assertions_passed: true,
        completion_claimed: true,
        expected_answer: Some("42".to_string()),
        actual_answer: Some("41".to_string()),
        verifier_outcome: None,
    });
    assert_eq!(failing.decision, EvaluationDecision::Fail);
}

#[test]
fn long_horizon_benchmark_detects_stall_and_unrecovered_interruptions() {
    let outcome = evaluate_long_horizon_benchmark(
        &[
            LongHorizonTurnEvaluation {
                turn_id: "turn-1".to_string(),
                made_progress: true,
                interrupted: false,
                recovered_from_interruption: false,
                state_digest: Some("a".to_string()),
                terminated: false,
            },
            LongHorizonTurnEvaluation {
                turn_id: "turn-2".to_string(),
                made_progress: false,
                interrupted: true,
                recovered_from_interruption: false,
                state_digest: Some("a".to_string()),
                terminated: false,
            },
            LongHorizonTurnEvaluation {
                turn_id: "turn-3".to_string(),
                made_progress: false,
                interrupted: false,
                recovered_from_interruption: false,
                state_digest: Some("a".to_string()),
                terminated: true,
            },
        ],
        &LongHorizonBenchmarkPolicy {
            max_consecutive_stalled_turns: 2,
            max_repeated_state_turns: 2,
            require_stable_termination: true,
        },
    );
    assert!(!outcome.passed);
    assert!(outcome.stalled_progress_detected);
    assert_eq!(outcome.unrecovered_interruptions, 1);
    assert!(!outcome.stable_termination);
}

#[test]
fn disagreement_analysis_marks_challengeable_samples() {
    let report = analyze_synthetic_disagreement(
        &[
            SyntheticLabelAssessment {
                sample_id: "traj-1".to_string(),
                teacher_label: TrajectoryQualityLabel::Synthetic,
                verifier_label: TrajectoryQualityLabel::Canonical,
                teacher_score_micros: 930_000,
                verifier_score_micros: 910_000,
            },
            SyntheticLabelAssessment {
                sample_id: "traj-2".to_string(),
                teacher_label: TrajectoryQualityLabel::Canonical,
                verifier_label: TrajectoryQualityLabel::Canonical,
                teacher_score_micros: 930_000,
                verifier_score_micros: 929_000,
            },
        ],
        &SyntheticDisagreementPolicy {
            minimum_score_margin_micros: 5_000,
        },
    );
    assert_eq!(report.sample_count, 2);
    assert_eq!(report.disagreeing_sample_count, 1);
    assert_eq!(report.challengeable_sample_ids, vec!["traj-1".to_string()]);
}

#[test]
fn checkpoint_promotion_requires_passing_bundle() {
    let policy = checkpoint_promotion_policy_for(WorkloadKind::AdapterSft);
    let passing_bundle = promotion_bundle(GateStatus::Passing, 0, 0, 0, true);
    let passing = evaluate_checkpoint_promotion(&passing_bundle, &policy);
    assert!(passing.passed, "{:?}", passing.failure_reasons);

    let failing_bundle = promotion_bundle(GateStatus::Blocked, 0, 1, 0, false);
    let failing = evaluate_checkpoint_promotion(&failing_bundle, &policy);
    assert!(!failing.passed);
    assert!(failing
        .failure_reasons
        .iter()
        .any(|value| value.contains("release readiness")));
    assert!(failing
        .failure_reasons
        .iter()
        .any(|value| value.contains("host-backed")));
    assert!(failing
        .failure_reasons
        .iter()
        .any(|value| value.contains("wrong-tool")));
}

fn agent_verifier_outcome(
    wrong_tool_count: usize,
    retries_attempted: u32,
    false_finish: bool,
) -> AgentVerifierOutcome {
    AgentVerifierOutcome {
        session_id: "session-1".to_string(),
        completion: AgentCompletionAssessment {
            completed: !false_finish,
            false_finish_detected: false_finish,
            evidence: Vec::new(),
            missing_requirements: Vec::new(),
        },
        recovery: AgentRecoveryAssessment {
            retries_attempted,
            recovered_faults: 1,
            unrecovered_faults: retries_attempted.saturating_sub(1),
        },
        wrong_tool_events: (0..wrong_tool_count)
            .map(|idx| shared::AgentWrongToolEvent {
                turn_id: format!("turn-{idx}"),
                invocation_id: format!("tool-{idx}"),
                tool_kind: AgentToolKind::Shell,
                reason: "wrong".to_string(),
            })
            .collect(),
        schema_violations: vec!["schema".to_string()],
        reward: AgentRewardBreakdown {
            completion_score_micros: 0,
            false_finish_penalty_micros: 500_000,
            wrong_tool_penalty_micros: 100_000,
            schema_penalty_micros: 100_000,
            recovery_score_micros: 40_000,
            unrecovered_fault_penalty_micros: 125_000,
            total_score_micros: -685_000,
            normalized_score_bps: -6_850,
        },
        verified_at: "2026-07-03T00:00:00Z".to_string(),
    }
}

fn promotion_bundle(
    release_status: GateStatus,
    schema_break_count: u32,
    wrong_tool_count: u32,
    false_finish_count: u32,
    host_backed: bool,
) -> shared::CheckpointPromotionEvaluationBundle {
    shared::CheckpointPromotionEvaluationBundle {
        checkpoint_id: "ckpt-1".to_string(),
        workload_kind: WorkloadKind::AdapterSft,
        benchmark_results: vec![EvaluationResult {
            evaluation_result_id: "eval-1".to_string(),
            job_id: "job-1".to_string(),
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            benchmark: "coding_trust".to_string(),
            split: "validation".to_string(),
            metric_name: "pass_rate_micros".to_string(),
            metric_value_micros: 930_000,
            sample_count: 128,
            created_at: "2026-07-03T00:00:00Z".to_string(),
        }],
        verification_runs: vec![VerificationRunSummary {
            run_id: "run-1".to_string(),
            scenario_id: "agent-tool-loop".to_string(),
            workload_kind: WorkloadKind::RlRollout,
            runner: VerificationRunnerKind::FozzyRun,
            status: GateStatus::Passing,
            deterministic_seed: 41,
            provider_shape: VerificationProviderShape::MixedProvider,
            host_backed,
            trace_record_path: Some("artifacts/fozzy/agent-tool-loop.trace.fozzy".to_string()),
            metrics: VerificationMetricSnapshot {
                schema_break_count: Some(schema_break_count),
                wrong_tool_count: Some(wrong_tool_count),
                false_finish_count: Some(false_finish_count),
                recovery_success_count: Some(1),
                recovery_attempt_count: Some(1),
                ..VerificationMetricSnapshot::default()
            },
            observed_at: "2026-07-03T00:00:00Z".to_string(),
        }],
        release_readiness_status: release_status,
    }
}
