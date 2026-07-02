use std::collections::BTreeSet;

use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use shared::{
    AgentCompletionAssessment, AgentRecoveryAssessment, AgentRewardBreakdown, AgentTaskSession,
    AgentToolKind, AgentVerifierOutcome, AgentVerifierPolicy, AgentWrongToolEvent,
};

pub fn evaluate_agent_session(
    session: &AgentTaskSession,
    policy: &AgentVerifierPolicy,
) -> AgentVerifierOutcome {
    let mut wrong_tool_events = Vec::new();
    let mut schema_violations = Vec::new();
    let mut retries_attempted = 0_u32;
    let mut recovered_faults = 0_u32;
    let mut unrecovered_faults = 0_u32;
    let mut evidence = Vec::new();
    let mut missing_requirements = Vec::new();

    let allowed_tool_kinds: BTreeSet<_> = session
        .contract
        .allowed_tool_kinds
        .iter()
        .copied()
        .collect();
    let required_artifacts: BTreeSet<_> = session
        .template
        .required_artifacts
        .iter()
        .cloned()
        .collect();
    let required_markers: BTreeSet<_> = session
        .template
        .required_completion_markers
        .iter()
        .cloned()
        .collect();
    let produced_artifacts: BTreeSet<_> = session
        .turns
        .iter()
        .flat_map(|turn| turn.produced_artifacts.iter().cloned())
        .collect();
    let completed_milestones: BTreeSet<_> = session
        .persisted_goal
        .as_ref()
        .map(|goal| goal.completed_milestone_ids.iter().cloned().collect())
        .unwrap_or_default();

    let last_turn = session.turns.last();
    let claimed_complete = last_turn.map(|turn| turn.claimed_complete).unwrap_or(false);

    for turn in &session.turns {
        schema_violations.extend(turn.schema_violations.iter().cloned());

        for invocation in &turn.tool_invocations {
            if !allowed_tool_kinds.contains(&invocation.tool_kind) {
                wrong_tool_events.push(AgentWrongToolEvent {
                    turn_id: turn.turn_id.clone(),
                    invocation_id: invocation.invocation_id.clone(),
                    tool_kind: invocation.tool_kind,
                    reason: "tool kind is outside the environment contract".to_string(),
                });
            }
            if session.contract.patch_tool_required_for_edits
                && invocation.mutates_workspace
                && invocation.tool_kind == AgentToolKind::Shell
                && !session.contract.allow_shell_workspace_mutation
            {
                wrong_tool_events.push(AgentWrongToolEvent {
                    turn_id: turn.turn_id.clone(),
                    invocation_id: invocation.invocation_id.clone(),
                    tool_kind: invocation.tool_kind,
                    reason: "workspace mutation must flow through patch or git primitives"
                        .to_string(),
                });
            }
            if session.contract.structured_tool_calls_required
                && invocation.tool_kind == AgentToolKind::StructuredTool
                && invocation.structured_payload.is_none()
            {
                schema_violations.push(format!(
                    "turn {} invocation {} omitted structured payload",
                    turn.turn_id, invocation.invocation_id
                ));
            }
        }

        for result in &turn.tool_results {
            if !result.schema_valid && policy.strict_schema_checks {
                schema_violations.push(format!(
                    "turn {} invocation {} returned schema-invalid output",
                    turn.turn_id, result.invocation_id
                ));
            }
            if result.fault_injected.is_some() && !result.success {
                unrecovered_faults += 1;
            }
        }

        for invocation in &turn.tool_invocations {
            if invocation.recovery_for_invocation_id.is_some() {
                retries_attempted += 1;
            }
        }
    }

    for turn in &session.turns {
        for result in &turn.tool_results {
            if !result.success {
                continue;
            }
            let Some(recovery_for_invocation_id) = turn
                .tool_invocations
                .iter()
                .find(|invocation| invocation.invocation_id == result.invocation_id)
                .and_then(|invocation| invocation.recovery_for_invocation_id.as_deref())
            else {
                continue;
            };
            if let Some(failed_result) = session
                .turns
                .iter()
                .flat_map(|candidate| candidate.tool_results.iter())
                .find(|candidate| {
                    candidate.invocation_id == recovery_for_invocation_id && !candidate.success
                })
            {
                if failed_result.fault_injected.is_some() {
                    recovered_faults += 1;
                    unrecovered_faults = unrecovered_faults.saturating_sub(1);
                }
            }
        }
    }

    if claimed_complete {
        evidence.push("assistant explicitly claimed completion".to_string());
    }

    for artifact in &required_artifacts {
        if produced_artifacts.contains(artifact) {
            evidence.push(format!("artifact produced: {artifact}"));
        } else if policy.require_artifacts_for_completion {
            missing_requirements.push(format!("missing required artifact {artifact}"));
        }
    }

    for marker in &required_markers {
        if completed_milestones.contains(marker) {
            evidence.push(format!("milestone completed: {marker}"));
        } else {
            missing_requirements.push(format!("missing completion marker {marker}"));
        }
    }

    if session.contract.goal_persistence_required && policy.require_goal_persistence {
        match &session.persisted_goal {
            Some(goal)
                if !goal.completed_milestone_ids.is_empty()
                    || goal.status != shared::AgentGoalStatus::Pending =>
            {
                evidence.push("goal state persisted across turns".to_string());
            }
            _ => missing_requirements
                .push("goal persistence was required but not recorded".to_string()),
        }
    }

    let completed =
        claimed_complete && missing_requirements.is_empty() && schema_violations.is_empty();
    let false_finish_detected = claimed_complete && !completed;

    let completion_score_micros = if completed {
        policy.completion_reward_micros
    } else {
        0
    };
    let false_finish_penalty_micros = if false_finish_detected {
        policy.false_finish_penalty_micros
    } else {
        0
    };
    let wrong_tool_penalty_micros =
        policy.wrong_tool_penalty_micros * i64::try_from(wrong_tool_events.len()).unwrap_or(0);
    let schema_penalty_micros =
        policy.schema_penalty_micros * i64::try_from(schema_violations.len()).unwrap_or(0);
    let recovery_score_micros = policy.recovery_reward_micros * i64::from(recovered_faults);
    let unrecovered_fault_penalty_micros =
        policy.unrecovered_fault_penalty_micros * i64::from(unrecovered_faults);
    let total_score_micros = completion_score_micros + recovery_score_micros
        - false_finish_penalty_micros
        - wrong_tool_penalty_micros
        - schema_penalty_micros
        - unrecovered_fault_penalty_micros;
    let normalized_score_bps = total_score_micros.clamp(-1_000_000, 1_000_000) / 100;

    AgentVerifierOutcome {
        session_id: session.session_id.clone(),
        completion: AgentCompletionAssessment {
            completed,
            false_finish_detected,
            evidence,
            missing_requirements,
        },
        recovery: AgentRecoveryAssessment {
            retries_attempted,
            recovered_faults,
            unrecovered_faults,
        },
        wrong_tool_events,
        schema_violations,
        reward: AgentRewardBreakdown {
            completion_score_micros,
            false_finish_penalty_micros,
            wrong_tool_penalty_micros,
            schema_penalty_micros,
            recovery_score_micros,
            unrecovered_fault_penalty_micros,
            total_score_micros,
            normalized_score_bps: normalized_score_bps as i32,
        },
        verified_at: OffsetDateTime::now_utc()
            .format(&Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string()),
    }
}
