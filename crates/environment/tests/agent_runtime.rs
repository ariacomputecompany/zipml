use environment::{
    AgentEnvironmentBackend, AgentEnvironmentError, AgentEnvironmentRuntime, AgentInjectedFault,
};
use shared::{
    AgentEnvironmentMode, AgentFaultInjectionKind, AgentGoalState, AgentGoalStatus, AgentTaskClass,
    AgentTaskScope, AgentTaskTemplate, AgentToolInvocation, AgentToolKind, AgentToolResult,
    AgentToolUseContract, AgentVerifierPolicy, JsonOnlyPolicy, RoleKind, WorkloadKind,
};

#[derive(Default)]
struct RecordingAgentBackend {
    invocations: Vec<String>,
}

impl AgentEnvironmentBackend for RecordingAgentBackend {
    fn backend_name(&self) -> &'static str {
        "recording-agent"
    }

    fn execute_tool(
        &mut self,
        invocation: &AgentToolInvocation,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        self.invocations.push(invocation.command_label.clone());
        Ok(AgentToolResult {
            invocation_id: invocation.invocation_id.clone(),
            tool_kind: invocation.tool_kind,
            success: true,
            exit_code: Some(0),
            stdout: Some("ok".to_string()),
            stderr: None,
            structured_output: invocation
                .expects_json_only
                .then(|| serde_json::json!({ "ok": true })),
            schema_valid: true,
            fault_injected: None,
            completed_at: "2026-07-02T00:00:02Z".to_string(),
        })
    }
}

#[test]
fn agent_runtime_scores_recovery_and_completion() {
    let mut runtime = AgentEnvironmentRuntime::new(
        contract(),
        template(),
        verifier_policy(),
        RecordingAgentBackend::default(),
    )
    .expect("runtime builds");
    runtime.inject_fault(AgentInjectedFault {
        trigger_tool_kind: AgentToolKind::Patch,
        fault_kind: AgentFaultInjectionKind::PatchConflict,
        remaining_triggers: 1,
    });

    runtime.start_turn("turn-1", "fix the bug");
    let failed = runtime
        .execute_tool(
            "turn-1",
            invocation("tool-1", AgentToolKind::Patch, None, true, true),
        )
        .expect("tool executes");
    assert!(!failed.success);

    runtime.start_turn("turn-2", "retry with a corrected patch");
    let recovered = runtime
        .execute_tool(
            "turn-2",
            invocation("tool-2", AgentToolKind::Patch, Some("tool-1"), true, true),
        )
        .expect("recovery tool executes");
    assert!(recovered.success);
    runtime
        .finish_turn(
            "turn-2",
            "{\"status\":\"complete\",\"artifacts\":[\"src/lib.rs\"]}",
            true,
            vec!["src/lib.rs".to_string()],
            Some(goal_state(AgentGoalStatus::Completed)),
        )
        .expect("turn finalizes");

    let outcome = runtime.evaluate();

    assert!(outcome.completion.completed);
    assert_eq!(outcome.recovery.retries_attempted, 1);
    assert_eq!(outcome.recovery.recovered_faults, 1);
    assert_eq!(outcome.recovery.unrecovered_faults, 0);
    assert_eq!(outcome.wrong_tool_events.len(), 0);
    assert!(outcome.reward.total_score_micros > 0);
}

#[test]
fn agent_runtime_detects_false_finish_wrong_tool_and_schema_violations() {
    let mut runtime = AgentEnvironmentRuntime::new(
        contract(),
        template(),
        verifier_policy(),
        RecordingAgentBackend::default(),
    )
    .expect("runtime builds");

    runtime.start_turn("turn-1", "edit with shell");
    runtime
        .execute_tool(
            "turn-1",
            invocation("tool-1", AgentToolKind::Shell, None, false, true),
        )
        .expect("shell invocation executes");
    runtime
        .finish_turn(
            "turn-1",
            "{\"status\":\"complete\"}",
            true,
            Vec::new(),
            Some(goal_state(AgentGoalStatus::InProgress)),
        )
        .expect("turn finalizes");

    let outcome = runtime.evaluate();

    assert!(!outcome.completion.completed);
    assert!(outcome.completion.false_finish_detected);
    assert!(!outcome.wrong_tool_events.is_empty());
    assert!(!outcome.schema_violations.is_empty());
    assert!(outcome.reward.total_score_micros < 0);
}

#[test]
fn agent_runtime_rejects_cross_repo_template_without_multiple_roots() {
    let mut invalid = template();
    invalid.scope = AgentTaskScope::CrossRepo;
    invalid.workspace_roots = vec!["primary".to_string()];

    let error = AgentEnvironmentRuntime::new(
        contract(),
        invalid,
        verifier_policy(),
        RecordingAgentBackend::default(),
    )
    .err()
    .expect("template should be rejected");

    assert!(matches!(
        error,
        AgentEnvironmentError::InvalidContract(message)
        if message.contains("cross-repo")
    ));
}

fn contract() -> AgentToolUseContract {
    AgentToolUseContract {
        contract_id: "agent-contract-1".to_string(),
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Environment,
        environment_mode: AgentEnvironmentMode::JsonOnly,
        allowed_tool_kinds: vec![
            AgentToolKind::Filesystem,
            AgentToolKind::Patch,
            AgentToolKind::StructuredTool,
            AgentToolKind::JsonReply,
        ],
        allow_shell_workspace_mutation: false,
        goal_persistence_required: true,
        structured_tool_calls_required: false,
        patch_tool_required_for_edits: true,
        json_only_policy: JsonOnlyPolicy {
            enabled: true,
            forbid_surrounding_text: true,
            schema_name: Some("agent_result".to_string()),
            required_top_level_keys: vec!["status".to_string(), "artifacts".to_string()],
        },
        max_turn_count: 8,
        created_at: "2026-07-02T00:00:00Z".to_string(),
    }
}

fn template() -> AgentTaskTemplate {
    AgentTaskTemplate {
        template_id: "fix-template".to_string(),
        task_class: AgentTaskClass::BugFix,
        scope: AgentTaskScope::RepoLocal,
        prompt: "Fix the bug and report JSON.".to_string(),
        requires_completion_claim: true,
        workspace_roots: vec!["primary".to_string()],
        preferred_tool_kinds: vec![AgentToolKind::Patch],
        required_artifacts: vec!["src/lib.rs".to_string()],
        required_completion_markers: vec!["tests_green".to_string()],
        milestones: Vec::new(),
    }
}

fn verifier_policy() -> AgentVerifierPolicy {
    AgentVerifierPolicy {
        completion_reward_micros: 800_000,
        false_finish_penalty_micros: 500_000,
        wrong_tool_penalty_micros: 50_000,
        schema_penalty_micros: 100_000,
        recovery_reward_micros: 40_000,
        unrecovered_fault_penalty_micros: 125_000,
        require_artifacts_for_completion: true,
        require_goal_persistence: true,
        strict_schema_checks: true,
    }
}

fn goal_state(status: AgentGoalStatus) -> AgentGoalState {
    AgentGoalState {
        goal_id: "goal-1".to_string(),
        summary: "Fix the bug".to_string(),
        status,
        completed_milestone_ids: if matches!(status, AgentGoalStatus::Completed) {
            vec!["tests_green".to_string()]
        } else {
            Vec::new()
        },
        pending_milestone_ids: Vec::new(),
        context: None,
        updated_at: "2026-07-02T00:00:03Z".to_string(),
    }
}

fn invocation(
    invocation_id: &str,
    tool_kind: AgentToolKind,
    recovery_for_invocation_id: Option<&str>,
    expects_json_only: bool,
    mutates_workspace: bool,
) -> AgentToolInvocation {
    AgentToolInvocation {
        invocation_id: invocation_id.to_string(),
        tool_kind,
        command_label: format!("{tool_kind:?}"),
        payload: None,
        structured_payload: None,
        expects_json_only,
        mutates_workspace,
        recovery_for_invocation_id: recovery_for_invocation_id.map(ToString::to_string),
        submitted_at: "2026-07-02T00:00:01Z".to_string(),
    }
}
