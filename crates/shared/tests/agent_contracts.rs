use shared::{
    canonical_agent_task_templates, canonical_scenario_matrix, AgentEnvironmentMode,
    AgentGoalState, AgentGoalStatus, AgentMilestone, AgentTaskClass, AgentTaskScope,
    AgentTaskTemplate, AgentToolInvocation, AgentToolKind, AgentToolResult, AgentToolUseContract,
    AgentTurnRecord, AgentVerifierPolicy, JsonOnlyPolicy, RoleKind, WorkloadKind,
};

#[test]
fn agent_environment_contracts_round_trip() {
    let contract = AgentToolUseContract {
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
        structured_tool_calls_required: true,
        patch_tool_required_for_edits: true,
        json_only_policy: JsonOnlyPolicy {
            enabled: true,
            forbid_surrounding_text: true,
            schema_name: Some("agent_result".to_string()),
            required_top_level_keys: vec!["status".to_string(), "artifacts".to_string()],
        },
        max_turn_count: 16,
        created_at: "2026-07-02T00:00:00Z".to_string(),
    };
    let template = AgentTaskTemplate {
        template_id: "long-horizon-fix".to_string(),
        task_class: AgentTaskClass::LongHorizonMaintenance,
        scope: AgentTaskScope::RepoLocal,
        prompt: "Repair the bug and keep a persisted goal state.".to_string(),
        requires_completion_claim: true,
        workspace_roots: vec!["primary".to_string()],
        preferred_tool_kinds: vec![AgentToolKind::Patch, AgentToolKind::StructuredTool],
        required_artifacts: vec!["src/lib.rs".to_string()],
        required_completion_markers: vec!["bug_reproduced".to_string(), "tests_green".to_string()],
        milestones: vec![AgentMilestone {
            milestone_id: "bug_reproduced".to_string(),
            description: "Bug is reproduced before the fix.".to_string(),
        }],
    };
    let turn = AgentTurnRecord {
        turn_id: "turn-1".to_string(),
        user_request: "fix it".to_string(),
        tool_invocations: vec![AgentToolInvocation {
            invocation_id: "tool-1".to_string(),
            tool_kind: AgentToolKind::StructuredTool,
            command_label: "apply_patch".to_string(),
            payload: None,
            structured_payload: Some(serde_json::json!({ "file": "src/lib.rs" })),
            expects_json_only: true,
            mutates_workspace: true,
            recovery_for_invocation_id: None,
            submitted_at: "2026-07-02T00:00:01Z".to_string(),
        }],
        tool_results: vec![AgentToolResult {
            invocation_id: "tool-1".to_string(),
            tool_kind: AgentToolKind::StructuredTool,
            success: true,
            exit_code: Some(0),
            stdout: None,
            stderr: None,
            structured_output: Some(serde_json::json!({ "applied": true })),
            schema_valid: true,
            fault_injected: None,
            completed_at: "2026-07-02T00:00:02Z".to_string(),
        }],
        assistant_response: Some(
            "{\"status\":\"complete\",\"artifacts\":[\"src/lib.rs\"]}".to_string(),
        ),
        claimed_complete: true,
        produced_artifacts: vec!["src/lib.rs".to_string()],
        goal_state: Some(AgentGoalState {
            goal_id: "goal-1".to_string(),
            summary: "Fix the lib bug".to_string(),
            status: AgentGoalStatus::Completed,
            completed_milestone_ids: vec!["bug_reproduced".to_string(), "tests_green".to_string()],
            pending_milestone_ids: Vec::new(),
            context: None,
            updated_at: "2026-07-02T00:00:03Z".to_string(),
        }),
        response_json: Some(serde_json::json!({
            "status": "complete",
            "artifacts": ["src/lib.rs"]
        })),
        schema_violations: Vec::new(),
    };
    let verifier = AgentVerifierPolicy {
        completion_reward_micros: 800_000,
        false_finish_penalty_micros: 500_000,
        wrong_tool_penalty_micros: 50_000,
        schema_penalty_micros: 100_000,
        recovery_reward_micros: 40_000,
        unrecovered_fault_penalty_micros: 125_000,
        require_artifacts_for_completion: true,
        require_goal_persistence: true,
        strict_schema_checks: true,
    };

    let json = serde_json::to_value((&contract, &template, &turn, &verifier))
        .expect("serialize agent contracts");
    assert_eq!(json[0]["environment_mode"], "json_only");
    assert_eq!(json[1]["task_class"], "long_horizon_maintenance");
    assert_eq!(json[1]["scope"], "repo_local");
    assert_eq!(json[1]["workspace_roots"][0], "primary");
    assert_eq!(
        json[2]["tool_invocations"][0]["tool_kind"],
        "structured_tool"
    );
    assert_eq!(json[3]["strict_schema_checks"], true);
}

#[test]
fn canonical_agent_task_templates_cover_repo_local_and_cross_repo_work() {
    let templates = canonical_agent_task_templates();

    assert_eq!(templates.len(), 2);
    assert!(templates.iter().any(|template| {
        template.template_id == "repo-local-bugfix"
            && template.scope == AgentTaskScope::RepoLocal
            && template.workspace_roots == vec!["primary".to_string()]
            && template
                .required_completion_markers
                .contains(&"tests_green".to_string())
    }));
    assert!(templates.iter().any(|template| {
        template.template_id == "cross-repo-feature-rollout"
            && template.scope == AgentTaskScope::CrossRepo
            && template.workspace_roots.len() >= 2
            && template
                .required_completion_markers
                .contains(&"cross_repo_verification_green".to_string())
    }));
}

#[test]
fn verification_matrix_includes_agent_tool_loop() {
    let matrix = canonical_scenario_matrix();
    let scenario = matrix
        .scenarios
        .iter()
        .find(|scenario| scenario.scenario_id == "agent-tool-loop")
        .expect("agent tool loop scenario");

    assert_eq!(scenario.workload_kind, WorkloadKind::RlRollout);
    assert!(scenario.required_roles.contains(&RoleKind::Environment));
    assert_eq!(scenario.failure_injections.len(), 2);
    assert!(scenario
        .required_gates
        .contains(&shared::ReadinessGateKind::FailureInjectionRecovery));
}
