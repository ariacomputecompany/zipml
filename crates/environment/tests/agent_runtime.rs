use environment::{
    evaluate_agent_session, AgentEnvironmentBackend, AgentEnvironmentError,
    AgentEnvironmentRuntime, AgentInjectedFault, HostAgentEnvironmentBackend,
};
use shared::{
    AgentEnvironmentMode, AgentFaultInjectionKind, AgentGoalState, AgentGoalStatus, AgentTaskClass,
    AgentTaskScope, AgentTaskSession, AgentTaskTemplate, AgentToolInvocation, AgentToolKind,
    AgentToolResult, AgentToolUseContract, AgentTurnRecord, AgentVerifierPolicy, JsonOnlyPolicy,
    RoleKind, WorkloadKind,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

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

    runtime.start_turn("turn-1", "fix the bug").expect("start turn");
    let failed = runtime
        .execute_tool(
            "turn-1",
            invocation("tool-1", AgentToolKind::Patch, None, true, true),
        )
        .expect("tool executes");
    assert!(!failed.success);

    runtime
        .start_turn("turn-2", "retry with a corrected patch")
        .expect("start recovery turn");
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
fn agent_runtime_detects_false_finish_and_schema_violations() {
    let mut runtime = AgentEnvironmentRuntime::new(
        shell_contract(),
        template(),
        verifier_policy(),
        RecordingAgentBackend::default(),
    )
    .expect("runtime builds");

    runtime
        .start_turn("turn-1", "edit with shell")
        .expect("start shell turn");
    runtime
        .execute_tool(
            "turn-1",
            invocation("tool-1", AgentToolKind::Shell, None, false, false),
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
    assert!(!outcome.schema_violations.is_empty());
    assert!(outcome.reward.total_score_micros < 0);
}

#[test]
fn verifier_scores_wrong_tool_from_persisted_session_history() {
    let session = AgentTaskSession {
        session_id: "session-1".to_string(),
        contract: contract(),
        template: template(),
        turns: vec![AgentTurnRecord {
            turn_id: "turn-1".to_string(),
            user_request: "edit with shell".to_string(),
            tool_invocations: vec![AgentToolInvocation {
                invocation_id: "tool-1".to_string(),
                tool_kind: AgentToolKind::Shell,
                command_label: "shell".to_string(),
                payload: None,
                structured_payload: None,
                expects_json_only: false,
                mutates_workspace: true,
                recovery_for_invocation_id: None,
                submitted_at: "2026-07-02T00:00:01Z".to_string(),
            }],
            tool_results: vec![AgentToolResult {
                invocation_id: "tool-1".to_string(),
                tool_kind: AgentToolKind::Shell,
                success: true,
                exit_code: Some(0),
                stdout: Some("ok".to_string()),
                stderr: None,
                structured_output: None,
                schema_valid: true,
                fault_injected: None,
                completed_at: "2026-07-02T00:00:02Z".to_string(),
            }],
            assistant_response: Some("{\"status\":\"complete\"}".to_string()),
            claimed_complete: true,
            produced_artifacts: Vec::new(),
            goal_state: Some(goal_state(AgentGoalStatus::InProgress)),
            response_json: Some(serde_json::json!({"status": "complete"})),
            schema_violations: vec!["missing required top-level key artifacts".to_string()],
        }],
        persisted_goal: Some(goal_state(AgentGoalStatus::InProgress)),
        opened_at: "2026-07-02T00:00:00Z".to_string(),
        updated_at: "2026-07-02T00:00:03Z".to_string(),
    };

    let outcome = evaluate_agent_session(&session, &verifier_policy());

    assert!(outcome.completion.false_finish_detected);
    assert!(!outcome.wrong_tool_events.is_empty());
    assert!(outcome.reward.wrong_tool_penalty_micros > 0);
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

#[test]
fn agent_runtime_rejects_duplicate_turn_and_turn_budget_overflow() {
    let mut limited_contract = contract();
    limited_contract.max_turn_count = 1;
    let mut runtime = AgentEnvironmentRuntime::new(
        limited_contract,
        template(),
        verifier_policy(),
        RecordingAgentBackend::default(),
    )
    .expect("runtime builds");

    runtime.start_turn("turn-1", "first").expect("first turn");
    let duplicate = runtime
        .start_turn("turn-1", "duplicate")
        .err()
        .expect("duplicate turn should fail");
    assert!(matches!(duplicate, AgentEnvironmentError::DuplicateTurn(_)));

    let overflow = runtime
        .start_turn("turn-2", "overflow")
        .err()
        .expect("turn budget should fail");
    assert!(matches!(
        overflow,
        AgentEnvironmentError::InvalidContract(message)
        if message.contains("max_turn_count")
    ));
}

#[test]
fn agent_runtime_fails_closed_on_disallowed_shell_mutation() {
    let mut runtime = AgentEnvironmentRuntime::new(
        shell_contract(),
        template(),
        verifier_policy(),
        RecordingAgentBackend::default(),
    )
    .expect("runtime builds");
    runtime.start_turn("turn-1", "bad shell").expect("start turn");

    let error = runtime
        .execute_tool(
            "turn-1",
            invocation("tool-1", AgentToolKind::Shell, None, false, true),
        )
        .err()
        .expect("shell mutation should be rejected");
    assert!(matches!(
        error,
        AgentEnvironmentError::InvalidContract(message)
        if message.contains("patch or git primitives")
    ));
}

#[test]
fn host_backend_executes_filesystem_patch_shell_and_persists_trace() {
    let workspace = temp_dir("agent-host-workspace");
    fs::create_dir_all(workspace.join("src")).expect("workspace dir");
    fs::write(
        workspace.join("src/lib.rs"),
        "pub fn value() -> i32 {\n    1\n}\n",
    )
    .expect("seed source");
    fs::write(
        workspace.join("Cargo.toml"),
        "[package]\nname = \"agent_host_test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\npath = \"src/lib.rs\"\n",
    )
    .expect("seed cargo");
    let runtime_root = temp_dir("agent-host-runtime");
    let mut workspace_roots = BTreeMap::new();
    workspace_roots.insert("primary".to_string(), workspace.clone());
    let backend =
        HostAgentEnvironmentBackend::new(runtime_root.clone(), workspace_roots).expect("backend");
    let mut runtime =
        AgentEnvironmentRuntime::new(host_execution_contract(), template(), verifier_policy(), backend)
            .expect("runtime builds");

    runtime.start_turn("turn-1", "inspect file").expect("start turn");
    let read = runtime
        .execute_tool(
            "turn-1",
            invocation_with_payload(
                "tool-read",
                AgentToolKind::Filesystem,
                json_payload(
                    "read_text",
                    "primary",
                    "src/lib.rs",
                    None,
                    None,
                    None,
                    None,
                ),
                None,
                true,
                false,
            ),
        )
        .expect("read file");
    assert!(read.success);
    assert!(
        read.structured_output
            .as_ref()
            .and_then(|value| value.get("content"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|content| content.contains("value"))
    );

    runtime
        .start_turn("turn-2", "apply patch")
        .expect("start patch turn");
    let patch = runtime
        .execute_tool(
            "turn-2",
            invocation_with_payload(
                "tool-patch",
                AgentToolKind::Patch,
                serde_json::json!({
                    "workspace_root": "primary",
                    "patch": concat!(
                        "diff --git a/src/lib.rs b/src/lib.rs\n",
                        "--- a/src/lib.rs\n",
                        "+++ b/src/lib.rs\n",
                        "@@ -1,3 +1,3 @@\n",
                        " pub fn value() -> i32 {\n",
                        "-    1\n",
                        "+    2\n",
                        " }\n",
                    )
                }),
                None,
                false,
                true,
            ),
        )
        .expect("apply patch");
    assert!(patch.success, "patch failed: {:?}", patch.stderr);

    runtime
        .start_turn("turn-3", "run tests")
        .expect("start test turn");
    let test_result = runtime
        .execute_tool(
            "turn-3",
            invocation_with_payload(
                "tool-test",
                AgentToolKind::Test,
                serde_json::json!({
                    "workspace_root": "primary",
                    "program": "cargo",
                    "args": ["test", "--quiet"]
                }),
                None,
                false,
                false,
            ),
        )
        .expect("run tests");
    assert!(test_result.success, "tests failed: {:?}", test_result.stderr);

    runtime
        .finish_turn(
            "turn-3",
            "{\"status\":\"complete\",\"artifacts\":[\"src/lib.rs\"]}",
            true,
            vec!["src/lib.rs".to_string()],
            Some(goal_state(AgentGoalStatus::Completed)),
        )
        .expect("finish turn");

    assert_eq!(
        fs::read_to_string(workspace.join("src/lib.rs")).expect("patched source"),
        "pub fn value() -> i32 {\n    2\n}\n"
    );

    let session_path = runtime_root
        .join("sessions")
        .join("agent-session-agent-contract-1.json");
    let goal_path = runtime_root.join("goals").join("goal-1.json");
    let trace_path = runtime_root
        .join("traces")
        .join("agent-session-agent-contract-1.jsonl");
    assert!(session_path.exists());
    assert!(goal_path.exists());
    assert!(trace_path.exists());
    let trace = fs::read_to_string(trace_path).expect("trace file");
    assert!(trace.contains("tool_invocation"));
    assert!(trace.contains("tool_result"));
    assert!(trace.contains("workspace_delta"));
    assert!(trace.contains("src/lib.rs"));
}

#[test]
fn host_backend_executes_git_and_structured_tool_commands() {
    let workspace = temp_dir("agent-host-git-workspace");
    fs::create_dir_all(workspace.join("src")).expect("workspace dir");
    fs::write(workspace.join("src/lib.rs"), "pub fn value() -> i32 { 1 }\n")
        .expect("seed source");
    let runtime_root = temp_dir("agent-host-git-runtime");
    let mut workspace_roots = BTreeMap::new();
    workspace_roots.insert("primary".to_string(), workspace.clone());
    let backend =
        HostAgentEnvironmentBackend::new(runtime_root, workspace_roots).expect("backend");
    let mut runtime =
        AgentEnvironmentRuntime::new(
            host_execution_contract(),
            template(),
            verifier_policy(),
            backend,
        )
            .expect("runtime builds");

    runtime.start_turn("turn-1", "git init").expect("start turn");
    let git_init = runtime
        .execute_tool(
            "turn-1",
            invocation_with_payload(
                "tool-git",
                AgentToolKind::Git,
                serde_json::json!({
                    "workspace_root": "primary",
                    "args": ["init"]
                }),
                None,
                false,
                false,
            ),
        )
        .expect("git init");
    assert!(git_init.success, "git init failed: {:?}", git_init.stderr);

    runtime
        .start_turn("turn-2", "structured tool")
        .expect("start structured turn");
    let structured = runtime
        .execute_tool(
            "turn-2",
            invocation_with_payload(
                "tool-structured",
                AgentToolKind::StructuredTool,
                serde_json::json!({
                    "workspace_root": "primary",
                    "program": "python3",
                    "args": ["-c", "import json; print(json.dumps({'status':'ok','count':2}))"]
                }),
                None,
                true,
                false,
            ),
        )
        .expect("structured tool");
    assert!(structured.success);
    assert_eq!(
        structured
            .structured_output
            .as_ref()
            .and_then(|value| value.get("status"))
            .and_then(serde_json::Value::as_str),
        Some("ok")
    );
}

#[test]
fn host_backend_resumes_persisted_goal_and_turn_history() {
    let workspace = temp_dir("agent-host-resume-workspace");
    fs::create_dir_all(workspace.join("src")).expect("workspace dir");
    fs::write(workspace.join("src/lib.rs"), "pub fn value() -> i32 { 1 }\n")
        .expect("seed source");
    let runtime_root = temp_dir("agent-host-resume-runtime");
    let mut workspace_roots = BTreeMap::new();
    workspace_roots.insert("primary".to_string(), workspace.clone());

    let backend =
        HostAgentEnvironmentBackend::new(runtime_root.clone(), workspace_roots.clone()).expect("backend");
    let mut runtime =
        AgentEnvironmentRuntime::new(contract(), template(), verifier_policy(), backend)
            .expect("runtime builds");
    runtime.start_turn("turn-1", "read file").expect("start turn");
    runtime
        .execute_tool(
            "turn-1",
            invocation_with_payload(
                "tool-read",
                AgentToolKind::Filesystem,
                json_payload(
                    "read_text",
                    "primary",
                    "src/lib.rs",
                    None,
                    None,
                    None,
                    None,
                ),
                None,
                true,
                false,
            ),
        )
        .expect("read file");
    runtime
        .finish_turn(
            "turn-1",
            "{\"status\":\"in_progress\",\"artifacts\":[]}",
            false,
            Vec::new(),
            Some(goal_state(AgentGoalStatus::InProgress)),
        )
        .expect("persist in-progress goal");
    drop(runtime);

    let resumed_backend =
        HostAgentEnvironmentBackend::new(runtime_root.clone(), workspace_roots).expect("backend");
    let mut resumed = AgentEnvironmentRuntime::resume(
        resumed_backend,
        "agent-session-agent-contract-1",
        verifier_policy(),
    )
    .expect("resume runtime");

    assert_eq!(resumed.session().turns.len(), 1);
    assert_eq!(
        resumed
            .session()
            .persisted_goal
            .as_ref()
            .map(|goal| goal.status),
        Some(AgentGoalStatus::InProgress)
    );

    resumed
        .start_turn("turn-2", "finish task")
        .expect("start resumed turn");
    resumed
        .finish_turn(
            "turn-2",
            "{\"status\":\"complete\",\"artifacts\":[\"src/lib.rs\"]}",
            true,
            vec!["src/lib.rs".to_string()],
            Some(goal_state(AgentGoalStatus::Completed)),
        )
        .expect("finish resumed turn");

    assert_eq!(resumed.session().turns.len(), 2);
    assert_eq!(
        resumed
            .session()
            .persisted_goal
            .as_ref()
            .map(|goal| goal.status),
        Some(AgentGoalStatus::Completed)
    );
}

#[test]
fn host_backend_replays_session_from_trace_records() {
    let workspace = temp_dir("agent-host-replay-workspace");
    fs::create_dir_all(workspace.join("src")).expect("workspace dir");
    fs::write(workspace.join("src/lib.rs"), "pub fn value() -> i32 { 1 }\n")
        .expect("seed source");
    let runtime_root = temp_dir("agent-host-replay-runtime");
    let mut workspace_roots = BTreeMap::new();
    workspace_roots.insert("primary".to_string(), workspace.clone());

    let backend =
        HostAgentEnvironmentBackend::new(runtime_root.clone(), workspace_roots).expect("backend");
    let mut runtime =
        AgentEnvironmentRuntime::new(contract(), template(), verifier_policy(), backend)
            .expect("runtime builds");

    runtime
        .start_turn("turn-1", "read source")
        .expect("start turn");
    runtime
        .execute_tool(
            "turn-1",
            invocation_with_payload(
                "tool-read",
                AgentToolKind::Filesystem,
                json_payload(
                    "read_text",
                    "primary",
                    "src/lib.rs",
                    None,
                    None,
                    None,
                    None,
                ),
                None,
                true,
                false,
            ),
        )
        .expect("read file");
    runtime
        .finish_turn(
            "turn-1",
            "{\"status\":\"complete\",\"artifacts\":[\"src/lib.rs\"]}",
            true,
            vec!["src/lib.rs".to_string()],
            Some(goal_state(AgentGoalStatus::Completed)),
        )
        .expect("finish turn");

    let trace = runtime
        .backend()
        .load_trace("agent-session-agent-contract-1")
        .expect("load trace");
    assert!(trace.iter().any(|record| record.event_kind == "session_initialized"));
    assert!(trace.iter().any(|record| record.event_kind == "tool_invocation"));
    assert!(trace.iter().any(|record| record.event_kind == "tool_result"));
    assert!(trace.iter().any(|record| record.event_kind == "session_persisted"));

    let persisted = runtime
        .backend()
        .load_session("agent-session-agent-contract-1")
        .expect("load persisted session");
    let replayed = runtime
        .backend()
        .replay_session("agent-session-agent-contract-1")
        .expect("replay session");
    assert_eq!(replayed, persisted);
}

#[test]
fn host_backend_fault_injection_preserves_partial_side_effects_and_interruptions() {
    let workspace = temp_dir("agent-host-fault-workspace");
    fs::create_dir_all(workspace.join("src")).expect("workspace dir");
    fs::write(workspace.join("src/lib.rs"), "pub fn value() -> i32 { 1 }\n")
        .expect("seed source");
    let runtime_root = temp_dir("agent-host-fault-runtime");
    let mut workspace_roots = BTreeMap::new();
    workspace_roots.insert("primary".to_string(), workspace.clone());

    let backend =
        HostAgentEnvironmentBackend::new(runtime_root, workspace_roots).expect("backend");
    let mut runtime =
        AgentEnvironmentRuntime::new(host_execution_contract(), template(), verifier_policy(), backend)
            .expect("runtime builds");

    runtime.inject_fault(AgentInjectedFault {
        trigger_tool_kind: AgentToolKind::Patch,
        fault_kind: AgentFaultInjectionKind::PartialSideEffect,
        remaining_triggers: 1,
    });
    runtime
        .start_turn("turn-1", "patch with partial side effect")
        .expect("start turn");
    let patch = runtime
        .execute_tool(
            "turn-1",
            invocation_with_payload(
                "tool-patch",
                AgentToolKind::Patch,
                serde_json::json!({
                    "workspace_root": "primary",
                    "patch": concat!(
                        "diff --git a/src/lib.rs b/src/lib.rs\n",
                        "--- a/src/lib.rs\n",
                        "+++ b/src/lib.rs\n",
                        "@@ -1 +1 @@\n",
                        "-pub fn value() -> i32 { 1 }\n",
                        "+pub fn value() -> i32 { 2 }\n",
                    )
                }),
                None,
                false,
                true,
            ),
        )
        .expect("patch executes");
    assert!(!patch.success);
    assert_eq!(
        fs::read_to_string(workspace.join("src/lib.rs")).expect("patched source"),
        "pub fn value() -> i32 { 2 }\n"
    );

    runtime.inject_fault(AgentInjectedFault {
        trigger_tool_kind: AgentToolKind::Test,
        fault_kind: AgentFaultInjectionKind::InterruptedTask,
        remaining_triggers: 1,
    });
    runtime
        .start_turn("turn-2", "run interrupted test")
        .expect("start test turn");
    let interrupted = runtime
        .execute_tool(
            "turn-2",
            invocation_with_payload(
                "tool-test",
                AgentToolKind::Test,
                serde_json::json!({
                    "workspace_root": "primary",
                    "program": "sh",
                    "args": ["-c", "exit 0"]
                }),
                Some("tool-patch"),
                false,
                false,
            ),
        )
        .expect("test executes");
    assert!(!interrupted.success);
    assert_eq!(interrupted.exit_code, Some(130));
    assert_eq!(
        interrupted.fault_injected,
        Some(AgentFaultInjectionKind::InterruptedTask)
    );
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

fn shell_contract() -> AgentToolUseContract {
    let mut contract = contract();
    contract.allowed_tool_kinds.push(AgentToolKind::Shell);
    contract
}

fn host_execution_contract() -> AgentToolUseContract {
    let mut contract = contract();
    contract.allowed_tool_kinds.extend([
        AgentToolKind::Git,
        AgentToolKind::Test,
        AgentToolKind::Build,
    ]);
    contract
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
    invocation_with_payload(
        invocation_id,
        tool_kind,
        serde_json::json!({}),
        recovery_for_invocation_id,
        expects_json_only,
        mutates_workspace,
    )
}

fn invocation_with_payload(
    invocation_id: &str,
    tool_kind: AgentToolKind,
    structured_payload: serde_json::Value,
    recovery_for_invocation_id: Option<&str>,
    expects_json_only: bool,
    mutates_workspace: bool,
) -> AgentToolInvocation {
    AgentToolInvocation {
        invocation_id: invocation_id.to_string(),
        tool_kind,
        command_label: format!("{tool_kind:?}"),
        payload: None,
        structured_payload: Some(structured_payload),
        expects_json_only,
        mutates_workspace,
        recovery_for_invocation_id: recovery_for_invocation_id.map(ToString::to_string),
        submitted_at: "2026-07-02T00:00:01Z".to_string(),
    }
}

fn json_payload(
    operation: &str,
    workspace_root: &str,
    path: &str,
    content: Option<&str>,
    program: Option<&str>,
    args: Option<&[&str]>,
    stdin: Option<&str>,
) -> serde_json::Value {
    let mut payload = serde_json::json!({
        "operation": operation,
        "workspace_root": workspace_root,
        "path": path,
    });
    if let Some(content) = content {
        payload["content"] = serde_json::Value::String(content.to_string());
    }
    if let Some(program) = program {
        payload["program"] = serde_json::Value::String(program.to_string());
    }
    if let Some(args) = args {
        payload["args"] =
            serde_json::Value::Array(args.iter().map(|value| (*value).into()).collect());
    }
    if let Some(stdin) = stdin {
        payload["stdin"] = serde_json::Value::String(stdin.to_string());
    }
    payload
}

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("zipml-{label}-{nonce}"));
    fs::create_dir_all(&path).expect("temp dir");
    path
}
