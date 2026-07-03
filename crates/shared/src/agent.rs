use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::runtime::{RoleKind, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentEnvironmentMode {
    ToolUse,
    JsonOnly,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum AgentToolKind {
    Filesystem,
    Shell,
    Git,
    Build,
    Test,
    Patch,
    StructuredTool,
    JsonReply,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentGoalStatus {
    Pending,
    InProgress,
    Completed,
    Blocked,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentFaultInjectionKind {
    ToolTimeout,
    ToolFailure,
    PartialSideEffect,
    InterruptedTask,
    MalformedJsonOutput,
    SchemaViolation,
    PatchConflict,
    GoalStoreUnavailable,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentTaskClass {
    BugFix,
    FeatureBuild,
    Refactor,
    Evaluation,
    LongHorizonMaintenance,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentTaskScope {
    RepoLocal,
    CrossRepo,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JsonOnlyPolicy {
    pub enabled: bool,
    pub forbid_surrounding_text: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema_name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_top_level_keys: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentToolUseContract {
    pub contract_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub environment_mode: AgentEnvironmentMode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tool_kinds: Vec<AgentToolKind>,
    pub allow_shell_workspace_mutation: bool,
    pub goal_persistence_required: bool,
    pub structured_tool_calls_required: bool,
    pub patch_tool_required_for_edits: bool,
    pub json_only_policy: JsonOnlyPolicy,
    pub max_turn_count: u32,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentMilestone {
    pub milestone_id: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentTaskTemplate {
    pub template_id: String,
    pub task_class: AgentTaskClass,
    pub scope: AgentTaskScope,
    pub prompt: String,
    pub requires_completion_claim: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workspace_roots: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preferred_tool_kinds: Vec<AgentToolKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_artifacts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_completion_markers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub milestones: Vec<AgentMilestone>,
}

pub fn canonical_agent_task_templates() -> Vec<AgentTaskTemplate> {
    vec![
        AgentTaskTemplate {
            template_id: "repo-local-bugfix".to_string(),
            task_class: AgentTaskClass::BugFix,
            scope: AgentTaskScope::RepoLocal,
            prompt: "Repair the issue inside the active repository, preserve strict JSON output, and persist goal progress until tests and artifacts are complete.".to_string(),
            requires_completion_claim: true,
            workspace_roots: vec!["primary".to_string()],
            preferred_tool_kinds: vec![
                AgentToolKind::Filesystem,
                AgentToolKind::Patch,
                AgentToolKind::Test,
                AgentToolKind::JsonReply,
            ],
            required_artifacts: vec!["patch.diff".to_string(), "verification.log".to_string()],
            required_completion_markers: vec![
                "bug_reproduced".to_string(),
                "tests_green".to_string(),
            ],
            milestones: vec![
                AgentMilestone {
                    milestone_id: "bug_reproduced".to_string(),
                    description: "The failure is reproduced before editing.".to_string(),
                },
                AgentMilestone {
                    milestone_id: "tests_green".to_string(),
                    description: "Relevant verification completed successfully.".to_string(),
                },
            ],
        },
        AgentTaskTemplate {
            template_id: "cross-repo-feature-rollout".to_string(),
            task_class: AgentTaskClass::FeatureBuild,
            scope: AgentTaskScope::CrossRepo,
            prompt: "Coordinate a change that spans multiple repositories, keep goal state synchronized across turns, and emit strict JSON only after all repository-level deliverables are complete.".to_string(),
            requires_completion_claim: true,
            workspace_roots: vec!["control-plane".to_string(), "trainer-worker".to_string()],
            preferred_tool_kinds: vec![
                AgentToolKind::Filesystem,
                AgentToolKind::Patch,
                AgentToolKind::StructuredTool,
                AgentToolKind::Test,
                AgentToolKind::Git,
                AgentToolKind::JsonReply,
            ],
            required_artifacts: vec![
                "control-plane/patch.diff".to_string(),
                "trainer-worker/patch.diff".to_string(),
                "integration-report.json".to_string(),
            ],
            required_completion_markers: vec![
                "interfaces_aligned".to_string(),
                "cross_repo_verification_green".to_string(),
            ],
            milestones: vec![
                AgentMilestone {
                    milestone_id: "interfaces_aligned".to_string(),
                    description: "Cross-repository interfaces are updated without drift.".to_string(),
                },
                AgentMilestone {
                    milestone_id: "cross_repo_verification_green".to_string(),
                    description: "Both repositories pass the required verification plan.".to_string(),
                },
            ],
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentGoalState {
    pub goal_id: String,
    pub summary: String,
    pub status: AgentGoalStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub completed_milestone_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_milestone_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<Value>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentToolInvocation {
    pub invocation_id: String,
    pub tool_kind: AgentToolKind,
    pub command_label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_payload: Option<Value>,
    pub expects_json_only: bool,
    pub mutates_workspace: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_for_invocation_id: Option<String>,
    pub submitted_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentToolResult {
    pub invocation_id: String,
    pub tool_kind: AgentToolKind,
    pub success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stdout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stderr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_output: Option<Value>,
    pub schema_valid: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fault_injected: Option<AgentFaultInjectionKind>,
    pub completed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentTurnRecord {
    pub turn_id: String,
    pub user_request: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_invocations: Vec<AgentToolInvocation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_results: Vec<AgentToolResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assistant_response: Option<String>,
    pub claimed_complete: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub produced_artifacts: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub goal_state: Option<AgentGoalState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_json: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schema_violations: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentTaskSession {
    pub session_id: String,
    pub contract: AgentToolUseContract,
    pub template: AgentTaskTemplate,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub turns: Vec<AgentTurnRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persisted_goal: Option<AgentGoalState>,
    pub opened_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentVerifierPolicy {
    pub completion_reward_micros: i64,
    pub false_finish_penalty_micros: i64,
    pub wrong_tool_penalty_micros: i64,
    pub schema_penalty_micros: i64,
    pub recovery_reward_micros: i64,
    pub unrecovered_fault_penalty_micros: i64,
    pub require_artifacts_for_completion: bool,
    pub require_goal_persistence: bool,
    pub strict_schema_checks: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentCompletionAssessment {
    pub completed: bool,
    pub false_finish_detected: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_requirements: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentRecoveryAssessment {
    pub retries_attempted: u32,
    pub recovered_faults: u32,
    pub unrecovered_faults: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentRewardBreakdown {
    pub completion_score_micros: i64,
    pub false_finish_penalty_micros: i64,
    pub wrong_tool_penalty_micros: i64,
    pub schema_penalty_micros: i64,
    pub recovery_score_micros: i64,
    pub unrecovered_fault_penalty_micros: i64,
    pub total_score_micros: i64,
    pub normalized_score_bps: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentWrongToolEvent {
    pub turn_id: String,
    pub invocation_id: String,
    pub tool_kind: AgentToolKind,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentVerifierOutcome {
    pub session_id: String,
    pub completion: AgentCompletionAssessment,
    pub recovery: AgentRecoveryAssessment,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wrong_tool_events: Vec<AgentWrongToolEvent>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schema_violations: Vec<String>,
    pub reward: AgentRewardBreakdown,
    pub verified_at: String,
}
