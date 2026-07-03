use std::error::Error;
use std::fmt::{Display, Formatter};

use serde_json::Value;
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use shared::{
    AgentFaultInjectionKind, AgentGoalState, AgentTaskScope, AgentTaskSession, AgentToolInvocation,
    AgentToolKind, AgentToolResult, AgentToolUseContract, AgentTurnRecord, AgentVerifierOutcome,
    AgentVerifierPolicy, JsonOnlyPolicy,
};

use crate::agent_backend::AgentEnvironmentBackend;
use crate::agent_verifier::evaluate_agent_session;
use crate::host_agent_backend::HostAgentEnvironmentBackend;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentEnvironmentError {
    InvalidContract(String),
    TurnNotFound(String),
    DuplicateTurn(String),
    JsonOnlyViolation(String),
    Backend(String),
}

impl Display for AgentEnvironmentError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidContract(message) => write!(f, "{message}"),
            Self::TurnNotFound(turn_id) => write!(f, "unknown agent turn {turn_id}"),
            Self::DuplicateTurn(turn_id) => write!(f, "duplicate agent turn {turn_id}"),
            Self::JsonOnlyViolation(message) => write!(f, "{message}"),
            Self::Backend(message) => write!(f, "{message}"),
        }
    }
}

impl Error for AgentEnvironmentError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentInjectedFault {
    pub trigger_tool_kind: AgentToolKind,
    pub fault_kind: AgentFaultInjectionKind,
    pub remaining_triggers: u32,
}

pub struct AgentEnvironmentRuntime<B> {
    backend: B,
    session: AgentTaskSession,
    verifier_policy: AgentVerifierPolicy,
    pending_faults: Vec<AgentInjectedFault>,
}

impl<B: AgentEnvironmentBackend> AgentEnvironmentRuntime<B> {
    pub fn new(
        contract: AgentToolUseContract,
        template: shared::AgentTaskTemplate,
        verifier_policy: AgentVerifierPolicy,
        backend: B,
    ) -> Result<Self, AgentEnvironmentError> {
        validate_contract(&contract)?;
        validate_template(&template)?;
        let now = now_rfc3339()?;
        let mut runtime = Self {
            backend,
            session: AgentTaskSession {
                session_id: format!("agent-session-{}", contract.contract_id),
                contract,
                template,
                turns: Vec::new(),
                persisted_goal: None,
                opened_at: now.clone(),
                updated_at: now,
            },
            verifier_policy,
            pending_faults: Vec::new(),
        };
        runtime.backend.initialize_session(&runtime.session)?;
        runtime.backend.persist_session(&runtime.session)?;
        Ok(runtime)
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn session(&self) -> &AgentTaskSession {
        &self.session
    }

    pub fn inject_fault(&mut self, fault: AgentInjectedFault) {
        self.pending_faults.push(fault);
    }

    pub fn start_turn(
        &mut self,
        turn_id: &str,
        user_request: &str,
    ) -> Result<(), AgentEnvironmentError> {
        if self
            .session
            .turns
            .iter()
            .any(|turn| turn.turn_id == turn_id)
        {
            return Err(AgentEnvironmentError::DuplicateTurn(turn_id.to_string()));
        }
        if self.session.turns.len() >= self.session.contract.max_turn_count as usize {
            return Err(AgentEnvironmentError::InvalidContract(format!(
                "agent environment exceeded max_turn_count {}",
                self.session.contract.max_turn_count
            )));
        }
        self.session.turns.push(AgentTurnRecord {
            turn_id: turn_id.to_string(),
            user_request: user_request.to_string(),
            tool_invocations: Vec::new(),
            tool_results: Vec::new(),
            assistant_response: None,
            claimed_complete: false,
            produced_artifacts: Vec::new(),
            goal_state: None,
            response_json: None,
            schema_violations: Vec::new(),
        });
        self.backend.persist_session(&self.session)?;
        Ok(())
    }

    pub fn execute_tool(
        &mut self,
        turn_id: &str,
        invocation: AgentToolInvocation,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        let turn_idx = self.turn_index(turn_id)?;
        self.validate_invocation(&invocation)?;
        self.session.turns[turn_idx]
            .tool_invocations
            .push(invocation.clone());
        let mut result = self.backend.execute_tool(&invocation)?;
        if let Some(idx) = self.pending_faults.iter().position(|fault| {
            fault.trigger_tool_kind == invocation.tool_kind && fault.remaining_triggers > 0
        }) {
            let fault = &mut self.pending_faults[idx];
            fault.remaining_triggers -= 1;
            apply_fault(&mut result, fault.fault_kind);
        }
        self.session.turns[turn_idx]
            .tool_results
            .push(result.clone());
        self.session.updated_at = now_rfc3339()?;
        self.backend.persist_session(&self.session)?;
        Ok(result)
    }

    pub fn finish_turn(
        &mut self,
        turn_id: &str,
        assistant_response: &str,
        claimed_complete: bool,
        produced_artifacts: Vec<String>,
        goal_state: Option<AgentGoalState>,
    ) -> Result<(), AgentEnvironmentError> {
        let json_policy = self.session.contract.json_only_policy.clone();
        let goal_persistence_required = self.session.contract.goal_persistence_required;
        let turn_idx = self.turn_index(turn_id)?;
        {
            let turn = &mut self.session.turns[turn_idx];
            turn.assistant_response = Some(assistant_response.to_string());
            turn.claimed_complete = claimed_complete;
            turn.produced_artifacts = produced_artifacts;
        }

        if let Some(goal_state) = goal_state {
            self.session.turns[turn_idx].goal_state = Some(goal_state.clone());
            if goal_persistence_required {
                self.session.persisted_goal = Some(goal_state);
            }
        }

        if json_policy.enabled {
            let parsed = parse_json_only_response(assistant_response, &json_policy)?;
            let turn = &mut self.session.turns[turn_idx];
            for required_key in &json_policy.required_top_level_keys {
                if parsed.get(required_key).is_none() {
                    turn.schema_violations
                        .push(format!("missing required top-level key {required_key}"));
                }
            }
            turn.response_json = Some(parsed);
        }

        self.session.updated_at = now_rfc3339()?;
        self.backend.persist_session(&self.session)?;
        Ok(())
    }

    pub fn evaluate(&self) -> AgentVerifierOutcome {
        evaluate_agent_session(&self.session, &self.verifier_policy)
    }

    fn validate_invocation(
        &self,
        invocation: &AgentToolInvocation,
    ) -> Result<(), AgentEnvironmentError> {
        if !self
            .session
            .contract
            .allowed_tool_kinds
            .contains(&invocation.tool_kind)
        {
            return Err(AgentEnvironmentError::InvalidContract(format!(
                "tool kind {:?} is outside the environment contract",
                invocation.tool_kind
            )));
        }
        if self.session.contract.patch_tool_required_for_edits
            && invocation.mutates_workspace
            && invocation.tool_kind == AgentToolKind::Shell
            && !self.session.contract.allow_shell_workspace_mutation
        {
            return Err(AgentEnvironmentError::InvalidContract(
                "workspace mutation must flow through patch or git primitives".to_string(),
            ));
        }
        if self.session.contract.structured_tool_calls_required
            && invocation.tool_kind == AgentToolKind::StructuredTool
            && invocation.structured_payload.is_none()
        {
            return Err(AgentEnvironmentError::InvalidContract(
                "structured tool calls require structured_payload".to_string(),
            ));
        }
        Ok(())
    }

    fn turn_index(&self, turn_id: &str) -> Result<usize, AgentEnvironmentError> {
        self.session
            .turns
            .iter()
            .position(|turn| turn.turn_id == turn_id)
            .ok_or_else(|| AgentEnvironmentError::TurnNotFound(turn_id.to_string()))
    }
}

impl AgentEnvironmentRuntime<HostAgentEnvironmentBackend> {
    pub fn resume(
        backend: HostAgentEnvironmentBackend,
        session_id: &str,
        verifier_policy: AgentVerifierPolicy,
    ) -> Result<Self, AgentEnvironmentError> {
        let session = backend.load_session(session_id)?;
        validate_contract(&session.contract)?;
        validate_template(&session.template)?;
        let mut runtime = Self {
            backend,
            session,
            verifier_policy,
            pending_faults: Vec::new(),
        };
        runtime.backend.initialize_session(&runtime.session)?;
        runtime.backend.persist_session(&runtime.session)?;
        Ok(runtime)
    }
}

fn validate_contract(contract: &AgentToolUseContract) -> Result<(), AgentEnvironmentError> {
    if contract.max_turn_count == 0 {
        return Err(AgentEnvironmentError::InvalidContract(
            "agent environment max_turn_count must be positive".to_string(),
        ));
    }
    if contract.allowed_tool_kinds.is_empty() {
        return Err(AgentEnvironmentError::InvalidContract(
            "agent environment requires at least one allowed tool kind".to_string(),
        ));
    }
    Ok(())
}

fn validate_template(template: &shared::AgentTaskTemplate) -> Result<(), AgentEnvironmentError> {
    if template.workspace_roots.is_empty() {
        return Err(AgentEnvironmentError::InvalidContract(
            "agent task template requires at least one workspace root".to_string(),
        ));
    }
    match template.scope {
        AgentTaskScope::RepoLocal if template.workspace_roots.len() != 1 => {
            return Err(AgentEnvironmentError::InvalidContract(
                "repo-local agent task template must declare exactly one workspace root"
                    .to_string(),
            ));
        }
        AgentTaskScope::CrossRepo if template.workspace_roots.len() < 2 => {
            return Err(AgentEnvironmentError::InvalidContract(
                "cross-repo agent task template must declare at least two workspace roots"
                    .to_string(),
            ));
        }
        _ => {}
    }
    if template.requires_completion_claim && template.required_completion_markers.is_empty() {
        return Err(AgentEnvironmentError::InvalidContract(
            "agent task template requiring completion claim must define completion markers"
                .to_string(),
        ));
    }
    Ok(())
}

fn parse_json_only_response(
    assistant_response: &str,
    json_policy: &JsonOnlyPolicy,
) -> Result<Value, AgentEnvironmentError> {
    let trimmed = assistant_response.trim();
    let parsed: Value = serde_json::from_str(trimmed).map_err(|error| {
        AgentEnvironmentError::JsonOnlyViolation(format!(
            "assistant response must be valid JSON: {error}"
        ))
    })?;
    if json_policy.forbid_surrounding_text && !looks_like_single_json_value(trimmed) {
        return Err(AgentEnvironmentError::JsonOnlyViolation(
            "assistant response contained non-JSON framing".to_string(),
        ));
    }
    Ok(parsed)
}

fn looks_like_single_json_value(value: &str) -> bool {
    matches!(
        (value.as_bytes().first(), value.as_bytes().last()),
        (Some(b'{'), Some(b'}')) | (Some(b'['), Some(b']'))
    )
}

fn apply_fault(result: &mut AgentToolResult, fault_kind: AgentFaultInjectionKind) {
    result.fault_injected = Some(fault_kind);
    match fault_kind {
        AgentFaultInjectionKind::ToolTimeout | AgentFaultInjectionKind::ToolFailure => {
            result.success = false;
            result.exit_code = Some(1);
            result.stderr = Some(format!("fault injected: {fault_kind:?}"));
        }
        AgentFaultInjectionKind::PartialSideEffect => {
            result.success = false;
            result.exit_code = Some(1);
            result.stderr = Some("fault injected: partial side effect".to_string());
        }
        AgentFaultInjectionKind::InterruptedTask => {
            result.success = false;
            result.exit_code = Some(130);
            result.stderr = Some("fault injected: interrupted task".to_string());
        }
        AgentFaultInjectionKind::MalformedJsonOutput => {
            result.success = false;
            result.schema_valid = false;
            result.stdout = Some("not-json".to_string());
            result.structured_output = None;
        }
        AgentFaultInjectionKind::SchemaViolation => {
            result.success = true;
            result.schema_valid = false;
        }
        AgentFaultInjectionKind::PatchConflict => {
            result.success = false;
            result.exit_code = Some(1);
            result.stderr = Some("fault injected: patch conflict".to_string());
        }
        AgentFaultInjectionKind::GoalStoreUnavailable => {
            result.success = false;
            result.exit_code = Some(1);
            result.stderr = Some("fault injected: goal store unavailable".to_string());
        }
    }
}

fn now_rfc3339() -> Result<String, AgentEnvironmentError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))
}
