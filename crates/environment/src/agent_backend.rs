use shared::{AgentTaskSession, AgentToolInvocation, AgentToolResult};

use crate::agent_runtime::AgentEnvironmentError;

pub trait AgentEnvironmentBackend {
    fn backend_name(&self) -> &'static str;

    fn initialize_session(
        &mut self,
        _session: &AgentTaskSession,
    ) -> Result<(), AgentEnvironmentError> {
        Ok(())
    }

    fn persist_session(
        &mut self,
        _session: &AgentTaskSession,
    ) -> Result<(), AgentEnvironmentError> {
        Ok(())
    }

    fn execute_tool(
        &mut self,
        invocation: &AgentToolInvocation,
    ) -> Result<AgentToolResult, AgentEnvironmentError>;
}
