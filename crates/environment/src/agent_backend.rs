use shared::{AgentToolInvocation, AgentToolResult};

use crate::agent_runtime::AgentEnvironmentError;

pub trait AgentEnvironmentBackend {
    fn backend_name(&self) -> &'static str;

    fn execute_tool(
        &mut self,
        invocation: &AgentToolInvocation,
    ) -> Result<AgentToolResult, AgentEnvironmentError>;
}
