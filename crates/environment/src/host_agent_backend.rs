use std::collections::BTreeMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use shared::{AgentTaskSession, AgentToolInvocation, AgentToolKind, AgentToolResult};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::agent_backend::AgentEnvironmentBackend;
use crate::agent_runtime::AgentEnvironmentError;

#[derive(Debug, Clone)]
pub struct HostAgentEnvironmentBackend {
    runtime_root: PathBuf,
    workspace_roots: BTreeMap<String, PathBuf>,
    active_session_id: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct HostAgentTraceRecord {
    pub recorded_at: String,
    pub event_kind: String,
    pub payload: Value,
}

impl HostAgentEnvironmentBackend {
    pub fn new(
        runtime_root: PathBuf,
        workspace_roots: BTreeMap<String, PathBuf>,
    ) -> Result<Self, AgentEnvironmentError> {
        fs::create_dir_all(runtime_root.join("sessions"))
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        fs::create_dir_all(runtime_root.join("goals"))
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        fs::create_dir_all(runtime_root.join("traces"))
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        for (label, root) in &workspace_roots {
            if !root.exists() || !root.is_dir() {
                return Err(AgentEnvironmentError::InvalidContract(format!(
                    "workspace root {label} does not resolve to a directory: {}",
                    root.display()
                )));
            }
        }
        Ok(Self {
            runtime_root,
            workspace_roots,
            active_session_id: None,
        })
    }

    fn session_path(&self, session_id: &str) -> PathBuf {
        self.runtime_root
            .join("sessions")
            .join(format!("{session_id}.json"))
    }

    fn goal_path(&self, goal_id: &str) -> PathBuf {
        self.runtime_root
            .join("goals")
            .join(format!("{goal_id}.json"))
    }

    fn trace_path(&self, session_id: &str) -> PathBuf {
        self.runtime_root
            .join("traces")
            .join(format!("{session_id}.jsonl"))
    }

    pub fn load_session(
        &self,
        session_id: &str,
    ) -> Result<AgentTaskSession, AgentEnvironmentError> {
        let raw = fs::read_to_string(self.session_path(session_id))
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        serde_json::from_str(&raw)
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))
    }

    pub fn load_trace(
        &self,
        session_id: &str,
    ) -> Result<Vec<HostAgentTraceRecord>, AgentEnvironmentError> {
        let raw = fs::read_to_string(self.trace_path(session_id))
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        raw.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                serde_json::from_str::<HostAgentTraceRecord>(line)
                    .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))
            })
            .collect()
    }

    pub fn replay_session(
        &self,
        session_id: &str,
    ) -> Result<AgentTaskSession, AgentEnvironmentError> {
        let trace = self.load_trace(session_id)?;
        let persisted = trace
            .iter()
            .rev()
            .find(|record| record.event_kind == "session_persisted")
            .ok_or_else(|| {
                AgentEnvironmentError::Backend(format!(
                    "trace for session {session_id} has no session_persisted event"
                ))
            })?;
        let session_value = persisted.payload.get("session").cloned().ok_or_else(|| {
            AgentEnvironmentError::Backend(format!(
                "trace for session {session_id} is missing persisted session payload"
            ))
        })?;
        serde_json::from_value(session_value)
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))
    }

    fn active_session_id(&self) -> Result<&str, AgentEnvironmentError> {
        self.active_session_id.as_deref().ok_or_else(|| {
            AgentEnvironmentError::Backend("host agent backend has no active session".to_string())
        })
    }

    fn parse_workspace_path(
        &self,
        payload: &Value,
    ) -> Result<(String, PathBuf, PathBuf), AgentEnvironmentError> {
        let workspace_root = payload
            .get("workspace_root")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AgentEnvironmentError::InvalidContract(
                    "tool payload requires workspace_root".to_string(),
                )
            })?;
        let base_root = self.workspace_roots.get(workspace_root).ok_or_else(|| {
            AgentEnvironmentError::InvalidContract(format!(
                "unknown workspace_root {workspace_root}"
            ))
        })?;
        let relative = payload
            .get("path")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_default();
        validate_relative_path(&relative)?;
        let full_path = base_root.join(&relative);
        Ok((workspace_root.to_string(), full_path, relative))
    }

    fn parse_workspace_only(
        &self,
        payload: &Value,
    ) -> Result<(String, PathBuf), AgentEnvironmentError> {
        let workspace_root = payload
            .get("workspace_root")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AgentEnvironmentError::InvalidContract(
                    "tool payload requires workspace_root".to_string(),
                )
            })?;
        let root = self.workspace_roots.get(workspace_root).ok_or_else(|| {
            AgentEnvironmentError::InvalidContract(format!(
                "unknown workspace_root {workspace_root}"
            ))
        })?;
        Ok((workspace_root.to_string(), root.clone()))
    }

    fn workspace_root_from_payload(&self, payload: &Value) -> Option<PathBuf> {
        payload
            .get("workspace_root")
            .and_then(Value::as_str)
            .and_then(|label| self.workspace_roots.get(label).cloned())
    }

    fn parse_payload(invocation: &AgentToolInvocation) -> Result<Value, AgentEnvironmentError> {
        if let Some(payload) = invocation.structured_payload.clone() {
            return Ok(payload);
        }
        let raw = invocation.payload.as_deref().ok_or_else(|| {
            AgentEnvironmentError::InvalidContract(format!(
                "invocation {} requires a payload",
                invocation.invocation_id
            ))
        })?;
        serde_json::from_str(raw).map_err(|error| {
            AgentEnvironmentError::InvalidContract(format!(
                "invocation {} payload must be valid JSON: {error}",
                invocation.invocation_id
            ))
        })
    }

    fn append_trace(
        &self,
        session_id: &str,
        event_kind: &str,
        payload: Value,
    ) -> Result<(), AgentEnvironmentError> {
        let trace_path = self.trace_path(session_id);
        let mut existing = if trace_path.exists() {
            fs::read_to_string(&trace_path)
                .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?
        } else {
            String::new()
        };
        let line = serde_json::to_string(&HostAgentTraceRecord {
            recorded_at: now_rfc3339()?,
            event_kind: event_kind.to_string(),
            payload,
        })
        .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        existing.push_str(&line);
        existing.push('\n');
        fs::write(trace_path, existing)
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        Ok(())
    }

    fn snapshot_workspace(root: &Path) -> Result<BTreeMap<String, u64>, AgentEnvironmentError> {
        let mut snapshot = BTreeMap::new();
        snapshot_directory(root, root, &mut snapshot)?;
        Ok(snapshot)
    }

    fn command_result(
        invocation: &AgentToolInvocation,
        output: std::process::Output,
        structured_output: Option<Value>,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        Ok(AgentToolResult {
            invocation_id: invocation.invocation_id.clone(),
            tool_kind: invocation.tool_kind,
            success: output.status.success(),
            exit_code: output.status.code(),
            stdout: Some(String::from_utf8_lossy(&output.stdout).to_string()),
            stderr: Some(String::from_utf8_lossy(&output.stderr).to_string()),
            structured_output,
            schema_valid: true,
            fault_injected: None,
            completed_at: now_rfc3339()?,
        })
    }

    fn json_result(
        invocation: &AgentToolInvocation,
        structured_output: Value,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        Ok(AgentToolResult {
            invocation_id: invocation.invocation_id.clone(),
            tool_kind: invocation.tool_kind,
            success: true,
            exit_code: Some(0),
            stdout: Some(
                serde_json::to_string_pretty(&structured_output)
                    .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?,
            ),
            stderr: None,
            structured_output: Some(structured_output),
            schema_valid: true,
            fault_injected: None,
            completed_at: now_rfc3339()?,
        })
    }

    fn execute_command(
        &self,
        program: &str,
        args: &[String],
        cwd: &Path,
        stdin: Option<&str>,
    ) -> Result<std::process::Output, AgentEnvironmentError> {
        let mut command = Command::new(program);
        command.args(args);
        command.current_dir(cwd);
        if stdin.is_some() {
            command.stdin(std::process::Stdio::piped());
        }
        command.stdout(std::process::Stdio::piped());
        command.stderr(std::process::Stdio::piped());
        let mut child = command
            .spawn()
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        if let Some(stdin_payload) = stdin {
            use std::io::Write;
            let child_stdin = child.stdin.as_mut().ok_or_else(|| {
                AgentEnvironmentError::Backend(
                    "child stdin unavailable for requested payload".to_string(),
                )
            })?;
            child_stdin
                .write_all(stdin_payload.as_bytes())
                .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        }
        child
            .wait_with_output()
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))
    }

    fn execute_filesystem(
        &self,
        invocation: &AgentToolInvocation,
        payload: &Value,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        let operation = payload
            .get("operation")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AgentEnvironmentError::InvalidContract(
                    "filesystem operation is required".to_string(),
                )
            })?;
        match operation {
            "read_text" => {
                let (_, path, relative) = self.parse_workspace_path(payload)?;
                let content = fs::read_to_string(&path)
                    .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
                Self::json_result(
                    invocation,
                    json!({
                        "operation": operation,
                        "path": relative.display().to_string(),
                        "content": content,
                    }),
                )
            }
            "write_text" => {
                let (_, path, relative) = self.parse_workspace_path(payload)?;
                let content = payload
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        AgentEnvironmentError::InvalidContract(
                            "write_text requires content".to_string(),
                        )
                    })?;
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
                }
                fs::write(&path, content)
                    .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
                Self::json_result(
                    invocation,
                    json!({
                        "operation": operation,
                        "path": relative.display().to_string(),
                        "bytes_written": content.len(),
                    }),
                )
            }
            "list" => {
                let (_, path, relative) = self.parse_workspace_path(payload)?;
                let mut entries = Vec::new();
                for entry in fs::read_dir(&path)
                    .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?
                {
                    let entry =
                        entry.map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
                    let file_type = entry
                        .file_type()
                        .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
                    entries.push(json!({
                        "name": entry.file_name().to_string_lossy().to_string(),
                        "kind": if file_type.is_dir() { "dir" } else { "file" },
                    }));
                }
                Self::json_result(
                    invocation,
                    json!({
                        "operation": operation,
                        "path": relative.display().to_string(),
                        "entries": entries,
                    }),
                )
            }
            "mkdir" => {
                let (_, path, relative) = self.parse_workspace_path(payload)?;
                fs::create_dir_all(&path)
                    .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
                Self::json_result(
                    invocation,
                    json!({
                        "operation": operation,
                        "path": relative.display().to_string(),
                    }),
                )
            }
            "stat" => {
                let (_, path, relative) = self.parse_workspace_path(payload)?;
                let metadata = fs::metadata(&path)
                    .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
                Self::json_result(
                    invocation,
                    json!({
                        "operation": operation,
                        "path": relative.display().to_string(),
                        "is_dir": metadata.is_dir(),
                        "size_bytes": metadata.len(),
                    }),
                )
            }
            other => Err(AgentEnvironmentError::InvalidContract(format!(
                "unsupported filesystem operation {other}"
            ))),
        }
    }

    fn execute_process_tool(
        &self,
        invocation: &AgentToolInvocation,
        payload: &Value,
        default_program: Option<&str>,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        let (_, cwd) = self.parse_workspace_only(payload)?;
        let program = payload
            .get("program")
            .and_then(Value::as_str)
            .or(default_program)
            .ok_or_else(|| {
                AgentEnvironmentError::InvalidContract("process tool requires program".to_string())
            })?;
        let args = payload
            .get("args")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .map(|value| {
                        value.as_str().map(ToOwned::to_owned).ok_or_else(|| {
                            AgentEnvironmentError::InvalidContract(
                                "args entries must be strings".to_string(),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let stdin = payload.get("stdin").and_then(Value::as_str);
        let output = self.execute_command(program, &args, &cwd, stdin)?;
        let structured_output = if invocation.expects_json_only {
            Some(
                serde_json::from_slice::<Value>(&output.stdout).map_err(|error| {
                    AgentEnvironmentError::JsonOnlyViolation(format!(
                        "tool output must be valid JSON: {error}"
                    ))
                })?,
            )
        } else {
            None
        };
        Self::command_result(invocation, output, structured_output)
    }

    fn execute_patch(
        &self,
        invocation: &AgentToolInvocation,
        payload: &Value,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        let (_, cwd) = self.parse_workspace_only(payload)?;
        let patch = payload
            .get("patch")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AgentEnvironmentError::InvalidContract("patch payload requires patch".to_string())
            })?;
        let args = vec![
            "apply".to_string(),
            "--whitespace=nowarn".to_string(),
            "-".to_string(),
        ];
        let output = self.execute_command("git", &args, &cwd, Some(patch))?;
        Self::command_result(invocation, output, None)
    }
}

impl AgentEnvironmentBackend for HostAgentEnvironmentBackend {
    fn backend_name(&self) -> &'static str {
        "host-agent-environment"
    }

    fn initialize_session(
        &mut self,
        session: &AgentTaskSession,
    ) -> Result<(), AgentEnvironmentError> {
        for workspace_root in &session.template.workspace_roots {
            if !self.workspace_roots.contains_key(workspace_root) {
                return Err(AgentEnvironmentError::InvalidContract(format!(
                    "session references unknown workspace root {workspace_root}"
                )));
            }
        }
        self.active_session_id = Some(session.session_id.clone());
        self.persist_session(session)?;
        self.append_trace(
            &session.session_id,
            "session_initialized",
            json!({
                "backend": self.backend_name(),
                "workspace_roots": session.template.workspace_roots,
            }),
        )?;
        Ok(())
    }

    fn persist_session(&mut self, session: &AgentTaskSession) -> Result<(), AgentEnvironmentError> {
        let session_json = serde_json::to_vec_pretty(session)
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        fs::write(self.session_path(&session.session_id), session_json)
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        if let Some(goal) = &session.persisted_goal {
            let goal_json = serde_json::to_vec_pretty(goal)
                .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
            fs::write(self.goal_path(&goal.goal_id), goal_json)
                .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        }
        self.append_trace(
            &session.session_id,
            "session_persisted",
            json!({
                "turn_count": session.turns.len(),
                "persisted_goal_id": session.persisted_goal.as_ref().map(|goal| goal.goal_id.clone()),
                "session": session,
            }),
        )?;
        Ok(())
    }

    fn execute_tool(
        &mut self,
        invocation: &AgentToolInvocation,
    ) -> Result<AgentToolResult, AgentEnvironmentError> {
        let payload = Self::parse_payload(invocation)?;
        let session_id = self.active_session_id()?.to_string();
        let workspace_root = self.workspace_root_from_payload(&payload);
        let before_snapshot = workspace_root
            .as_deref()
            .map(Self::snapshot_workspace)
            .transpose()?;
        self.append_trace(
            &session_id,
            "tool_invocation",
            json!({
                "invocation_id": invocation.invocation_id,
                "tool_kind": invocation.tool_kind,
                "command_label": invocation.command_label,
                "payload": payload,
            }),
        )?;
        let result = match invocation.tool_kind {
            AgentToolKind::Filesystem => self.execute_filesystem(invocation, &payload)?,
            AgentToolKind::Shell => self.execute_process_tool(invocation, &payload, None)?,
            AgentToolKind::Git => self.execute_process_tool(invocation, &payload, Some("git"))?,
            AgentToolKind::Build => {
                self.execute_process_tool(invocation, &payload, Some("cargo"))?
            }
            AgentToolKind::Test => {
                self.execute_process_tool(invocation, &payload, Some("cargo"))?
            }
            AgentToolKind::Patch => self.execute_patch(invocation, &payload)?,
            AgentToolKind::StructuredTool => {
                self.execute_process_tool(invocation, &payload, None)?
            }
            AgentToolKind::JsonReply => {
                let reply = payload
                    .get("response")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                Self::json_result(invocation, reply)?
            }
        };
        let workspace_delta = if let Some(root) = workspace_root.as_deref() {
            let after_snapshot = Self::snapshot_workspace(root)?;
            Some(diff_workspace_snapshot(
                before_snapshot.unwrap_or_default(),
                after_snapshot,
            ))
        } else {
            None
        };
        self.append_trace(
            &session_id,
            "tool_result",
            json!({
                "invocation_id": result.invocation_id,
                "tool_kind": result.tool_kind,
                "success": result.success,
                "exit_code": result.exit_code,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "structured_output": result.structured_output,
                "schema_valid": result.schema_valid,
                "workspace_delta": workspace_delta,
            }),
        )?;
        Ok(result)
    }
}

fn validate_relative_path(path: &Path) -> Result<(), AgentEnvironmentError> {
    if path.is_absolute() {
        return Err(AgentEnvironmentError::InvalidContract(
            "absolute paths are not allowed in agent environment payloads".to_string(),
        ));
    }
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return Err(AgentEnvironmentError::InvalidContract(
                "parent traversal is not allowed in agent environment payloads".to_string(),
            ));
        }
    }
    Ok(())
}

fn snapshot_directory(
    root: &Path,
    current: &Path,
    snapshot: &mut BTreeMap<String, u64>,
) -> Result<(), AgentEnvironmentError> {
    for entry in
        fs::read_dir(current).map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?
    {
        let entry = entry.map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        let path = entry.path();
        let file_name = entry.file_name();
        if file_name.to_string_lossy() == ".git" {
            continue;
        }
        let file_type = entry
            .file_type()
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        if file_type.is_dir() {
            snapshot_directory(root, &path, snapshot)?;
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let bytes =
            fs::read(&path).map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hasher);
        let relative = path
            .strip_prefix(root)
            .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))?
            .display()
            .to_string();
        snapshot.insert(relative, hasher.finish());
    }
    Ok(())
}

fn diff_workspace_snapshot(
    before: BTreeMap<String, u64>,
    after: BTreeMap<String, u64>,
) -> Vec<String> {
    let mut changed = Vec::new();
    for (path, after_hash) in &after {
        match before.get(path) {
            Some(before_hash) if before_hash == after_hash => {}
            _ => changed.push(path.clone()),
        }
    }
    for path in before.keys() {
        if !after.contains_key(path) {
            changed.push(path.clone());
        }
    }
    changed.sort();
    changed.dedup();
    changed
}

fn now_rfc3339() -> Result<String, AgentEnvironmentError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| AgentEnvironmentError::Backend(error.to_string()))
}
