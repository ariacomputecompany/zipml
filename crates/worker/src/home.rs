use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use shared::NodeIdentity;
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::WorkerRuntimeError;

#[derive(Debug, Clone)]
pub struct RuntimeHome {
    root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeHomeManifest {
    pub schema_version: u32,
    pub install_id: String,
    pub runtime_home: PathBuf,
    pub created_at: String,
}

impl RuntimeHome {
    pub fn discover() -> Result<Self, WorkerRuntimeError> {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .ok_or_else(|| WorkerRuntimeError::InvalidState("HOME is not set".to_string()))?;
        Ok(Self::new(home.join(".zipml")))
    }

    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn ensure_layout(&self) -> Result<(), WorkerRuntimeError> {
        fs::create_dir_all(self.nodes_dir())?;
        fs::create_dir_all(self.logs_dir())?;
        Ok(())
    }

    pub fn load_or_create_manifest(&self) -> Result<RuntimeHomeManifest, WorkerRuntimeError> {
        self.ensure_layout()?;
        let path = self.manifest_path();
        if path.exists() {
            return self.read_json(&path);
        }

        let created_at = now_rfc3339()?;
        let install_id = hashed_identifier("install", self.root(), &created_at);
        let manifest = RuntimeHomeManifest {
            schema_version: 1,
            install_id,
            runtime_home: self.root.clone(),
            created_at,
        };
        self.write_json(&path, &manifest)?;
        Ok(manifest)
    }

    pub fn load_or_create_node_identity(&self) -> Result<NodeIdentity, WorkerRuntimeError> {
        self.ensure_layout()?;
        let manifest = self.load_or_create_manifest()?;
        let path = self.node_identity_path();
        if path.exists() {
            return self.read_json(&path);
        }

        let machine_name = std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown-host".to_string());
        let created_at = now_rfc3339()?;
        let node_id =
            hashed_identifier("node", self.root(), &format!("{machine_name}:{created_at}"));
        let identity = NodeIdentity {
            node_id,
            install_id: manifest.install_id,
            machine_name,
            runtime_home: self.root.clone(),
            created_at,
        };
        self.write_json(&path, &identity)?;
        Ok(identity)
    }

    pub fn next_runtime_generation(&self, node_id: &str) -> Result<String, WorkerRuntimeError> {
        self.ensure_layout()?;
        let manifest = self.load_or_create_manifest()?;
        let created_at = now_rfc3339()?;
        Ok(hashed_identifier(
            "runtime",
            &self.node_dir(node_id),
            &format!("{}:{created_at}", manifest.install_id),
        ))
    }

    pub fn node_dir(&self, node_id: &str) -> PathBuf {
        self.nodes_dir().join(node_id)
    }

    pub fn workers_dir(&self, node_id: &str) -> PathBuf {
        self.node_dir(node_id).join("workers")
    }

    pub fn worker_dir(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.workers_dir(node_id).join(worker_id)
    }

    pub fn worker_spec_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_dir(node_id, worker_id).join("spec.json")
    }

    pub fn worker_state_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_dir(node_id, worker_id).join("state.json")
    }

    pub fn worker_bootstrap_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_dir(node_id, worker_id).join("bootstrap.json")
    }

    pub fn worker_control_dir(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_dir(node_id, worker_id).join("control")
    }

    pub fn worker_requests_dir(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_control_dir(node_id, worker_id).join("requests")
    }

    pub fn worker_responses_dir(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_control_dir(node_id, worker_id)
            .join("responses")
    }

    pub fn worker_heartbeat_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_control_dir(node_id, worker_id)
            .join("heartbeat.json")
    }

    pub fn worker_health_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_control_dir(node_id, worker_id)
            .join("health.json")
    }

    pub fn worker_metrics_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_control_dir(node_id, worker_id)
            .join("metrics.json")
    }

    pub fn worker_terminal_state_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_control_dir(node_id, worker_id)
            .join("terminal-state.json")
    }

    pub fn worker_checkpoints_dir(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.worker_control_dir(node_id, worker_id)
            .join("checkpoints")
    }

    pub fn worker_log_path(&self, node_id: &str, worker_id: &str) -> PathBuf {
        self.logs_dir()
            .join(node_id)
            .join(format!("{worker_id}.log"))
    }

    pub fn worker_runtime_status_path(&self, node_id: &str, network_id: &str) -> PathBuf {
        self.node_dir(node_id)
            .join("networks")
            .join(network_id)
            .join("runtime-status.json")
    }

    pub fn ensure_worker_dirs(
        &self,
        node_id: &str,
        worker_id: &str,
    ) -> Result<(), WorkerRuntimeError> {
        fs::create_dir_all(self.worker_dir(node_id, worker_id))?;
        fs::create_dir_all(self.worker_requests_dir(node_id, worker_id))?;
        fs::create_dir_all(self.worker_responses_dir(node_id, worker_id))?;
        fs::create_dir_all(self.worker_checkpoints_dir(node_id, worker_id))?;
        fs::create_dir_all(self.logs_dir().join(node_id))?;
        Ok(())
    }

    pub fn ensure_network_dirs(
        &self,
        node_id: &str,
        network_id: &str,
    ) -> Result<(), WorkerRuntimeError> {
        fs::create_dir_all(self.node_dir(node_id).join("networks").join(network_id))?;
        Ok(())
    }

    pub fn read_json<T: for<'de> Deserialize<'de>>(
        &self,
        path: &Path,
    ) -> Result<T, WorkerRuntimeError> {
        let contents = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&contents)?)
    }

    pub fn write_json<T: Serialize>(
        &self,
        path: &Path,
        value: &T,
    ) -> Result<(), WorkerRuntimeError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let payload = serde_json::to_string_pretty(value)?;
        fs::write(path, payload)?;
        Ok(())
    }

    fn node_identity_path(&self) -> PathBuf {
        self.root.join("node.json")
    }

    fn manifest_path(&self) -> PathBuf {
        self.root.join("runtime-home.json")
    }

    fn nodes_dir(&self) -> PathBuf {
        self.root.join("nodes")
    }

    fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }
}

fn hashed_identifier(kind: &str, scope: &Path, material: &str) -> String {
    let mut hasher = DefaultHasher::new();
    kind.hash(&mut hasher);
    scope.hash(&mut hasher);
    material.hash(&mut hasher);
    std::process::id().hash(&mut hasher);
    format!("{kind}-{:016x}", hasher.finish())
}

pub(crate) fn now_rfc3339() -> Result<String, WorkerRuntimeError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| WorkerRuntimeError::InvalidState(error.to_string()))
}
