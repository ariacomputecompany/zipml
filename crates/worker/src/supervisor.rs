use std::collections::BTreeMap;
use std::fs;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use shared::{
    ExternalTrainerBackend, NodeIdentity, PythonRuntimeManager, TrainerWorkerFramework,
    TrainerWorkerHealth, TrainerWorkerProcessModel, TrainerWorkerProtocol, TrainerWorkerRpcMethod,
    TrainerWorkerRpcRequest, TrainerWorkerRpcResponse, TrainerWorkerTerminalState, WorkerHeartbeat,
    WorkerLogChunk, WorkerProcessRecord, WorkerProcessSpec, WorkerProcessStatus,
};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::home::now_rfc3339;
use crate::{RuntimeHome, WorkerRuntimeError};

pub struct WorkerSupervisor {
    home: RuntimeHome,
    node: NodeIdentity,
    runtime_generation: String,
    workers: BTreeMap<String, ManagedWorker>,
}

struct ManagedWorker {
    spec: WorkerProcessSpec,
    record: WorkerProcessRecord,
    child: Option<Child>,
}

impl WorkerSupervisor {
    pub fn new(home: RuntimeHome) -> Result<Self, WorkerRuntimeError> {
        let node = home.load_or_create_node_identity()?;
        let runtime_generation = home.next_runtime_generation(&node.node_id)?;
        let mut supervisor = Self {
            home,
            node,
            runtime_generation,
            workers: BTreeMap::new(),
        };
        supervisor.recover_persisted_workers()?;
        Ok(supervisor)
    }

    pub fn node_identity(&self) -> &NodeIdentity {
        &self.node
    }

    pub fn runtime_generation(&self) -> &str {
        &self.runtime_generation
    }

    pub fn launch(
        &mut self,
        spec: WorkerProcessSpec,
    ) -> Result<WorkerProcessRecord, WorkerRuntimeError> {
        validate_worker_process_spec(&spec)?;
        self.home
            .ensure_worker_dirs(&self.node.node_id, &spec.worker_id)?;
        self.prepare_worker_control_plane(&spec.worker_id)?;
        self.home.write_json(
            &self
                .home
                .worker_spec_path(&self.node.node_id, &spec.worker_id),
            &spec,
        )?;
        let (child, record) = self.spawn_worker(&spec, WorkerProcessStatus::Starting, 0, 0)?;
        self.home.write_json(&record.state_path, &record)?;
        self.workers.insert(
            spec.worker_id.clone(),
            ManagedWorker {
                spec,
                record: record.clone(),
                child: Some(child),
            },
        );
        Ok(record)
    }

    pub fn record_heartbeat(
        &mut self,
        worker_id: &str,
        heartbeat: WorkerHeartbeat,
    ) -> Result<(), WorkerRuntimeError> {
        let Some(managed) = self.workers.get_mut(worker_id) else {
            return Err(WorkerRuntimeError::UnknownWorker(worker_id.to_string()));
        };
        if heartbeat.runtime_generation != managed.record.runtime_generation {
            return Err(WorkerRuntimeError::InvalidState(format!(
                "heartbeat runtime generation mismatch for worker {worker_id}: expected {}, got {}",
                managed.record.runtime_generation, heartbeat.runtime_generation
            )));
        }
        managed.record.status = WorkerProcessStatus::Running;
        managed.record.last_heartbeat_at = Some(heartbeat.observed_at);
        managed.record.last_error = None;
        self.home
            .write_json(&managed.record.state_path, &managed.record)?;
        Ok(())
    }

    pub fn reconcile(&mut self, now: &str) -> Result<Vec<WorkerProcessRecord>, WorkerRuntimeError> {
        let mut updated = Vec::new();
        let worker_ids = self.workers.keys().cloned().collect::<Vec<_>>();
        for worker_id in worker_ids {
            let mut restart = None::<(WorkerProcessSpec, u64, u32)>;
            let home = self.home.clone();
            let node_id = self.node.node_id.clone();
            {
                let managed = self
                    .workers
                    .get_mut(&worker_id)
                    .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.clone()))?;

                refresh_heartbeat_from_disk(&home, &node_id, managed)?;

                if let Some(child) = managed.child.as_mut() {
                    if let Some(status) = child.try_wait()? {
                        managed.record.pid = None;
                        managed.record.last_exit_at = Some(now.to_string());
                        let clean_exit = status.success();
                        let should_restart = managed.record.restart_count
                            < managed.spec.restart_policy.max_restarts
                            && (!clean_exit || managed.spec.restart_policy.restart_on_clean_exit);
                        if should_restart {
                            managed.record.status = WorkerProcessStatus::Restarting;
                            managed.record.restart_count += 1;
                            managed.record.restart_epoch += 1;
                            restart = Some((
                                managed.spec.clone(),
                                managed.record.restart_epoch,
                                managed.record.restart_count,
                            ));
                        } else {
                            managed.record.status = if clean_exit {
                                WorkerProcessStatus::Exited
                            } else {
                                WorkerProcessStatus::Failed
                            };
                        }
                        managed.child = None;
                    } else if missed_heartbeat(
                        now,
                        managed.record.last_heartbeat_at.as_deref(),
                        managed.spec.heartbeat_ttl_ms,
                    )? {
                        child.kill()?;
                        let _ = child.wait();
                        managed.record.pid = None;
                        managed.record.last_exit_at = Some(now.to_string());
                        managed.record.status = WorkerProcessStatus::Restarting;
                        managed.record.last_error = Some("heartbeat_timeout".to_string());
                        managed.record.restart_count += 1;
                        managed.record.restart_epoch += 1;
                        restart = Some((
                            managed.spec.clone(),
                            managed.record.restart_epoch,
                            managed.record.restart_count,
                        ));
                        managed.child = None;
                    } else {
                        managed.record.pid = Some(child.id());
                    }
                }

                self.home
                    .write_json(&managed.record.state_path, &managed.record)?;
                updated.push(managed.record.clone());
            }

            if let Some((spec, restart_epoch, restart_count)) = restart {
                let (child, record) = self.spawn_worker(
                    &spec,
                    WorkerProcessStatus::Restarting,
                    restart_epoch,
                    restart_count,
                )?;
                let managed = self
                    .workers
                    .get_mut(&worker_id)
                    .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.clone()))?;
                managed.child = Some(child);
                managed.record = record.clone();
                self.home
                    .write_json(&managed.record.state_path, &managed.record)?;
                updated.push(record);
            }
        }
        Ok(updated)
    }

    pub fn worker_record(&self, worker_id: &str) -> Option<&WorkerProcessRecord> {
        self.workers.get(worker_id).map(|managed| &managed.record)
    }

    pub fn worker_spec(&self, worker_id: &str) -> Option<&WorkerProcessSpec> {
        self.workers.get(worker_id).map(|managed| &managed.spec)
    }

    pub fn worker_records(&self) -> Vec<WorkerProcessRecord> {
        self.workers
            .values()
            .map(|managed| managed.record.clone())
            .collect()
    }

    pub fn trainer_health(
        &self,
        worker_id: &str,
        timeout: Duration,
    ) -> Result<TrainerWorkerHealth, WorkerRuntimeError> {
        let response = self.trainer_rpc(
            worker_id,
            TrainerWorkerRpcMethod::HealthCheck,
            serde_json::json!({}),
            timeout,
        )?;
        let health: TrainerWorkerHealth =
            serde_json::from_value(response.payload.ok_or_else(|| {
                WorkerRuntimeError::InvalidState(
                    "trainer health response payload is missing".to_string(),
                )
            })?)
            .map_err(WorkerRuntimeError::from)?;
        let managed = self
            .workers
            .get(worker_id)
            .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.to_string()))?;
        validate_trainer_health(managed, &health)?;
        Ok(health)
    }

    pub fn shutdown_trainer_worker(
        &self,
        worker_id: &str,
        timeout: Duration,
    ) -> Result<(), WorkerRuntimeError> {
        self.trainer_rpc(
            worker_id,
            TrainerWorkerRpcMethod::Shutdown,
            serde_json::json!({}),
            timeout,
        )?;
        Ok(())
    }

    pub fn read_logs(
        &self,
        worker_id: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<WorkerLogChunk, WorkerRuntimeError> {
        let managed = self
            .workers
            .get(worker_id)
            .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.to_string()))?;
        let mut file = OpenOptions::new()
            .read(true)
            .open(&managed.record.log_path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buffer = vec![0_u8; max_bytes];
        let read = file.read(&mut buffer)?;
        buffer.truncate(read);
        Ok(WorkerLogChunk {
            worker_id: worker_id.to_string(),
            next_offset: offset + read as u64,
            chunk: String::from_utf8_lossy(&buffer).to_string(),
        })
    }

    fn spawn_worker(
        &self,
        spec: &WorkerProcessSpec,
        status: WorkerProcessStatus,
        restart_epoch: u64,
        restart_count: u32,
    ) -> Result<(Child, WorkerProcessRecord), WorkerRuntimeError> {
        self.home
            .ensure_worker_dirs(&self.node.node_id, &spec.worker_id)?;
        let log_path = self
            .home
            .worker_log_path(&self.node.node_id, &spec.worker_id);
        let log_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let stderr_file = log_file.try_clone()?;

        let mut command = Command::new(&spec.command[0]);
        command.args(&spec.command[1..]);
        if let Some(cwd) = &spec.cwd {
            command.current_dir(cwd);
        }
        command.envs(spec.env.iter().cloned());
        if spec.trainer_launch.is_some() {
            command.env("ZIPML_HOME", self.home.root());
            command.env("ZIPML_NODE_ID", &self.node.node_id);
            command.env("ZIPML_INSTALL_ID", &self.node.install_id);
            command.env("ZIPML_RUNTIME_GENERATION", &self.runtime_generation);
            command.env("ZIPML_RUNTIME_VERSION", env!("CARGO_PKG_VERSION"));
            command.env("ZIPML_WORKER_ID", &spec.worker_id);
            command.env(
                "ZIPML_WORKER_CONTROL_DIR",
                self.home
                    .worker_control_dir(&self.node.node_id, &spec.worker_id),
            );
            command.env(
                "ZIPML_WORKER_REQUESTS_DIR",
                self.home
                    .worker_requests_dir(&self.node.node_id, &spec.worker_id),
            );
            command.env(
                "ZIPML_WORKER_RESPONSES_DIR",
                self.home
                    .worker_responses_dir(&self.node.node_id, &spec.worker_id),
            );
            command.env(
                "ZIPML_WORKER_HEARTBEAT_PATH",
                self.home
                    .worker_heartbeat_path(&self.node.node_id, &spec.worker_id),
            );
            command.env(
                "ZIPML_WORKER_HEALTH_PATH",
                self.home
                    .worker_health_path(&self.node.node_id, &spec.worker_id),
            );
            command.env(
                "ZIPML_WORKER_METRICS_PATH",
                self.home
                    .worker_metrics_path(&self.node.node_id, &spec.worker_id),
            );
            command.env(
                "ZIPML_WORKER_TERMINAL_STATE_PATH",
                self.home
                    .worker_terminal_state_path(&self.node.node_id, &spec.worker_id),
            );
            command.env(
                "ZIPML_WORKER_CHECKPOINTS_DIR",
                self.home
                    .worker_checkpoints_dir(&self.node.node_id, &spec.worker_id),
            );
        }
        command.stdin(Stdio::null());
        command.stdout(Stdio::from(log_file));
        command.stderr(Stdio::from(stderr_file));

        let child = command.spawn()?;
        let state_path = self
            .home
            .worker_state_path(&self.node.node_id, &spec.worker_id);
        let record = WorkerProcessRecord {
            worker_id: spec.worker_id.clone(),
            node_id: self.node.node_id.clone(),
            network_id: spec.network_id.clone(),
            device_id: spec.device_id.clone(),
            runtime_generation: self.runtime_generation.clone(),
            runtime_version: env!("CARGO_PKG_VERSION").to_string(),
            trainer_protocol: spec.trainer_launch.as_ref().map(|launch| launch.protocol),
            role: spec.role,
            workload_kind: spec.workload_kind,
            status,
            pid: Some(child.id()),
            restart_epoch,
            restart_count,
            capacity_units: spec.capacity_units,
            last_started_at: Some(now_rfc3339()?),
            last_exit_at: None,
            last_heartbeat_at: None,
            last_error: None,
            log_path,
            state_path,
        };
        Ok((child, record))
    }

    fn prepare_worker_control_plane(&self, worker_id: &str) -> Result<(), WorkerRuntimeError> {
        for dir in [
            self.home.worker_requests_dir(&self.node.node_id, worker_id),
            self.home
                .worker_responses_dir(&self.node.node_id, worker_id),
            self.home
                .worker_checkpoints_dir(&self.node.node_id, worker_id),
        ] {
            fs::create_dir_all(&dir)?;
            for entry in fs::read_dir(&dir)? {
                let path = entry?.path();
                if path.is_file() {
                    fs::remove_file(path)?;
                }
            }
        }

        for path in [
            self.home
                .worker_heartbeat_path(&self.node.node_id, worker_id),
            self.home.worker_health_path(&self.node.node_id, worker_id),
            self.home.worker_metrics_path(&self.node.node_id, worker_id),
            self.home
                .worker_terminal_state_path(&self.node.node_id, worker_id),
        ] {
            if path.exists() {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    fn recover_persisted_workers(&mut self) -> Result<(), WorkerRuntimeError> {
        let workers_dir = self.home.workers_dir(&self.node.node_id);
        if !workers_dir.exists() {
            return Ok(());
        }

        let now = now_rfc3339()?;
        for entry in fs::read_dir(workers_dir)? {
            let path = entry?.path();
            if !path.is_dir() {
                continue;
            }
            let spec_path = path.join("spec.json");
            let state_path = path.join("state.json");
            if !spec_path.exists() || !state_path.exists() {
                continue;
            }

            let spec: WorkerProcessSpec = self.home.read_json(&spec_path)?;
            let mut record: WorkerProcessRecord = self.home.read_json(&state_path)?;
            record.runtime_generation = self.runtime_generation.clone();
            record.runtime_version = env!("CARGO_PKG_VERSION").to_string();
            record.trainer_protocol = spec.trainer_launch.as_ref().map(|launch| launch.protocol);
            if !matches!(
                record.status,
                WorkerProcessStatus::Exited | WorkerProcessStatus::Failed
            ) {
                record.status = WorkerProcessStatus::Failed;
                record.pid = None;
                record.last_exit_at = Some(now.clone());
                record.last_error = Some("runtime_host_restarted".to_string());
                self.home.write_json(&state_path, &record)?;
                self.prepare_worker_control_plane(&spec.worker_id)?;
            }

            self.workers.insert(
                spec.worker_id.clone(),
                ManagedWorker {
                    spec,
                    record,
                    child: None,
                },
            );
        }

        Ok(())
    }

    fn trainer_rpc(
        &self,
        worker_id: &str,
        method: TrainerWorkerRpcMethod,
        payload: serde_json::Value,
        timeout: Duration,
    ) -> Result<TrainerWorkerRpcResponse, WorkerRuntimeError> {
        let managed = self
            .workers
            .get(worker_id)
            .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.to_string()))?;
        if managed.child.is_none() {
            return Err(WorkerRuntimeError::InvalidState(format!(
                "worker {worker_id} is not live in the current runtime generation"
            )));
        }
        if managed.spec.trainer_launch.is_none() {
            return Err(WorkerRuntimeError::InvalidSpec(format!(
                "worker {worker_id} is not a trainer worker"
            )));
        }

        let request_id = next_request_id(worker_id);
        let request = TrainerWorkerRpcRequest {
            request_id: request_id.clone(),
            protocol: managed
                .record
                .trainer_protocol
                .unwrap_or(shared::TrainerWorkerProtocol::ZipmlTrainerWorkerV1),
            runtime_generation: managed.record.runtime_generation.clone(),
            session_id: None,
            method,
            payload,
        };
        let request_path = self
            .home
            .worker_requests_dir(&self.node.node_id, worker_id)
            .join(format!("{request_id}.json"));
        let response_path = self
            .home
            .worker_responses_dir(&self.node.node_id, worker_id)
            .join(format!("{request_id}.json"));
        if response_path.exists() {
            fs::remove_file(&response_path)?;
        }
        self.home.write_json(&request_path, &request)?;

        let deadline = std::time::Instant::now() + timeout;
        loop {
            if response_path.exists() {
                let response: TrainerWorkerRpcResponse = self.home.read_json(&response_path)?;
                validate_rpc_response(managed, &response)?;
                cleanup_rpc_transport_files(&request_path, &response_path)?;
                return Ok(response);
            }
            if std::time::Instant::now() >= deadline {
                cleanup_rpc_transport_files(&request_path, &response_path)?;
                return Err(WorkerRuntimeError::InvalidState(format!(
                    "trainer rpc timed out for worker {worker_id}"
                )));
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

fn cleanup_rpc_transport_files(
    request_path: &std::path::Path,
    response_path: &std::path::Path,
) -> Result<(), WorkerRuntimeError> {
    remove_file_if_exists(request_path)?;
    remove_file_if_exists(response_path)?;
    Ok(())
}

fn remove_file_if_exists(path: &std::path::Path) -> Result<(), WorkerRuntimeError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(WorkerRuntimeError::Io(error)),
    }
}

pub fn read_trainer_terminal_state(
    home: &RuntimeHome,
    node_id: &str,
    worker_id: &str,
) -> Result<Option<TrainerWorkerTerminalState>, WorkerRuntimeError> {
    let path = home.worker_terminal_state_path(node_id, worker_id);
    if !path.exists() {
        return Ok(None);
    }
    home.read_json(&path).map(Some)
}

fn validate_worker_process_spec(spec: &WorkerProcessSpec) -> Result<(), WorkerRuntimeError> {
    if spec.worker_id.is_empty()
        || spec.network_id.is_empty()
        || spec.device_id.is_empty()
        || spec.command.is_empty()
    {
        return Err(WorkerRuntimeError::InvalidSpec(
            "worker_id, network_id, device_id, and command are required".to_string(),
        ));
    }
    if spec.heartbeat_ttl_ms == 0 || spec.capacity_units == 0 {
        return Err(WorkerRuntimeError::InvalidSpec(
            "heartbeat_ttl_ms and capacity_units must be positive".to_string(),
        ));
    }
    if let Some(launch) = &spec.trainer_launch {
        launch.validate().map_err(WorkerRuntimeError::InvalidSpec)?;
    }
    Ok(())
}

impl Drop for WorkerSupervisor {
    fn drop(&mut self) {
        for managed in self.workers.values_mut() {
            if let Some(child) = managed.child.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn validate_rpc_response(
    managed: &ManagedWorker,
    response: &TrainerWorkerRpcResponse,
) -> Result<(), WorkerRuntimeError> {
    let expected_protocol = managed
        .record
        .trainer_protocol
        .unwrap_or(shared::TrainerWorkerProtocol::ZipmlTrainerWorkerV1);
    if response.protocol != expected_protocol {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer rpc protocol mismatch for worker {}: expected {:?}, got {:?}",
            managed.spec.worker_id, expected_protocol, response.protocol
        )));
    }
    if response.runtime_generation != managed.record.runtime_generation {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer rpc runtime generation mismatch for worker {}: expected {}, got {}",
            managed.spec.worker_id, managed.record.runtime_generation, response.runtime_generation
        )));
    }
    Ok(())
}

fn validate_trainer_health(
    managed: &ManagedWorker,
    health: &TrainerWorkerHealth,
) -> Result<(), WorkerRuntimeError> {
    let Some(launch) = managed.spec.trainer_launch.as_ref() else {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "worker {} is not a trainer worker",
            managed.spec.worker_id
        )));
    };
    let expected_protocol = managed
        .record
        .trainer_protocol
        .unwrap_or(TrainerWorkerProtocol::ZipmlTrainerWorkerV1);
    if health.worker_id != managed.spec.worker_id {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health worker_id mismatch for worker {}: got {}",
            managed.spec.worker_id, health.worker_id
        )));
    }
    if health.backend != ExternalTrainerBackend::PytorchWorker {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health backend mismatch for worker {}: got {:?}",
            managed.spec.worker_id, health.backend
        )));
    }
    if health.framework != TrainerWorkerFramework::Pytorch {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health framework mismatch for worker {}: got {:?}",
            managed.spec.worker_id, health.framework
        )));
    }
    if health.runtime_manager != PythonRuntimeManager::Uv {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health runtime manager mismatch for worker {}: got {:?}",
            managed.spec.worker_id, health.runtime_manager
        )));
    }
    if health.protocol != expected_protocol {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health protocol mismatch for worker {}: expected {:?}, got {:?}",
            managed.spec.worker_id, expected_protocol, health.protocol
        )));
    }
    if health.runtime_generation != managed.record.runtime_generation {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health runtime generation mismatch for worker {}: expected {}, got {}",
            managed.spec.worker_id, managed.record.runtime_generation, health.runtime_generation
        )));
    }
    if health.runtime_family != launch.runtime_family {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health runtime family mismatch for worker {}: expected {:?}, got {:?}",
            managed.spec.worker_id, launch.runtime_family, health.runtime_family
        )));
    }
    if health.capabilities.process_model != TrainerWorkerProcessModel::SeparateSupervisedProcess {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health process model mismatch for worker {}: got {:?}",
            managed.spec.worker_id, health.capabilities.process_model
        )));
    }
    if !health
        .capabilities
        .supported_runtime_families
        .contains(&health.runtime_family)
    {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "trainer health capabilities for worker {} do not include runtime family {:?}",
            managed.spec.worker_id, health.runtime_family
        )));
    }
    Ok(())
}

fn missed_heartbeat(
    now: &str,
    heartbeat: Option<&str>,
    ttl_ms: u64,
) -> Result<bool, WorkerRuntimeError> {
    let Some(heartbeat) = heartbeat else {
        return Ok(false);
    };
    let now = OffsetDateTime::parse(now, &Rfc3339)
        .map_err(|error| WorkerRuntimeError::InvalidState(error.to_string()))?;
    let heartbeat = OffsetDateTime::parse(heartbeat, &Rfc3339)
        .map_err(|error| WorkerRuntimeError::InvalidState(error.to_string()))?;
    Ok((now - heartbeat).whole_milliseconds() > i128::from(ttl_ms))
}

fn refresh_heartbeat_from_disk(
    home: &RuntimeHome,
    node_id: &str,
    managed: &mut ManagedWorker,
) -> Result<(), WorkerRuntimeError> {
    if managed.spec.trainer_launch.is_none() {
        return Ok(());
    }
    let path = home.worker_heartbeat_path(node_id, &managed.spec.worker_id);
    if !path.exists() {
        return Ok(());
    }
    let heartbeat: WorkerHeartbeat = home.read_json(&path)?;
    if heartbeat.runtime_generation != managed.record.runtime_generation {
        return Err(WorkerRuntimeError::InvalidState(format!(
            "stale heartbeat runtime generation for worker {}: expected {}, got {}",
            managed.spec.worker_id, managed.record.runtime_generation, heartbeat.runtime_generation
        )));
    }
    if managed.record.last_heartbeat_at.as_deref() != Some(heartbeat.observed_at.as_str()) {
        managed.record.last_heartbeat_at = Some(heartbeat.observed_at);
        managed.record.status = WorkerProcessStatus::Running;
        managed.record.last_error = None;
    }
    Ok(())
}

fn next_request_id(worker_id: &str) -> String {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or(0);
    format!("{worker_id}-{nonce}")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::thread;
    use std::time::Duration;

    use shared::{
        DrainCoordinatorConfig, DrainDirectiveKind, ExternalTrainerBackend, PlacementRequest,
        PlacementWorkerState, PythonRuntimeManager, RestartPolicy, RoleKind, SampleEnvelope,
        SampleTransportConfig, TrainerWorkerFramework, TrainerWorkerLaunchSpec,
        TrainerWorkerProtocol, TrainerWorkerRpcMethod, WorkloadKind,
    };
    use tempfile::TempDir;

    use super::*;
    use crate::{place_assignment, LearnerDrainCoordinator, SampleTransport};

    #[test]
    fn runtime_home_persists_node_identity_and_layout() {
        let tempdir = TempDir::new().expect("tempdir");
        let home = RuntimeHome::new(tempdir.path());

        let manifest = home
            .load_or_create_manifest()
            .expect("manifest should be created");
        let first = home
            .load_or_create_node_identity()
            .expect("identity should be created");
        let second = home
            .load_or_create_node_identity()
            .expect("identity should be reloaded");

        assert_eq!(first, second);
        assert_eq!(first.install_id, manifest.install_id);
        assert_eq!(first.runtime_home, tempdir.path());
        assert_eq!(manifest.runtime_home, tempdir.path());
        assert!(home.root().join("node.json").exists());
        assert!(home.root().join("runtime-home.json").exists());
        assert!(home.root().join("nodes").exists());
        assert!(home.root().join("logs").exists());
    }

    #[test]
    fn placement_prefers_loaded_preferred_worker() {
        let request = PlacementRequest {
            assignment_id: "assign-1".to_string(),
            role: RoleKind::Learner,
            workload_kind: WorkloadKind::RlLearn,
            required_capacity_units: 4,
            preferred_worker_id: Some("worker-b".to_string()),
            required_device_id: None,
            model_version_id: Some("model-v2".to_string()),
        };
        let decision = place_assignment(
            &request,
            &[
                PlacementWorkerState {
                    worker_id: "worker-a".to_string(),
                    device_id: "device-a".to_string(),
                    online: true,
                    capacity_units: 8,
                    active_capacity_units: 1,
                    inflight_samples: 4,
                    supported_roles: vec![RoleKind::Learner],
                    loaded_model_version_ids: vec!["model-v1".to_string()],
                },
                PlacementWorkerState {
                    worker_id: "worker-b".to_string(),
                    device_id: "device-b".to_string(),
                    online: true,
                    capacity_units: 8,
                    active_capacity_units: 2,
                    inflight_samples: 1,
                    supported_roles: vec![RoleKind::Learner],
                    loaded_model_version_ids: vec!["model-v2".to_string()],
                },
            ],
        )
        .expect("placement should succeed");

        assert_eq!(decision.selected_worker_id.as_deref(), Some("worker-b"));
    }

    #[test]
    fn sample_transport_and_drain_coordinator_apply_backpressure() {
        let mut transport = SampleTransport::new(SampleTransportConfig {
            max_queue_items: 2,
            max_queue_bytes: 64,
            max_inflight_items: 1,
            max_payload_bytes: 32,
        })
        .expect("transport");
        transport
            .enqueue(SampleEnvelope {
                sample_id: "sample-1".to_string(),
                session_id: "session-1".to_string(),
                payload_bytes: 16,
            })
            .expect("enqueue first sample");
        transport
            .enqueue(SampleEnvelope {
                sample_id: "sample-2".to_string(),
                session_id: "session-1".to_string(),
                payload_bytes: 16,
            })
            .expect("enqueue second sample");
        assert!(transport
            .enqueue(SampleEnvelope {
                sample_id: "sample-3".to_string(),
                session_id: "session-1".to_string(),
                payload_bytes: 16,
            })
            .is_err());

        let batch = transport.dequeue_batch(1);
        assert_eq!(batch.len(), 1);

        let mut coordinator = LearnerDrainCoordinator::new(DrainCoordinatorConfig {
            pause_backpressure_ratio: 0.5,
            resume_backpressure_ratio: 0.1,
            max_inflight_items: 1,
        });
        let directive = coordinator.evaluate(
            &transport.status(),
            &["worker-a".to_string(), "worker-b".to_string()],
        );
        assert_eq!(directive.kind, DrainDirectiveKind::PauseIngress);

        transport.acknowledge(1);
        let _ = transport.dequeue_batch(1);
        transport.acknowledge(1);
        let directive = coordinator.evaluate(&transport.status(), &["worker-a".to_string()]);
        assert_eq!(directive.kind, DrainDirectiveKind::Continue);
    }

    #[test]
    fn supervisor_restarts_workers_after_exit_and_streams_logs() {
        let tempdir = TempDir::new().expect("tempdir");
        let mut supervisor = WorkerSupervisor::new(RuntimeHome::new(tempdir.path()))
            .expect("supervisor should build");
        let record = supervisor
            .launch(WorkerProcessSpec {
                worker_id: "worker-a".to_string(),
                network_id: "net-1".to_string(),
                device_id: "device-a".to_string(),
                role: RoleKind::Actor,
                workload_kind: WorkloadKind::RlRollout,
                command: vec![
                    "/bin/sh".to_string(),
                    "-c".to_string(),
                    "echo worker-started".to_string(),
                ],
                env: Vec::new(),
                cwd: None,
                trainer_launch: None,
                heartbeat_ttl_ms: 50,
                restart_policy: RestartPolicy {
                    max_restarts: 1,
                    restart_backoff_ms: 0,
                    restart_on_clean_exit: true,
                },
                capacity_units: 2,
            })
            .expect("worker should launch");
        assert_eq!(record.status, WorkerProcessStatus::Starting);

        let mut restarted = false;
        for _ in 0..10 {
            thread::sleep(Duration::from_millis(10));
            let now = now_rfc3339().expect("timestamp");
            let updated = supervisor
                .reconcile(&now)
                .expect("reconcile should succeed");
            if updated.iter().any(|item| item.restart_count >= 1) {
                restarted = true;
                break;
            }
        }
        assert!(restarted, "worker should restart after clean exit");

        let logs = supervisor
            .read_logs("worker-a", 0, 256)
            .expect("logs should be readable");
        assert!(logs.chunk.contains("worker-started"));
    }

    #[test]
    fn supervisor_restarts_after_heartbeat_timeout() {
        let tempdir = TempDir::new().expect("tempdir");
        let mut supervisor = WorkerSupervisor::new(RuntimeHome::new(tempdir.path()))
            .expect("supervisor should build");
        supervisor
            .launch(WorkerProcessSpec {
                worker_id: "worker-timeout".to_string(),
                network_id: "net-1".to_string(),
                device_id: "device-timeout".to_string(),
                role: RoleKind::Learner,
                workload_kind: WorkloadKind::RlLearn,
                command: vec![
                    "/bin/sh".to_string(),
                    "-c".to_string(),
                    "sleep 1".to_string(),
                ],
                env: Vec::new(),
                cwd: None,
                trainer_launch: None,
                heartbeat_ttl_ms: 10,
                restart_policy: RestartPolicy {
                    max_restarts: 1,
                    restart_backoff_ms: 0,
                    restart_on_clean_exit: false,
                },
                capacity_units: 2,
            })
            .expect("worker should launch");
        supervisor
            .record_heartbeat(
                "worker-timeout",
                WorkerHeartbeat {
                    observed_at: "2026-07-01T00:00:00Z".to_string(),
                    runtime_generation: supervisor.runtime_generation().to_string(),
                    queue_depth: 0,
                    inflight_samples: 0,
                    drained: false,
                },
            )
            .expect("heartbeat should persist");

        let updated = supervisor
            .reconcile("2026-07-01T00:00:01Z")
            .expect("reconcile should restart timed out worker");

        assert!(updated
            .iter()
            .any(|item| { item.worker_id == "worker-timeout" && item.restart_count == 1 }));
        let record = supervisor
            .worker_record("worker-timeout")
            .expect("worker record");
        assert_eq!(record.status, WorkerProcessStatus::Restarting);
    }

    #[test]
    fn supervisor_recovers_persisted_live_worker_as_failed_after_runtime_restart() {
        let tempdir = TempDir::new().expect("tempdir");
        let home = RuntimeHome::new(tempdir.path());
        let stale_generation = {
            let mut supervisor = WorkerSupervisor::new(home.clone()).expect("supervisor");
            let record = supervisor
                .launch(WorkerProcessSpec {
                    worker_id: "worker-recover".to_string(),
                    network_id: "net-1".to_string(),
                    device_id: "device-1".to_string(),
                    role: RoleKind::Learner,
                    workload_kind: WorkloadKind::AdapterSft,
                    command: vec![
                        "/bin/sh".to_string(),
                        "-c".to_string(),
                        "sleep 1".to_string(),
                    ],
                    env: Vec::new(),
                    cwd: None,
                    trainer_launch: None,
                    heartbeat_ttl_ms: 1_000,
                    restart_policy: RestartPolicy::default(),
                    capacity_units: 2,
                })
                .expect("launch");
            record.runtime_generation
        };

        let recovered = WorkerSupervisor::new(home).expect("recovered supervisor");
        let record = recovered
            .worker_record("worker-recover")
            .expect("recovered record");
        assert_eq!(record.status, WorkerProcessStatus::Failed);
        assert_eq!(record.last_error.as_deref(), Some("runtime_host_restarted"));
        assert_ne!(record.runtime_generation, stale_generation);
        assert!(record.pid.is_none());
    }

    #[test]
    fn supervisor_launches_internal_pytorch_worker_and_serves_health_rpc() {
        let tempdir = TempDir::new().expect("tempdir");
        let mut supervisor = WorkerSupervisor::new(RuntimeHome::new(tempdir.path()))
            .expect("supervisor should build");
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let python_root = workspace_root.join("python");
        let launch = TrainerWorkerLaunchSpec {
            backend: ExternalTrainerBackend::PytorchWorker,
            runtime_family: shared::RuntimeFamily::Sft,
            framework: TrainerWorkerFramework::Pytorch,
            runtime_manager: PythonRuntimeManager::Uv,
            protocol: TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            project_root: workspace_root.clone(),
            module: "torch_worker".to_string(),
            args: vec!["--poll-interval-ms".to_string(), "20".to_string()],
            env: vec![("PYTHONPATH".to_string(), python_root.display().to_string())],
            frozen_lockfile: false,
        };
        let mut env = launch.required_env();
        env.extend(launch.env.clone());
        supervisor
            .launch(WorkerProcessSpec {
                worker_id: "worker-pytorch".to_string(),
                network_id: "net-1".to_string(),
                device_id: "device-pytorch".to_string(),
                role: RoleKind::Learner,
                workload_kind: WorkloadKind::Sft,
                command: vec![
                    "python3".to_string(),
                    "-m".to_string(),
                    "torch_worker".to_string(),
                    "--poll-interval-ms".to_string(),
                    "20".to_string(),
                ],
                env,
                cwd: Some(workspace_root),
                trainer_launch: Some(launch),
                heartbeat_ttl_ms: 1_000,
                restart_policy: RestartPolicy {
                    max_restarts: 0,
                    restart_backoff_ms: 0,
                    restart_on_clean_exit: false,
                },
                capacity_units: 2,
            })
            .expect("worker should launch");

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let health = loop {
            match supervisor.trainer_health("worker-pytorch", Duration::from_millis(500)) {
                Ok(health) => break health,
                Err(_) if std::time::Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(50))
                }
                Err(error) => panic!("trainer health failed: {error}"),
            }
        };
        assert_eq!(health.backend, ExternalTrainerBackend::PytorchWorker);
        assert!(matches!(
            health.status.as_str(),
            "ready" | "degraded_missing_torch"
        ));
        assert_eq!(
            health.capabilities.process_model,
            TrainerWorkerProcessModel::SeparateSupervisedProcess
        );
        assert!(health
            .capabilities
            .supported_runtime_families
            .contains(&shared::RuntimeFamily::Sft));
        assert!(health
            .capabilities
            .supported_worker_kinds
            .contains(&shared::TrainerWorkerKind::Sft));
        assert!(fs::read_dir(
            supervisor
                .home
                .worker_requests_dir(&supervisor.node.node_id, "worker-pytorch")
        )
        .expect("requests dir after health rpc")
        .next()
        .is_none());
        assert!(fs::read_dir(
            supervisor
                .home
                .worker_responses_dir(&supervisor.node.node_id, "worker-pytorch")
        )
        .expect("responses dir after health rpc")
        .next()
        .is_none());

        supervisor
            .trainer_rpc(
                "worker-pytorch",
                TrainerWorkerRpcMethod::Shutdown,
                serde_json::json!({}),
                Duration::from_secs(1),
            )
            .expect("shutdown request should succeed");
    }
}
