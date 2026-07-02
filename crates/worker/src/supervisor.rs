use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

use serde::{Deserialize, Serialize};
use shared::{RoleKind, WorkloadKind};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::home::now_rfc3339;
use crate::{NodeIdentity, RuntimeHome, WorkerRuntimeError};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RestartPolicy {
    pub max_restarts: u32,
    pub restart_backoff_ms: u64,
    pub restart_on_clean_exit: bool,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            max_restarts: 3,
            restart_backoff_ms: 500,
            restart_on_clean_exit: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerProcessSpec {
    pub worker_id: String,
    pub network_id: String,
    pub device_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
    pub command: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    pub heartbeat_ttl_ms: u64,
    #[serde(default)]
    pub restart_policy: RestartPolicy,
    pub capacity_units: u32,
}

impl WorkerProcessSpec {
    fn validate(&self) -> Result<(), WorkerRuntimeError> {
        if self.worker_id.is_empty()
            || self.network_id.is_empty()
            || self.device_id.is_empty()
            || self.command.is_empty()
        {
            return Err(WorkerRuntimeError::InvalidSpec(
                "worker_id, network_id, device_id, and command are required".to_string(),
            ));
        }
        if self.heartbeat_ttl_ms == 0 || self.capacity_units == 0 {
            return Err(WorkerRuntimeError::InvalidSpec(
                "heartbeat_ttl_ms and capacity_units must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerProcessStatus {
    Starting,
    Running,
    Restarting,
    Exited,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerHeartbeat {
    pub observed_at: String,
    pub queue_depth: u32,
    pub inflight_samples: u32,
    pub drained: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerProcessRecord {
    pub worker_id: String,
    pub node_id: String,
    pub network_id: String,
    pub device_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
    pub status: WorkerProcessStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub restart_epoch: u64,
    pub restart_count: u32,
    pub capacity_units: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_exit_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub log_path: PathBuf,
    pub state_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerLogChunk {
    pub worker_id: String,
    pub next_offset: u64,
    pub chunk: String,
}

pub struct WorkerSupervisor {
    home: RuntimeHome,
    node: NodeIdentity,
    workers: BTreeMap<String, ManagedWorker>,
}

struct ManagedWorker {
    spec: WorkerProcessSpec,
    record: WorkerProcessRecord,
    child: Child,
}

impl WorkerSupervisor {
    pub fn new(home: RuntimeHome) -> Result<Self, WorkerRuntimeError> {
        let node = home.load_or_create_node_identity()?;
        Ok(Self {
            home,
            node,
            workers: BTreeMap::new(),
        })
    }

    pub fn node_identity(&self) -> &NodeIdentity {
        &self.node
    }

    pub fn launch(
        &mut self,
        spec: WorkerProcessSpec,
    ) -> Result<WorkerProcessRecord, WorkerRuntimeError> {
        spec.validate()?;
        self.home
            .ensure_worker_dirs(&self.node.node_id, &spec.worker_id)?;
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
                child,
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
            {
                let managed = self
                    .workers
                    .get_mut(&worker_id)
                    .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.clone()))?;

                if let Some(status) = managed.child.try_wait()? {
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
                } else if missed_heartbeat(
                    now,
                    managed.record.last_heartbeat_at.as_deref(),
                    managed.spec.heartbeat_ttl_ms,
                )? {
                    managed.child.kill()?;
                    let _ = managed.child.wait();
                    managed.record.status = WorkerProcessStatus::Restarting;
                    managed.record.last_error = Some("heartbeat_timeout".to_string());
                    managed.record.restart_count += 1;
                    managed.record.restart_epoch += 1;
                    restart = Some((
                        managed.spec.clone(),
                        managed.record.restart_epoch,
                        managed.record.restart_count,
                    ));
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
                managed.child = child;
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
        command.envs(&spec.env);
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
}

impl Drop for WorkerSupervisor {
    fn drop(&mut self) {
        for managed in self.workers.values_mut() {
            let _ = managed.child.kill();
            let _ = managed.child.wait();
        }
    }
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

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::Duration;

    use tempfile::TempDir;

    use super::*;
    use crate::{
        place_assignment, DrainCoordinatorConfig, LearnerDrainCoordinator, PlacementRequest,
        PlacementWorkerState, SampleEnvelope, SampleTransport, SampleTransportConfig,
    };

    #[test]
    fn runtime_home_persists_node_identity_and_layout() {
        let tempdir = TempDir::new().expect("tempdir");
        let home = RuntimeHome::new(tempdir.path());

        let first = home
            .load_or_create_node_identity()
            .expect("identity should be created");
        let second = home
            .load_or_create_node_identity()
            .expect("identity should be reloaded");

        assert_eq!(first, second);
        assert!(home.root().join("node.json").exists());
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
        assert_eq!(directive.kind, crate::DrainDirectiveKind::PauseIngress);

        transport.acknowledge(1);
        let _ = transport.dequeue_batch(1);
        transport.acknowledge(1);
        let directive = coordinator.evaluate(&transport.status(), &["worker-a".to_string()]);
        assert_eq!(directive.kind, crate::DrainDirectiveKind::Continue);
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
                env: BTreeMap::new(),
                cwd: None,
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

        thread::sleep(Duration::from_millis(25));
        let now = now_rfc3339().expect("timestamp");
        let updated = supervisor
            .reconcile(&now)
            .expect("reconcile should succeed");
        assert!(updated.iter().any(|item| item.restart_count >= 1));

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
                env: BTreeMap::new(),
                cwd: None,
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
}
