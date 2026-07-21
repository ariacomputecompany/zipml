use shared::{
    DrainCoordinatorConfig, NodeIdentity, SampleEnvelope, SampleTransportConfig,
    TrainerWorkerHealth, TrainerWorkerTerminalState, WorkerHeartbeat, WorkerLogStatusResponse,
    WorkerProcessRecord, WorkerProcessSpec, WorkerRuntimeStatusResponse,
};

use crate::{
    now_rfc3339, replace_env_value, LearnerDrainCoordinator, RuntimeHome, SampleTransport,
    TrainingAssignmentLaunchOutcome, TrainingAssignmentLaunchPlan, TrainingAssignmentLaunchRequest,
    WorkerRuntimeError, WorkerSupervisor,
};

pub struct WorkerRuntimeHost {
    network_id: String,
    home: RuntimeHome,
    supervisor: WorkerSupervisor,
    transport: SampleTransport,
    drain: LearnerDrainCoordinator,
}

impl WorkerRuntimeHost {
    pub fn new(
        network_id: impl Into<String>,
        home: RuntimeHome,
        transport_config: SampleTransportConfig,
        drain_config: DrainCoordinatorConfig,
    ) -> Result<Self, WorkerRuntimeError> {
        let supervisor = WorkerSupervisor::new(home.clone())?;
        let transport = SampleTransport::new(transport_config)?;
        let drain = LearnerDrainCoordinator::new(drain_config);
        let mut host = Self {
            network_id: network_id.into(),
            home,
            supervisor,
            transport,
            drain,
        };
        host.persist_status()?;
        Ok(host)
    }

    pub fn launch_worker(
        &mut self,
        spec: WorkerProcessSpec,
    ) -> Result<WorkerProcessRecord, WorkerRuntimeError> {
        let record = self.supervisor.launch(spec)?;
        self.persist_status()?;
        Ok(record)
    }

    pub fn node_identity(&self) -> &NodeIdentity {
        self.supervisor.node_identity()
    }

    pub fn runtime_generation(&self) -> &str {
        self.supervisor.runtime_generation()
    }

    pub fn home(&self) -> &RuntimeHome {
        &self.home
    }

    pub fn record_heartbeat(
        &mut self,
        worker_id: &str,
        heartbeat: WorkerHeartbeat,
    ) -> Result<(), WorkerRuntimeError> {
        self.supervisor.record_heartbeat(worker_id, heartbeat)?;
        self.persist_status()?;
        Ok(())
    }

    pub fn enqueue_sample(&mut self, sample: SampleEnvelope) -> Result<(), WorkerRuntimeError> {
        self.transport.enqueue(sample)?;
        self.persist_status()?;
        Ok(())
    }

    pub fn dispatch_samples(
        &mut self,
        max_items: usize,
    ) -> Result<Vec<SampleEnvelope>, WorkerRuntimeError> {
        let batch = self.transport.dequeue_batch(max_items);
        self.persist_status()?;
        Ok(batch)
    }

    pub fn acknowledge_samples(&mut self, count: usize) -> Result<(), WorkerRuntimeError> {
        self.transport.acknowledge(count);
        self.persist_status()?;
        Ok(())
    }

    pub fn reconcile(&mut self, now: &str) -> Result<Vec<WorkerProcessRecord>, WorkerRuntimeError> {
        let records = self.supervisor.reconcile(now)?;
        self.persist_status()?;
        Ok(records)
    }

    pub fn status(&mut self) -> Result<WorkerRuntimeStatusResponse, WorkerRuntimeError> {
        let active_worker_ids = self
            .supervisor
            .worker_records()
            .iter()
            .filter(|worker| worker.network_id == self.network_id)
            .filter(|worker| {
                !matches!(
                    worker.status,
                    shared::WorkerProcessStatus::Exited | shared::WorkerProcessStatus::Failed
                )
            })
            .map(|worker| worker.worker_id.clone())
            .collect::<Vec<_>>();
        let transport = self.transport.status();
        let learner_drain = self.drain.evaluate(&transport, &active_worker_ids);
        Ok(WorkerRuntimeStatusResponse {
            success: true,
            network_id: self.network_id.clone(),
            node: self.supervisor.node_identity().clone(),
            workers: self
                .supervisor
                .worker_records()
                .into_iter()
                .filter(|worker| worker.network_id == self.network_id)
                .collect(),
            transport,
            learner_drain,
            observed_at: now_rfc3339()?,
        })
    }

    pub fn persist_status(&mut self) -> Result<WorkerRuntimeStatusResponse, WorkerRuntimeError> {
        let status = self.status()?;
        self.home
            .ensure_network_dirs(&status.node.node_id, &self.network_id)?;
        let path = self
            .home
            .worker_runtime_status_path(&status.node.node_id, &self.network_id);
        self.home.write_json(&path, &status)?;
        Ok(status)
    }

    pub fn worker_logs(
        &self,
        worker_id: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<WorkerLogStatusResponse, WorkerRuntimeError> {
        let worker = self
            .supervisor
            .worker_record(worker_id)
            .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.to_string()))?
            .clone();
        let log = self.supervisor.read_logs(worker_id, offset, max_bytes)?;
        Ok(WorkerLogStatusResponse {
            success: true,
            node_id: self.supervisor.node_identity().node_id.clone(),
            worker,
            log,
            observed_at: now_rfc3339()?,
        })
    }

    pub fn trainer_health(
        &self,
        worker_id: &str,
        timeout: std::time::Duration,
    ) -> Result<TrainerWorkerHealth, WorkerRuntimeError> {
        self.supervisor.trainer_health(worker_id, timeout)
    }

    pub fn shutdown_trainer_worker(
        &self,
        worker_id: &str,
        timeout: std::time::Duration,
    ) -> Result<(), WorkerRuntimeError> {
        self.supervisor.shutdown_trainer_worker(worker_id, timeout)
    }

    pub fn worker_record(&self, worker_id: &str) -> Option<&WorkerProcessRecord> {
        self.supervisor.worker_record(worker_id)
    }

    pub fn worker_spec(&self, worker_id: &str) -> Option<&WorkerProcessSpec> {
        self.supervisor.worker_spec(worker_id)
    }

    pub fn trainer_terminal_state(
        &self,
        worker_id: &str,
    ) -> Result<Option<TrainerWorkerTerminalState>, WorkerRuntimeError> {
        crate::read_trainer_terminal_state(
            &self.home,
            &self.supervisor.node_identity().node_id,
            worker_id,
        )
    }

    pub fn start_training_assignment(
        &mut self,
        request: TrainingAssignmentLaunchRequest,
    ) -> Result<TrainingAssignmentLaunchOutcome, WorkerRuntimeError> {
        let plan = request.plan()?;
        let worker_id = match &plan {
            TrainingAssignmentLaunchPlan::InProcessNative { bootstrap } => &bootstrap.worker_id,
            TrainingAssignmentLaunchPlan::ExternalWorker { bootstrap, .. } => &bootstrap.worker_id,
        };
        let node_id = self.supervisor.node_identity().node_id.clone();
        self.home.ensure_worker_dirs(&node_id, worker_id)?;
        let bootstrap_path = self.home.worker_bootstrap_path(&node_id, worker_id);

        match plan {
            TrainingAssignmentLaunchPlan::InProcessNative { bootstrap } => {
                self.home.write_json(&bootstrap_path, &bootstrap)?;
                Ok(TrainingAssignmentLaunchOutcome::InProcessNative { bootstrap_path })
            }
            TrainingAssignmentLaunchPlan::ExternalWorker {
                bootstrap,
                mut spec,
            } => {
                self.home.write_json(&bootstrap_path, &bootstrap)?;
                replace_env_value(
                    &mut spec,
                    "ZIPML_TRAINER_BOOTSTRAP_PATH",
                    bootstrap_path.display().to_string(),
                );
                let record = self.supervisor.launch(*spec)?;
                self.persist_status()?;
                Ok(TrainingAssignmentLaunchOutcome::ExternalWorker {
                    bootstrap_path,
                    record: Box::new(record),
                })
            }
        }
    }
}

pub fn read_persisted_worker_runtime_status(
    home: &RuntimeHome,
    node_id: &str,
    network_id: &str,
) -> Result<WorkerRuntimeStatusResponse, WorkerRuntimeError> {
    home.read_json(&home.worker_runtime_status_path(node_id, network_id))
}

pub fn read_persisted_worker_logs(
    home: &RuntimeHome,
    node_id: &str,
    network_id: &str,
    worker_id: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<WorkerLogStatusResponse, WorkerRuntimeError> {
    let status = read_persisted_worker_runtime_status(home, node_id, network_id)?;
    let worker = status
        .workers
        .into_iter()
        .find(|worker| worker.worker_id == worker_id)
        .ok_or_else(|| WorkerRuntimeError::UnknownWorker(worker_id.to_string()))?;
    let mut next = offset;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .open(&worker.log_path)?;
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    let mut buffer = vec![0_u8; max_bytes];
    let read = file.read(&mut buffer)?;
    buffer.truncate(read);
    next += read as u64;
    let worker_id_string = worker.worker_id.clone();
    Ok(WorkerLogStatusResponse {
        success: true,
        node_id: node_id.to_string(),
        worker,
        log: shared::WorkerLogChunk {
            worker_id: worker_id_string,
            next_offset: next,
            chunk: String::from_utf8_lossy(&buffer).to_string(),
        },
        observed_at: now_rfc3339()?,
    })
}

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::{Duration, Instant};

    use shared::{
        DrainDirectiveKind, ExecutionPlan, ExternalTrainerBackend, RestartPolicy, RoleGroup,
        RoleKind, RuntimeFamily, RuntimeMode, RuntimeOwnershipMode, SampleTransportConfig,
        WorkSegment, WorkSessionLease, WorkerProcessSpec, WorkerProcessStatus, WorkloadKind,
    };
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn runtime_host_persists_status_and_reads_logs_from_home() {
        let tempdir = TempDir::new().expect("tempdir");
        let home = RuntimeHome::new(tempdir.path());
        let mut host = WorkerRuntimeHost::new(
            "net-1",
            home.clone(),
            SampleTransportConfig {
                max_queue_items: 4,
                max_queue_bytes: 1024,
                max_inflight_items: 2,
                max_payload_bytes: 256,
            },
            DrainCoordinatorConfig::default(),
        )
        .expect("host");
        let node_id = host.supervisor.node_identity().node_id.clone();

        host.launch_worker(WorkerProcessSpec {
            worker_id: "worker-a".to_string(),
            network_id: "net-1".to_string(),
            device_id: "device-a".to_string(),
            role: RoleKind::Actor,
            workload_kind: WorkloadKind::RlRollout,
            command: vec![
                "/bin/sh".to_string(),
                "-c".to_string(),
                "echo host-log".to_string(),
            ],
            env: Vec::new(),
            cwd: None,
            trainer_launch: None,
            heartbeat_ttl_ms: 500,
            restart_policy: RestartPolicy {
                max_restarts: 0,
                restart_backoff_ms: 0,
                restart_on_clean_exit: false,
            },
            capacity_units: 2,
        })
        .expect("launch");
        host.enqueue_sample(SampleEnvelope {
            sample_id: "sample-1".to_string(),
            session_id: "session-1".to_string(),
            payload_bytes: 32,
        })
        .expect("enqueue");
        let status = host.persist_status().expect("persist");
        assert_eq!(status.network_id, "net-1");
        assert_eq!(status.transport.queued_items, 1);

        let persisted =
            read_persisted_worker_runtime_status(&home, &node_id, "net-1").expect("read status");
        assert_eq!(persisted.workers.len(), 1);

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let logs = read_persisted_worker_logs(&home, &node_id, "net-1", "worker-a", 0, 256)
                .expect("read logs");
            if logs.log.chunk.contains("host-log") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for persisted worker logs"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn runtime_host_surfaces_pause_when_transport_is_backpressured() {
        let tempdir = TempDir::new().expect("tempdir");
        let home = RuntimeHome::new(tempdir.path());
        let mut host = WorkerRuntimeHost::new(
            "net-2",
            home,
            SampleTransportConfig {
                max_queue_items: 1,
                max_queue_bytes: 64,
                max_inflight_items: 1,
                max_payload_bytes: 64,
            },
            DrainCoordinatorConfig {
                pause_backpressure_ratio: 0.5,
                resume_backpressure_ratio: 0.1,
                max_inflight_items: 1,
            },
        )
        .expect("host");
        host.launch_worker(WorkerProcessSpec {
            worker_id: "worker-b".to_string(),
            network_id: "net-2".to_string(),
            device_id: "device-b".to_string(),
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
            heartbeat_ttl_ms: 500,
            restart_policy: RestartPolicy::default(),
            capacity_units: 2,
        })
        .expect("launch");
        host.enqueue_sample(SampleEnvelope {
            sample_id: "sample-2".to_string(),
            session_id: "session-2".to_string(),
            payload_bytes: 32,
        })
        .expect("enqueue");
        let status = host.status().expect("status");
        assert_eq!(status.learner_drain.kind, DrainDirectiveKind::PauseIngress);
        assert_eq!(status.workers[0].status, WorkerProcessStatus::Starting);
    }

    #[test]
    fn runtime_host_starts_pytorch_training_assignment_and_persists_bootstrap() {
        let tempdir = TempDir::new().expect("tempdir");
        let home = RuntimeHome::new(tempdir.path());
        let mut host = WorkerRuntimeHost::new(
            "net-1",
            home.clone(),
            SampleTransportConfig::default(),
            DrainCoordinatorConfig::default(),
        )
        .expect("host");
        let workspace_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root");
        let python_root = workspace_root.join("python");
        let job = sample_training_job(ExternalTrainerBackend::PytorchWorker);

        let outcome = host
            .start_training_assignment(TrainingAssignmentLaunchRequest {
                worker_id: "worker-trainer".to_string(),
                project_root: workspace_root,
                artifact_root: crate::default_training_artifact_root(&home, &job, "worker-trainer"),
                python_module: "torch_worker".to_string(),
                python_path: Some(python_root),
                poll_interval_ms: 20,
                heartbeat_ttl_ms: 1_000,
                restart_policy: RestartPolicy {
                    max_restarts: 0,
                    restart_backoff_ms: 0,
                    restart_on_clean_exit: false,
                },
                capacity_units: 2,
                frozen_lockfile: false,
                job,
                lease: sample_training_lease(),
            })
            .expect("training assignment");

        let (bootstrap_path, worker_id) = match outcome {
            TrainingAssignmentLaunchOutcome::ExternalWorker {
                bootstrap_path,
                record,
            } => (bootstrap_path, record.worker_id.clone()),
            other => panic!("unexpected launch outcome: {other:?}"),
        };
        assert!(bootstrap_path.exists());

        let status = host.status().expect("status");
        assert!(status
            .workers
            .iter()
            .any(|worker| worker.worker_id == worker_id));
        let spec: shared::WorkerProcessSpec = home
            .read_json(&home.worker_spec_path(&host.node_identity().node_id, &worker_id))
            .expect("persisted worker spec");
        assert_eq!(spec.command[0], "uv");
        assert!(spec
            .env
            .iter()
            .any(|(key, value)| key == "ZIPML_TRAINER_BOOTSTRAP_PATH"
                && value == &bootstrap_path.display().to_string()));
    }

    fn sample_training_job(trainer_backend: ExternalTrainerBackend) -> shared::TrainingJob {
        shared::TrainingJob {
            job_id: "job-train-1".to_string(),
            network_id: "net-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            runtime_family: RuntimeFamily::Sft,
            runtime_mode: RuntimeMode::ThroughputFirst,
            ownership_mode: RuntimeOwnershipMode::ZipmlOwnsLoop,
            trainer_backend,
            status: "running".to_string(),
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            required_roles: vec![RoleKind::Learner, RoleKind::CheckpointStore],
            target_global_batch_size: 8,
            target_micro_batch_size: 2,
            gradient_accumulation_steps: 4,
            max_steps: Some(4),
            max_samples: Some(32),
            created_at: "2026-07-02T00:00:00Z".to_string(),
            updated_at: "2026-07-02T00:00:00Z".to_string(),
        }
    }

    fn sample_training_lease() -> shared::WorkExecutionLease {
        let segment = WorkSegment {
            segment_id: "segment-1".to_string(),
            session_id: "session-1".to_string(),
            role_group_id: "group-learner".to_string(),
            execution_island_id: "island-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
            model_version_id: "model-v1".to_string(),
            dataset_shard_ids: vec!["dataset-1".to_string()],
            replay_trace_ids: Vec::new(),
            participant_device_ids: vec!["device-1".to_string()],
        };
        shared::WorkExecutionLease {
            lease_id: "lease-1".to_string(),
            job_id: "job-train-1".to_string(),
            network_id: "net-1".to_string(),
            device_id: "device-1".to_string(),
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            lease_expires_at: "2026-07-02T00:05:00Z".to_string(),
            execution_plan: ExecutionPlan {
                plan_id: "plan-1".to_string(),
                runtime_mode: RuntimeMode::ThroughputFirst,
                role_groups: vec![RoleGroup {
                    group_id: "group-learner".to_string(),
                    execution_island_id: "island-1".to_string(),
                    workload_kind: WorkloadKind::AdapterSft,
                    role: RoleKind::Learner,
                    model_family: "qwen".to_string(),
                    compatibility_class: shared::ProviderCompatibilityClass::CudaFastPath,
                    backend_contract_hash: Some("backend-contract".to_string()),
                    fast_path_eligible: true,
                    protocol_class: shared::ExecutionProtocolClass::UniformModelRing,
                    island_class: shared::ExecutionIslandClass::UniformModelPod,
                    transport_tier: shared::TransportCapabilityTier::DirectPreferred,
                    total_capacity_units: 2,
                    members: Vec::new(),
                    peer_punch_plans: Vec::new(),
                }],
                auxiliary_groups: Vec::new(),
                segments: vec![segment.clone()],
                initial_segment_id: "segment-1".to_string(),
            },
            active_segment: segment,
            session: WorkSessionLease {
                session_id: "session-1".to_string(),
                status: "running".to_string(),
                active_segment_id: Some("segment-1".to_string()),
                state_owner_device_id: "device-1".to_string(),
                updated_at: "2026-07-02T00:00:00Z".to_string(),
            },
        }
    }
}
