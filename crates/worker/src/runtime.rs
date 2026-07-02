use shared::{
    DrainCoordinatorConfig, NodeIdentity, SampleEnvelope, SampleTransportConfig, WorkerHeartbeat,
    WorkerLogStatusResponse, WorkerProcessRecord, WorkerProcessSpec, WorkerRuntimeStatusResponse,
};

use crate::{
    now_rfc3339, LearnerDrainCoordinator, RuntimeHome, SampleTransport, WorkerRuntimeError,
    WorkerSupervisor,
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
        DrainDirectiveKind, RestartPolicy, RoleKind, SampleTransportConfig, WorkerProcessSpec,
        WorkerProcessStatus, WorkloadKind,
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
}
