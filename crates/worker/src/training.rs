use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use shared::{
    ExternalTrainerBackend, PythonRuntimeManager, RestartPolicy, RoleKind,
    TrainerWorkerBootstrapRequest, TrainerWorkerFramework, TrainerWorkerLaunchSpec,
    TrainerWorkerProtocol, TrainingAssignmentBundle, TrainingJob, WorkExecutionLease,
    WorkerProcessRecord, WorkerProcessSpec,
};

use crate::{RuntimeHome, WorkerRuntimeError};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingAssignmentLaunchRequest {
    pub worker_id: String,
    pub project_root: PathBuf,
    pub artifact_root: PathBuf,
    pub python_module: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub python_path: Option<PathBuf>,
    pub poll_interval_ms: u64,
    pub heartbeat_ttl_ms: u64,
    pub restart_policy: RestartPolicy,
    pub capacity_units: u32,
    pub frozen_lockfile: bool,
    pub job: TrainingJob,
    pub lease: WorkExecutionLease,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingAssignmentBootstrap {
    pub worker_id: String,
    pub job: TrainingJob,
    pub lease: WorkExecutionLease,
    pub artifact_root: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub startup_request: Option<TrainerWorkerBootstrapRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "launch_mode", rename_all = "snake_case")]
pub enum TrainingAssignmentLaunchPlan {
    InProcessNative {
        bootstrap: Box<TrainingAssignmentBootstrap>,
    },
    ExternalWorker {
        bootstrap: Box<TrainingAssignmentBootstrap>,
        spec: Box<WorkerProcessSpec>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "launch_mode", rename_all = "snake_case")]
pub enum TrainingAssignmentLaunchOutcome {
    InProcessNative {
        bootstrap_path: PathBuf,
    },
    ExternalWorker {
        bootstrap_path: PathBuf,
        record: Box<WorkerProcessRecord>,
    },
}

impl TrainingAssignmentLaunchRequest {
    #[allow(clippy::too_many_arguments)]
    pub fn from_bundle(
        bundle: TrainingAssignmentBundle,
        worker_id: impl Into<String>,
        project_root: PathBuf,
        artifact_root: PathBuf,
        python_module: impl Into<String>,
        python_path: Option<PathBuf>,
        poll_interval_ms: u64,
        heartbeat_ttl_ms: u64,
        restart_policy: RestartPolicy,
        capacity_units: u32,
        frozen_lockfile: bool,
    ) -> Self {
        Self {
            worker_id: worker_id.into(),
            project_root,
            artifact_root,
            python_module: python_module.into(),
            python_path,
            poll_interval_ms,
            heartbeat_ttl_ms,
            restart_policy,
            capacity_units,
            frozen_lockfile,
            job: bundle.job,
            lease: bundle.lease,
        }
    }

    pub fn plan(self) -> Result<TrainingAssignmentLaunchPlan, WorkerRuntimeError> {
        validate_launch_request(&self)?;
        let bootstrap = TrainingAssignmentBootstrap {
            worker_id: self.worker_id.clone(),
            job: self.job.clone(),
            lease: self.lease.clone(),
            artifact_root: self.artifact_root.clone(),
            startup_request: None,
        };
        match self.job.trainer_backend {
            ExternalTrainerBackend::ZipmlNative => {
                Ok(TrainingAssignmentLaunchPlan::InProcessNative {
                    bootstrap: Box::new(bootstrap),
                })
            }
            ExternalTrainerBackend::PytorchWorker => {
                let mut env = vec![
                    (
                        "ZIPML_TRAINER_BOOTSTRAP_PATH".to_string(),
                        "<persisted-by-runtime-host>".to_string(),
                    ),
                    (
                        "ZIPML_TRAINER_ARTIFACT_ROOT".to_string(),
                        self.artifact_root.display().to_string(),
                    ),
                ];
                if let Some(path) = &self.python_path {
                    env.push(("PYTHONPATH".to_string(), path.display().to_string()));
                }
                let spec = WorkerProcessSpec::trainer_worker(
                    self.worker_id.clone(),
                    self.job.network_id.clone(),
                    self.lease.device_id.clone(),
                    self.lease.active_segment.role,
                    self.job.workload_kind,
                    Some(self.project_root.clone()),
                    self.heartbeat_ttl_ms,
                    self.restart_policy,
                    self.capacity_units,
                    TrainerWorkerLaunchSpec {
                        backend: ExternalTrainerBackend::PytorchWorker,
                        runtime_family: self.job.runtime_family,
                        framework: TrainerWorkerFramework::Pytorch,
                        runtime_manager: PythonRuntimeManager::Uv,
                        protocol: TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
                        project_root: self.project_root,
                        module: self.python_module,
                        args: vec![
                            "--poll-interval-ms".to_string(),
                            self.poll_interval_ms.to_string(),
                        ],
                        env,
                        frozen_lockfile: self.frozen_lockfile,
                    },
                )
                .map_err(WorkerRuntimeError::InvalidSpec)?;
                Ok(TrainingAssignmentLaunchPlan::ExternalWorker {
                    bootstrap: Box::new(bootstrap),
                    spec: Box::new(spec),
                })
            }
            backend => Err(WorkerRuntimeError::InvalidSpec(format!(
                "unsupported worker-managed trainer backend: {backend:?}"
            ))),
        }
    }
}

pub(crate) fn replace_env_value(spec: &mut WorkerProcessSpec, key: &str, value: String) {
    if let Some((_, current)) = spec.env.iter_mut().find(|(name, _)| name == key) {
        *current = value;
    } else {
        spec.env.push((key.to_string(), value));
    }
}

fn validate_launch_request(
    request: &TrainingAssignmentLaunchRequest,
) -> Result<(), WorkerRuntimeError> {
    if request.worker_id.trim().is_empty() {
        return Err(WorkerRuntimeError::InvalidSpec(
            "training assignment worker_id is required".to_string(),
        ));
    }
    if request.python_module.trim().is_empty() {
        return Err(WorkerRuntimeError::InvalidSpec(
            "training assignment python_module is required".to_string(),
        ));
    }
    if request.project_root.as_os_str().is_empty() {
        return Err(WorkerRuntimeError::InvalidSpec(
            "training assignment project_root is required".to_string(),
        ));
    }
    if request.artifact_root.as_os_str().is_empty() {
        return Err(WorkerRuntimeError::InvalidSpec(
            "training assignment artifact_root is required".to_string(),
        ));
    }
    if request.job.job_id != request.lease.job_id {
        return Err(WorkerRuntimeError::InvalidSpec(format!(
            "training assignment job {} does not match lease {}",
            request.job.job_id, request.lease.job_id
        )));
    }
    if request.job.network_id != request.lease.network_id {
        return Err(WorkerRuntimeError::InvalidSpec(format!(
            "training assignment network {} does not match lease {}",
            request.job.network_id, request.lease.network_id
        )));
    }
    if request.job.model_version_id != request.lease.model_version_id {
        return Err(WorkerRuntimeError::InvalidSpec(format!(
            "training assignment model {} does not match lease {}",
            request.job.model_version_id, request.lease.model_version_id
        )));
    }
    if request.job.adapter_version_id != request.lease.adapter_version_id {
        return Err(WorkerRuntimeError::InvalidSpec(
            "training assignment adapter binding does not match lease".to_string(),
        ));
    }
    if request.job.workload_kind != request.lease.active_segment.workload_kind {
        return Err(WorkerRuntimeError::InvalidSpec(format!(
            "training assignment workload {:?} does not match segment {:?}",
            request.job.workload_kind, request.lease.active_segment.workload_kind
        )));
    }
    if !request
        .lease
        .active_segment
        .participant_device_ids
        .contains(&request.lease.device_id)
    {
        return Err(WorkerRuntimeError::InvalidSpec(format!(
            "lease device {} is not part of the active segment",
            request.lease.device_id
        )));
    }
    if !trainer_managed_role(request.lease.active_segment.role) {
        return Err(WorkerRuntimeError::InvalidSpec(format!(
            "role {:?} is not a worker-managed training role",
            request.lease.active_segment.role
        )));
    }
    Ok(())
}

fn trainer_managed_role(role: RoleKind) -> bool {
    matches!(
        role,
        RoleKind::Learner
            | RoleKind::ReferenceModel
            | RoleKind::RewardModel
            | RoleKind::Verifier
            | RoleKind::Aggregator
            | RoleKind::CheckpointStore
            | RoleKind::DatasetCache
    )
}

pub fn default_training_artifact_root(
    home: &RuntimeHome,
    job: &TrainingJob,
    worker_id: &str,
) -> PathBuf {
    home.root()
        .join("artifacts")
        .join(&job.network_id)
        .join(&job.job_id)
        .join(worker_id)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use shared::{
        ExecutionPlan, ExternalTrainerBackend, RoleGroup, RuntimeFamily, RuntimeMode,
        RuntimeOwnershipMode, WorkSegment, WorkloadKind,
    };

    use super::*;

    #[test]
    fn native_assignment_plans_in_process_launch() {
        let request = launch_request(std::env::temp_dir(), ExternalTrainerBackend::ZipmlNative);
        let plan = request.plan().expect("native plan");
        match plan {
            TrainingAssignmentLaunchPlan::InProcessNative { bootstrap } => {
                assert_eq!(bootstrap.worker_id, "worker-trainer");
                assert_eq!(
                    bootstrap.job.trainer_backend,
                    ExternalTrainerBackend::ZipmlNative
                );
            }
            other => panic!("unexpected launch plan: {other:?}"),
        }
    }

    #[test]
    fn pytorch_assignment_plans_external_worker_launch() {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let python_root = workspace_root.join("python");

        let request = TrainingAssignmentLaunchRequest {
            project_root: workspace_root,
            python_path: Some(python_root),
            artifact_root: default_training_artifact_root(
                &RuntimeHome::new(std::env::temp_dir()),
                &sample_job(ExternalTrainerBackend::PytorchWorker),
                "worker-trainer",
            ),
            ..launch_request(std::env::temp_dir(), ExternalTrainerBackend::PytorchWorker)
        };
        let plan = request.plan().expect("pytorch plan");
        match plan {
            TrainingAssignmentLaunchPlan::ExternalWorker { bootstrap, spec } => {
                assert_eq!(bootstrap.worker_id, "worker-trainer");
                assert_eq!(
                    spec.trainer_launch.as_ref().expect("launch").backend,
                    ExternalTrainerBackend::PytorchWorker
                );
                assert!(spec
                    .env
                    .iter()
                    .any(|(key, _)| key == "ZIPML_TRAINER_BOOTSTRAP_PATH"));
            }
            other => panic!("unexpected launch plan: {other:?}"),
        }
    }

    #[test]
    fn rejects_assignment_without_participating_device() {
        let mut request = launch_request(std::env::temp_dir(), ExternalTrainerBackend::ZipmlNative);
        request.lease.active_segment.participant_device_ids = vec!["device-other".to_string()];
        let error = request.plan().expect_err("plan should fail");
        assert!(error
            .to_string()
            .contains("is not part of the active segment"));
    }

    #[test]
    fn launch_request_can_be_built_from_assignment_bundle() {
        let bundle = TrainingAssignmentBundle {
            job: sample_job(ExternalTrainerBackend::PytorchWorker),
            assignment: sample_assignment(),
            lease: sample_lease(),
        };
        let request = TrainingAssignmentLaunchRequest::from_bundle(
            bundle,
            "worker-from-bundle",
            std::env::temp_dir(),
            PathBuf::from("/tmp/zipml-artifacts"),
            "torch_worker",
            None,
            20,
            1_000,
            RestartPolicy {
                max_restarts: 0,
                restart_backoff_ms: 0,
                restart_on_clean_exit: false,
            },
            2,
            false,
        );
        assert_eq!(request.worker_id, "worker-from-bundle");
        assert_eq!(request.job.job_id, "job-train-1");
        assert_eq!(request.lease.lease_id, "lease-1");
    }

    fn launch_request(
        project_root: PathBuf,
        trainer_backend: ExternalTrainerBackend,
    ) -> TrainingAssignmentLaunchRequest {
        let job = sample_job(trainer_backend);
        let lease = sample_lease();
        TrainingAssignmentLaunchRequest {
            worker_id: "worker-trainer".to_string(),
            project_root,
            artifact_root: PathBuf::from("/tmp/zipml-artifacts"),
            python_module: "torch_worker".to_string(),
            python_path: None,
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
            lease,
        }
    }

    fn sample_job(trainer_backend: ExternalTrainerBackend) -> TrainingJob {
        TrainingJob {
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

    fn sample_lease() -> WorkExecutionLease {
        let assignment = sample_assignment();
        let segment = assignment.active_segment.clone();
        WorkExecutionLease {
            lease_id: "lease-1".to_string(),
            job_id: "job-train-1".to_string(),
            network_id: "net-1".to_string(),
            device_id: "device-1".to_string(),
            model_version_id: "model-v1".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            lease_expires_at: "2026-07-02T00:05:00Z".to_string(),
            execution_plan: assignment.execution_plan,
            active_segment: segment,
            session: shared::WorkSessionLease {
                session_id: "session-1".to_string(),
                status: "running".to_string(),
                active_segment_id: Some("segment-1".to_string()),
                state_owner_device_id: "device-1".to_string(),
                updated_at: "2026-07-02T00:00:00Z".to_string(),
            },
        }
    }

    fn sample_assignment() -> shared::RoleAssignment {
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
        shared::RoleAssignment {
            assignment_id: "assignment-1".to_string(),
            job_id: "job-train-1".to_string(),
            network_id: "net-1".to_string(),
            device_id: "device-1".to_string(),
            workload_kind: WorkloadKind::AdapterSft,
            role: RoleKind::Learner,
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
        }
    }
}
