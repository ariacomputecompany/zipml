use std::collections::BTreeMap;

use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;
use zipml_shared::{
    EnvironmentFailureKind, EnvironmentResetReason, EnvironmentWorker,
    EnvironmentWorkerState, FailoverDecision, ObservationActionTraceBinding, RegroupStrategy,
    ResumeMode, RoleKind, SimulationThroughputTelemetry, TraceBindingState,
};

use crate::backend::{EnvironmentBackend, WorkerRestoreRequest, WorkerSession, WorkerStartRequest};
use crate::types::{
    EnvironmentRunReport, EnvironmentRuntimeConfig, EnvironmentRuntimeError,
    EnvironmentRuntimeIdentity,
};

pub struct EnvironmentRuntime<B> {
    identity: EnvironmentRuntimeIdentity,
    config: EnvironmentRuntimeConfig,
    backend: B,
    workers: Vec<EnvironmentWorker>,
    sessions: BTreeMap<String, WorkerSession>,
    bindings: Vec<ObservationActionTraceBinding>,
    telemetry: SimulationThroughputTelemetry,
    crash_count: u32,
}

impl<B: EnvironmentBackend> EnvironmentRuntime<B> {
    pub fn new(
        identity: EnvironmentRuntimeIdentity,
        config: EnvironmentRuntimeConfig,
        backend: B,
        workers: Vec<EnvironmentWorker>,
    ) -> Result<Self, EnvironmentRuntimeError> {
        config.validate()?;
        validate_identity(&identity)?;
        validate_workers(&identity, &workers)?;

        Ok(Self {
            telemetry: initial_telemetry(&identity)?,
            identity,
            config,
            backend,
            workers,
            sessions: BTreeMap::new(),
            bindings: Vec::new(),
            crash_count: 0,
        })
    }

    pub fn run_tick(&mut self) -> Result<EnvironmentRunReport, EnvironmentRuntimeError> {
        let mut online_worker_count = 0_u32;
        let mut vector_slot_count = 0_u32;
        let mut active_episode_count = 0_u32;
        let mut completed_episode_count = 0_u64;
        let mut resets_started = 0_u64;
        let mut resets_completed = 0_u64;
        let mut transitions_emitted = 0_u64;
        let mut observations_emitted = 0_u64;
        let mut actions_applied = 0_u64;
        let mut resumed_episode_count = 0_u32;
        let mut total_step_latency_ms = 0_u64;
        let mut total_reset_latency_ms = 0_u64;
        let mut latency_samples = 0_u32;

        for idx in 0..self.workers.len() {
            if matches!(
                self.workers[idx].status,
                EnvironmentWorkerState::Failed | EnvironmentWorkerState::Draining
            ) {
                continue;
            }

            let was_recovering = self.workers[idx].status == EnvironmentWorkerState::Recovering;
            let worker_snapshot = self.workers[idx].clone();
            let session = self.ensure_session(&worker_snapshot)?;
            let tick = self.backend.run_tick(&session, &worker_snapshot)?;

            online_worker_count += 1;
            vector_slot_count += worker_snapshot.vector_slot_count;
            active_episode_count += tick.active_episode_count;
            completed_episode_count += tick.completed_episode_count;
            resets_started += tick.resets_started;
            resets_completed += tick.resets_completed;
            transitions_emitted += tick.transitions_emitted;
            observations_emitted += tick.observations_emitted;
            actions_applied += tick.actions_applied;
            total_step_latency_ms += tick.p95_step_latency_ms;
            total_reset_latency_ms += tick.p95_reset_latency_ms;
            latency_samples += 1;
            if was_recovering {
                resumed_episode_count += tick.active_episode_count.min(worker_snapshot.vector_slot_count);
            }

            self.append_bindings(&worker_snapshot, tick.binding_count)?;

            let worker = &mut self.workers[idx];
            worker.status = EnvironmentWorkerState::Active;
            worker.active_episode_count = tick.active_episode_count;
            worker.last_heartbeat_at = now_rfc3339()?;
        }

        self.telemetry.online_worker_count = online_worker_count;
        self.telemetry.vector_slot_count = vector_slot_count;
        self.telemetry.active_episode_count = active_episode_count;
        self.telemetry.completed_episode_count += completed_episode_count;
        self.telemetry.resets_started += resets_started;
        self.telemetry.resets_completed += resets_completed;
        self.telemetry.transitions_emitted += transitions_emitted;
        self.telemetry.observations_emitted += observations_emitted;
        self.telemetry.actions_applied += actions_applied;
        self.telemetry.transitions_per_second = transitions_emitted as f64;
        self.telemetry.observations_per_second = observations_emitted as f64;
        self.telemetry.actions_per_second = actions_applied as f64;
        self.telemetry.p95_step_latency_ms = if latency_samples > 0 {
            total_step_latency_ms / u64::from(latency_samples)
        } else {
            0
        };
        self.telemetry.p95_reset_latency_ms = if latency_samples > 0 {
            total_reset_latency_ms / u64::from(latency_samples)
        } else {
            0
        };
        self.telemetry.crash_count = self.crash_count;
        self.telemetry.resumed_episode_count += resumed_episode_count;
        self.telemetry.backpressure_ratio = if vector_slot_count == 0 {
            0.0
        } else {
            1.0 - (f64::from(active_episode_count) / f64::from(vector_slot_count))
        };
        self.telemetry.captured_at = now_rfc3339()?;

        Ok(EnvironmentRunReport {
            workload_kind: self.identity.contract.workload_kind,
            telemetry: self.telemetry.clone(),
            workers: self.workers.clone(),
            bindings: self.bindings.clone(),
            degraded: self
                .workers
                .iter()
                .any(|worker| worker.status != EnvironmentWorkerState::Active),
        })
    }

    pub fn mark_worker_failed(
        &mut self,
        environment_worker_id: &str,
        failure_kind: EnvironmentFailureKind,
        error: &str,
    ) -> Result<(), EnvironmentRuntimeError> {
        let worker = self
            .workers
            .iter_mut()
            .find(|worker| worker.environment_worker_id == environment_worker_id)
            .ok_or_else(|| EnvironmentRuntimeError::UnknownWorker(environment_worker_id.to_string()))?;
        worker.status = EnvironmentWorkerState::Failed;
        worker.last_failure_kind = Some(failure_kind);
        worker.last_error = Some(error.to_string());
        worker.last_reset_reason = Some(EnvironmentResetReason::FailureRecovery);
        worker.active_episode_count = 0;
        self.sessions.remove(environment_worker_id);
        self.crash_count += 1;
        Ok(())
    }

    pub fn apply_failover_decision(
        &mut self,
        decision: &FailoverDecision,
    ) -> Result<(), EnvironmentRuntimeError> {
        if decision.role != RoleKind::Environment {
            return Err(EnvironmentRuntimeError::UnsupportedFailoverRole { role: decision.role });
        }
        if decision.resume.mode != ResumeMode::Immediate {
            return Err(EnvironmentRuntimeError::UnsupportedResumeMode {
                role: decision.role,
                resume_mode: decision.resume.mode,
            });
        }

        let lost_device_id = decision
            .recovery
            .lost_device_id
            .as_deref()
            .or(decision.transfer_source_device_id.as_deref());

        match &decision.strategy {
            RegroupStrategy::Replace { .. } => {
                let replacement_device_id = decision
                    .resume
                    .next_state_owner_device_id
                    .clone()
                    .or_else(|| decision.target_participant_device_ids.first().cloned())
                    .ok_or(EnvironmentRuntimeError::MissingReplacementDevice {
                        role: decision.role,
                    })?;
                let worker = self
                    .workers
                    .iter_mut()
                    .find(|worker| Some(worker.device_id.as_str()) == lost_device_id)
                    .ok_or_else(|| {
                        EnvironmentRuntimeError::UnknownWorker(
                            lost_device_id.unwrap_or("environment").to_string(),
                        )
                    })?;
                let previous_worker_id = worker.environment_worker_id.clone();
                worker.device_id = replacement_device_id;
                worker.status = EnvironmentWorkerState::Recovering;
                worker.last_error = None;
                worker.last_reset_reason = Some(EnvironmentResetReason::FailureRecovery);
                worker.last_heartbeat_at = now_rfc3339()?;
                self.sessions.remove(&previous_worker_id);
            }
            RegroupStrategy::Shrink { removed_device_ids } => {
                for device_id in removed_device_ids {
                    if let Some(worker) = self
                        .workers
                        .iter_mut()
                        .find(|worker| worker.device_id == *device_id)
                    {
                        worker.status = EnvironmentWorkerState::Draining;
                        worker.active_episode_count = 0;
                        worker.last_reset_reason = Some(EnvironmentResetReason::FailureRecovery);
                        self.sessions.remove(&worker.environment_worker_id);
                    }
                }
            }
            RegroupStrategy::None | RegroupStrategy::Fail { .. } => {
                return Err(EnvironmentRuntimeError::MissingReplacementDevice {
                    role: decision.role,
                });
            }
        }

        Ok(())
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn ensure_session(
        &mut self,
        worker: &EnvironmentWorker,
    ) -> Result<WorkerSession, EnvironmentRuntimeError> {
        if let Some(session) = self.sessions.get(&worker.environment_worker_id) {
            return Ok(session.clone());
        }

        let session = self.backend.start_worker(&WorkerStartRequest {
            identity: self.identity.clone(),
            worker: worker.clone(),
        })?;
        if worker.status == EnvironmentWorkerState::Recovering {
            self.backend.restore_worker(
                &session,
                &WorkerRestoreRequest {
                    worker: worker.clone(),
                    resume_mode: self.identity.recovery_policy.resume_mode,
                },
            )?;
        }
        self.sessions
            .insert(worker.environment_worker_id.clone(), session.clone());
        Ok(session)
    }

    fn append_bindings(
        &mut self,
        worker: &EnvironmentWorker,
        requested_binding_count: u32,
    ) -> Result<(), EnvironmentRuntimeError> {
        let binding_count = requested_binding_count.min(self.config.max_bindings_per_tick_per_worker);
        for idx in 0..binding_count {
            self.bindings.push(ObservationActionTraceBinding {
                binding_id: format!("{}-binding-{:06}", worker.environment_worker_id, self.bindings.len() + 1),
                replay_trace_id: format!("replay-{}", self.identity.contract.job_id),
                session_id: format!("env-session-{}", self.identity.contract.job_id),
                segment_id: format!("segment-{}", self.identity.contract.job_id),
                environment_contract_id: self.identity.contract.environment_contract_id.clone(),
                environment_worker_id: worker.environment_worker_id.clone(),
                vector_slot: idx % worker.vector_slot_count.max(1),
                episode_id: format!("episode-{}-{}", worker.environment_worker_id, idx),
                transition_index: u64::from(idx),
                policy_version_id: worker
                    .current_policy_version_id
                    .clone()
                    .unwrap_or_else(|| "policy-unbound".to_string()),
                observation_ref: format!("obs://{}/{}", worker.environment_worker_id, idx),
                action_ref: format!("act://{}/{}", worker.environment_worker_id, idx),
                next_observation_ref: format!("obs://{}/{}:next", worker.environment_worker_id, idx),
                reward_micros: Some(1_000),
                done: false,
                truncated: false,
                binding_state: TraceBindingState::Committed,
                observed_at: now_rfc3339()?,
            });
        }
        Ok(())
    }
}

fn validate_identity(
    identity: &EnvironmentRuntimeIdentity,
) -> Result<(), EnvironmentRuntimeError> {
    if identity.contract.role != RoleKind::Environment {
        return Err(EnvironmentRuntimeError::InvalidContractRole(
            identity.contract.role,
        ));
    }
    Ok(())
}

fn validate_workers(
    identity: &EnvironmentRuntimeIdentity,
    workers: &[EnvironmentWorker],
) -> Result<(), EnvironmentRuntimeError> {
    for worker in workers {
        if worker.role != RoleKind::Environment {
            return Err(EnvironmentRuntimeError::InvalidWorkerRole(worker.role));
        }
        if worker.environment_contract_id != identity.contract.environment_contract_id {
            return Err(EnvironmentRuntimeError::WorkerContractMismatch(
                worker.environment_worker_id.clone(),
            ));
        }
    }
    Ok(())
}

fn initial_telemetry(
    identity: &EnvironmentRuntimeIdentity,
) -> Result<SimulationThroughputTelemetry, EnvironmentRuntimeError> {
    Ok(SimulationThroughputTelemetry {
        telemetry_id: format!("telemetry-{}", identity.contract.environment_contract_id),
        environment_contract_id: identity.contract.environment_contract_id.clone(),
        job_id: identity.contract.job_id.clone(),
        session_id: format!("env-session-{}", identity.contract.job_id),
        worker_mode: identity.contract.worker_mode,
        online_worker_count: 0,
        vector_slot_count: 0,
        active_episode_count: 0,
        completed_episode_count: 0,
        resets_started: 0,
        resets_completed: 0,
        transitions_emitted: 0,
        observations_emitted: 0,
        actions_applied: 0,
        transitions_per_second: 0.0,
        observations_per_second: 0.0,
        actions_per_second: 0.0,
        p95_step_latency_ms: 0,
        p95_reset_latency_ms: 0,
        crash_count: 0,
        resumed_episode_count: 0,
        backpressure_ratio: 0.0,
        captured_at: now_rfc3339()?,
    })
}

fn now_rfc3339() -> Result<String, EnvironmentRuntimeError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| EnvironmentRuntimeError::Backend(error.to_string()))
}
