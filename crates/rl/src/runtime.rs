use artifact::{
    materialize_checkpoint, plan_restore, CheckpointMaterializationRequest, RestorePlanRequest,
    TrainerStateComponent,
};
use std::collections::{BTreeMap, BTreeSet};

use shared::{
    authorize_runtime_request, checkpoint_layout_is_compatible, evaluate_rl_replay_candidate,
    learner_parallelism_layout, recover_rl_learner_update, summarize_rl_actor_version_skew,
    ArtifactFormat, ArtifactKind, ArtifactTier, AuthorizationDeniedReason, AuthorizationRequest,
    AuthorizationStatus, CheckpointPublicationRecord, CheckpointRestoreCompatibility,
    FailoverDecision, IntegrityAlgorithm, PersistedCheckpointRecord, ReplayIntegrityStatus,
    ReplayTrace, ReplayTraceIndexRecord, ReplayTraceIngestionRecord, ReplayTraceState, ResumeMode,
    RlActorStatus, RlActorVersionState, RlLearnWorkloadContract, RlLearnerBlockedReason,
    RlLearnerCommitRecord, RlLearnerStatusSnapshot, RlLearnerUpdatePhase, RlLearnerUpdateState,
    RlPolicyPublicationRecord, RlPolicyVersion, RoleAssignment, RoleKind, SecuredResourceKind,
    SensitiveActionAuditEvent, SensitiveActionKind, WorkloadKind,
};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::backend::{BackendSession, BackendStartRequest, BackendUpdateRequest, RlTrainerBackend};
use crate::types::{
    RlLearnerCheckpoint, RlPersistedReplaySeed, RlRuntimeConfig, RlRuntimeError, RlRuntimeIdentity,
    RlRuntimeMetrics, RlRuntimeSeed, RlUpdateReport,
};

pub struct RlLearnerRuntime<B> {
    identity: RlRuntimeIdentity,
    config: RlRuntimeConfig,
    contract: RlLearnWorkloadContract,
    replay_catalog: BTreeMap<String, ReplayTrace>,
    replay_candidates: Vec<shared::RlReplayCandidate>,
    actor_states: Vec<RlActorVersionState>,
    security: shared::RuntimeSecuritySnapshot,
    backend: B,
    session: Option<BackendSession>,
    active_update: Option<RlLearnerUpdateState>,
    active_admitted_replay_trace_ids: Vec<String>,
    active_admitted_lagged_replay_trace_ids: Vec<String>,
    active_rejected_replay_trace_ids: Vec<String>,
    active_policy_lag_rejected_replay_trace_ids: Vec<String>,
    checkpoint: Option<RlLearnerCheckpoint>,
    commit: Option<RlLearnerCommitRecord>,
    publication: Option<RlPolicyPublicationRecord>,
    blocked_reason: Option<RlLearnerBlockedReason>,
    metrics: RlRuntimeMetrics,
    security_audits: Vec<SensitiveActionAuditEvent>,
}

impl<B: RlTrainerBackend> RlLearnerRuntime<B> {
    pub fn new(
        seed: RlRuntimeSeed,
        config: RlRuntimeConfig,
        backend: B,
    ) -> Result<Self, RlRuntimeError> {
        let config = config.validate()?;
        validate_runtime_inputs(&seed, config)?;
        let replay_catalog = seed
            .replay_catalog
            .into_iter()
            .map(|trace| (trace.replay_trace_id.clone(), trace))
            .collect();

        Ok(Self {
            identity: RlRuntimeIdentity {
                job: seed.job,
                assignment: seed.assignment,
            },
            config,
            contract: seed.contract,
            replay_catalog,
            replay_candidates: seed.replay_candidates,
            actor_states: seed.actor_states,
            security: seed.security,
            backend,
            session: None,
            active_update: None,
            active_admitted_replay_trace_ids: Vec::new(),
            active_admitted_lagged_replay_trace_ids: Vec::new(),
            active_rejected_replay_trace_ids: Vec::new(),
            active_policy_lag_rejected_replay_trace_ids: Vec::new(),
            checkpoint: None,
            commit: None,
            publication: None,
            blocked_reason: None,
            metrics: RlRuntimeMetrics::default(),
            security_audits: Vec::new(),
        })
    }

    pub fn from_persisted_replay_state(
        seed: RlPersistedReplaySeed,
        config: RlRuntimeConfig,
        backend: B,
    ) -> Result<Self, RlRuntimeError> {
        let runtime_seed = derive_runtime_seed_from_persisted_replay_state(seed)?;
        Self::new(runtime_seed, config, backend)
    }

    pub fn run_update_cycle(&mut self) -> Result<RlUpdateReport, RlRuntimeError> {
        if self.active_update.is_none() {
            self.plan_update()?;
        }

        let phase = self
            .active_update
            .as_ref()
            .map(|state| state.phase)
            .expect("active update should exist after planning");

        match phase {
            RlLearnerUpdatePhase::PendingReplay => {
                let active = self
                    .active_update
                    .as_ref()
                    .expect("pending replay state should exist");
                if self.blocked_reason.is_some() || active.admitted_replay_trace_ids.is_empty() {
                    Ok(self.current_report())
                } else {
                    self.execute_update()
                }
            }
            RlLearnerUpdatePhase::Ready
            | RlLearnerUpdatePhase::Running
            | RlLearnerUpdatePhase::Interrupted
            | RlLearnerUpdatePhase::CommitPending => self.execute_update(),
            RlLearnerUpdatePhase::PublishPending => self.finish_publication(),
            RlLearnerUpdatePhase::Published => Ok(self.current_report()),
            RlLearnerUpdatePhase::Failed => Ok(self.current_report()),
        }
    }

    pub fn restart_from_interruption(&mut self) -> Result<(), RlRuntimeError> {
        let state = self
            .active_update
            .clone()
            .ok_or(RlRuntimeError::NoActiveRecoveryState)?;
        let decision =
            recover_rl_learner_update(&self.contract.recovery, &self.contract.publication, &state);

        match decision.action {
            shared::RlRecoveryAction::None => {
                if let Some(active) = self.active_update.as_mut() {
                    active.phase = decision.next_phase;
                }
            }
            shared::RlRecoveryAction::ResumeFromCheckpoint => {
                if self.checkpoint.is_none() {
                    return Err(RlRuntimeError::RecoveryAborted(
                        "recovery requested checkpoint resume but no checkpoint is available"
                            .to_string(),
                    ));
                }
                if let Some(active) = self.active_update.as_mut() {
                    active.phase = decision.next_phase;
                    active.interruption_reason = Some(decision.reason.clone());
                }
                self.session = None;
            }
            shared::RlRecoveryAction::RebuildFromReplay => {
                self.checkpoint = None;
                self.commit = None;
                self.publication = None;
                if let Some(active) = self.active_update.as_mut() {
                    active.phase = decision.next_phase;
                    active.committed_step = None;
                    active.durable_checkpoint_id = None;
                    active.applied_replay_trace_ids.clear();
                    active.interruption_reason = Some(decision.reason.clone());
                }
                self.session = None;
            }
            shared::RlRecoveryAction::Abort => {
                if let Some(active) = self.active_update.as_mut() {
                    active.phase = RlLearnerUpdatePhase::Failed;
                    active.interruption_reason = Some(decision.reason.clone());
                }
                return Err(RlRuntimeError::RecoveryAborted(decision.reason));
            }
        }

        self.metrics.restarts += 1;
        self.blocked_reason = None;
        Ok(())
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn apply_failover_decision(
        &mut self,
        decision: &FailoverDecision,
    ) -> Result<(), RlRuntimeError> {
        match decision.role {
            RoleKind::Learner | RoleKind::CheckpointStore => {}
            role => return Err(RlRuntimeError::UnsupportedFailoverRole { role }),
        }

        let replacement_device_id = decision
            .resume
            .next_state_owner_device_id
            .clone()
            .or_else(|| decision.target_participant_device_ids.first().cloned())
            .ok_or(RlRuntimeError::MissingReplacementDevice {
                role: decision.role,
            })?;

        let next_phase = match (decision.role, decision.resume.mode) {
            (RoleKind::Learner, ResumeMode::RequiresCheckpointTransfer)
            | (RoleKind::CheckpointStore, ResumeMode::RequiresCheckpointTransfer) => {
                let checkpoint = self
                    .checkpoint
                    .as_mut()
                    .ok_or(RlRuntimeError::MissingRecoveryCheckpoint)?;
                if let Some(checkpoint_id) = decision.checkpoint_fallback.checkpoint_id.as_ref() {
                    checkpoint.record.checkpoint_id = checkpoint_id.clone();
                    checkpoint.publication.checkpoint_id = checkpoint_id.clone();
                }
                if let Some(target_device_id) =
                    decision.checkpoint_fallback.target_device_id.as_ref()
                {
                    checkpoint.publication.device_id = target_device_id.clone();
                }

                self.active_update
                    .as_ref()
                    .and_then(|state| state.committed_step)
                    .map(|_| RlLearnerUpdatePhase::PublishPending)
                    .unwrap_or(RlLearnerUpdatePhase::Running)
            }
            (RoleKind::Learner, ResumeMode::Immediate) => RlLearnerUpdatePhase::Ready,
            (RoleKind::Learner, ResumeMode::RequiresLiveStateTransfer)
            | (RoleKind::Learner, ResumeMode::RequiresPartialReplay)
            | (RoleKind::Learner, ResumeMode::ManualIntervention)
            | (RoleKind::Learner, ResumeMode::None)
            | (RoleKind::CheckpointStore, ResumeMode::Immediate)
            | (RoleKind::CheckpointStore, ResumeMode::RequiresLiveStateTransfer)
            | (RoleKind::CheckpointStore, ResumeMode::RequiresPartialReplay)
            | (RoleKind::CheckpointStore, ResumeMode::ManualIntervention)
            | (RoleKind::CheckpointStore, ResumeMode::None) => {
                return Err(RlRuntimeError::UnsupportedResumeMode {
                    role: decision.role,
                    resume_mode: decision.resume.mode,
                })
            }
            (role, resume_mode) => {
                return Err(RlRuntimeError::UnsupportedResumeMode { role, resume_mode })
            }
        };

        let previous_device_id = self.identity.assignment.device_id.clone();
        self.identity.assignment.device_id = replacement_device_id.clone();
        replace_device_in_assignment(
            &mut self.identity.assignment,
            &previous_device_id,
            &replacement_device_id,
        );
        if let Some(trust) = self.security.worker_trust.as_mut() {
            if trust.device_id == previous_device_id {
                trust.device_id = replacement_device_id.clone();
            }
        }

        self.session = None;
        self.blocked_reason = None;
        if let Some(active) = self.active_update.as_mut() {
            active.phase = next_phase;
            active.interruption_reason = Some(decision.reason.clone());
            if active.durable_checkpoint_id.is_none() {
                active.durable_checkpoint_id = decision.checkpoint_fallback.checkpoint_id.clone();
            }
        }
        self.metrics.restarts += 1;
        Ok(())
    }

    fn plan_update(&mut self) -> Result<(), RlRuntimeError> {
        let mut admitted_current = Vec::new();
        let mut admitted_lagged = Vec::new();
        let mut rejected = Vec::new();
        let mut policy_lag_rejected = Vec::new();
        let mut rejected_reasons = Vec::new();
        let learner_sequence = self.contract.learner_policy.sequence;

        for candidate in &self.replay_candidates {
            let decision = evaluate_rl_replay_candidate(&self.contract, candidate);
            if decision.accepted {
                if candidate.actor_policy.sequence == learner_sequence {
                    admitted_current.push(candidate.replay_trace.replay_trace_id.clone());
                } else {
                    admitted_lagged.push(candidate.replay_trace.replay_trace_id.clone());
                }
            } else {
                rejected.push(candidate.replay_trace.replay_trace_id.clone());
            }
            if !decision.accepted {
                self.metrics.replay_traces_rejected += 1;
                if let Some(reason) = decision.reject_reason {
                    if matches!(
                        reason,
                        shared::RlReplayRejectReason::PolicyLagExceeded
                            | shared::RlReplayRejectReason::FuturePolicy
                    ) {
                        policy_lag_rejected.push(candidate.replay_trace.replay_trace_id.clone());
                    }
                    rejected_reasons.push(reason);
                }
            }
        }

        let mut admitted = admitted_current;
        admitted.extend(admitted_lagged.iter().cloned());
        admitted.truncate(self.config.max_replay_traces_per_update);

        let blocked_reason = match resolve_mode_blocked_reason(
            &self.contract,
            &self.actor_states,
            &admitted,
            &self.replay_candidates,
        ) {
            Some(reason) => {
                self.metrics.blocked_updates += 1;
                Some(reason)
            }
            None if admitted.len() < self.config.min_replay_traces_per_update => {
                self.metrics.blocked_updates += 1;
                Some(resolve_blocked_reason(
                    &rejected_reasons,
                    &self.replay_candidates,
                ))
            }
            None => None,
        };

        self.blocked_reason = blocked_reason;
        self.active_rejected_replay_trace_ids = rejected;
        self.active_policy_lag_rejected_replay_trace_ids = policy_lag_rejected;
        self.active_admitted_replay_trace_ids = admitted.clone();
        self.active_admitted_lagged_replay_trace_ids = admitted_lagged;
        let phase = if self.blocked_reason.is_some() {
            RlLearnerUpdatePhase::PendingReplay
        } else {
            RlLearnerUpdatePhase::Ready
        };
        self.active_update = Some(RlLearnerUpdateState {
            update_id: format!(
                "{}-rl-update-{:06}",
                self.identity.job.job_id, self.contract.target_policy_sequence
            ),
            job_id: self.identity.job.job_id.clone(),
            phase,
            base_policy: self.contract.learner_policy.clone(),
            target_policy_sequence: self.contract.target_policy_sequence,
            admitted_replay_trace_ids: admitted,
            applied_replay_trace_ids: Vec::new(),
            durable_checkpoint_id: None,
            committed_step: None,
            interruption_reason: None,
        });
        Ok(())
    }

    fn execute_update(&mut self) -> Result<RlUpdateReport, RlRuntimeError> {
        self.ensure_session()?;
        let mut state = self
            .active_update
            .clone()
            .expect("active update should exist for execution");
        state.phase = RlLearnerUpdatePhase::Running;
        self.active_update = Some(state.clone());
        self.metrics.updates_started += 1;
        self.metrics.replay_traces_admitted += state.admitted_replay_trace_ids.len() as u64;

        let admitted_replays = self.replays_for_ids(&state.admitted_replay_trace_ids)?;
        let session = self.session.as_ref().expect("session ensured");
        let update_result = match self.backend.run_update(
            session,
            &BackendUpdateRequest {
                update_id: state.update_id.clone(),
                target_policy_sequence: state.target_policy_sequence,
                admitted_replays,
            },
        ) {
            Ok(result) => result,
            Err(error) => {
                let message = error.to_string();
                if let Some(active) = self.active_update.as_mut() {
                    active.phase = RlLearnerUpdatePhase::Interrupted;
                    active.interruption_reason = Some(message);
                }
                return Err(error);
            }
        };

        state.applied_replay_trace_ids = update_result.applied_replay_trace_ids.clone();
        state.committed_step = Some(update_result.committed_step);
        state.phase = RlLearnerUpdatePhase::CommitPending;

        let checkpoint = self.build_checkpoint(&state, &update_result.backend_state_reference)?;
        self.authorize(
            SensitiveActionKind::WriteArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(checkpoint.record.checkpoint_id.clone()),
        )?;
        let session = self.session.as_ref().expect("session ensured");
        if let Err(error) = self.backend.write_checkpoint(session, &checkpoint) {
            let message = error.to_string();
            state.phase = RlLearnerUpdatePhase::Interrupted;
            state.interruption_reason = Some(message);
            self.active_update = Some(state);
            return Err(error);
        }

        state.durable_checkpoint_id = Some(checkpoint.record.checkpoint_id.clone());
        self.metrics.checkpoints_written += 1;

        let commit = self.build_commit(&state, &checkpoint)?;
        self.metrics.updates_committed += 1;

        let publication = self.build_publication(&state, &commit, &checkpoint);

        self.checkpoint = Some(checkpoint);
        self.commit = Some(commit);
        self.publication = Some(publication);
        state.phase = if self.contract.publication.publish_after_commit {
            RlLearnerUpdatePhase::PublishPending
        } else {
            RlLearnerUpdatePhase::Published
        };
        self.active_update = Some(state);

        if self.contract.publication.publish_after_commit {
            self.finish_publication()
        } else {
            Ok(self.current_report())
        }
    }

    fn finish_publication(&mut self) -> Result<RlUpdateReport, RlRuntimeError> {
        self.ensure_session()?;
        let session = self.session.as_ref().expect("session ensured");
        let publication = self
            .publication
            .clone()
            .expect("publication should exist for publish pending");
        if let Err(error) = self.backend.publish_policy(session, &publication) {
            let message = error.to_string();
            if let Some(active) = self.active_update.as_mut() {
                active.phase = RlLearnerUpdatePhase::PublishPending;
                active.interruption_reason = Some(message);
            }
            return Err(error);
        }

        if let Some(active) = self.active_update.as_mut() {
            active.phase = RlLearnerUpdatePhase::Published;
            active.interruption_reason = None;
        }
        self.metrics.updates_published += 1;
        self.contract.learner_policy = publication.policy.clone();
        self.contract.target_policy_sequence = publication.policy.sequence + 1;
        Ok(self.current_report())
    }

    fn ensure_session(&mut self) -> Result<(), RlRuntimeError> {
        if self.session.is_some() {
            return Ok(());
        }

        let session = self.backend.start_session(&BackendStartRequest {
            identity: self.identity.clone(),
            config: self.config,
        })?;
        if let Some(checkpoint) = self.checkpoint.clone() {
            if !checkpoint_layout_is_compatible(
                checkpoint.record.parallelism_layout.as_ref(),
                checkpoint.record.restore_compatibility.as_ref(),
                &self.identity.assignment,
            ) {
                return Err(RlRuntimeError::ResumeCheckpointMismatch);
            }
            self.authorize(
                SensitiveActionKind::ReadArtifact,
                Some(SecuredResourceKind::Checkpoint),
                Some(checkpoint.record.checkpoint_id.clone()),
            )?;
            let target_parallelism_layout = learner_parallelism_layout(&self.identity.assignment)
                .unwrap_or_else(shared::ParallelismLayout::single_process);
            plan_restore(&RestorePlanRequest {
                checkpoint: shared::CheckpointRecord {
                    checkpoint_id: checkpoint.record.checkpoint_id.clone(),
                    job_id: checkpoint.record.job_id.clone(),
                    model_version_id: checkpoint.record.model_version_id.clone(),
                    adapter_version_id: checkpoint.record.adapter_version_id.clone(),
                    workload_kind: checkpoint.record.workload_kind,
                    step: checkpoint.committed_step,
                    global_sample_count: checkpoint.applied_replay_trace_ids.len() as u64,
                    size_bytes: checkpoint.record.size_bytes,
                    storage_uri: checkpoint.record.storage_uri.clone(),
                    content_hash: checkpoint.record.content_hash.clone(),
                    artifact_manifest_id: checkpoint.record.artifact_manifest_id.clone(),
                    storage_tier: checkpoint
                        .record
                        .storage_tier
                        .as_deref()
                        .map(parse_artifact_tier)
                        .transpose()
                        .map_err(model_io_error)?,
                    parallelism_layout: checkpoint.record.parallelism_layout.clone(),
                    restore_compatibility: checkpoint.record.restore_compatibility.clone(),
                    created_at: checkpoint.record.created_at.clone(),
                },
                manifest: checkpoint.artifact_manifest.clone(),
                target_device_id: self.identity.assignment.device_id.clone(),
                target_role: shared::RestoreTargetKind::Learner,
                target_parallelism_layout,
                preferred_source_tier: ArtifactTier::Hot,
                require_integrity_verification: true,
                session_id: Some(session.session_id.clone()),
                started_at: now_rfc3339()?,
            })
            .map_err(model_io_error)?;
            self.backend.restore_checkpoint(&session, &checkpoint)?;
        }
        self.session = Some(session);
        Ok(())
    }

    fn build_checkpoint(
        &self,
        state: &RlLearnerUpdateState,
        backend_state_reference: &str,
    ) -> Result<RlLearnerCheckpoint, RlRuntimeError> {
        let committed_step = state
            .committed_step
            .expect("commit pending state should include a committed step");
        let created_at = now_rfc3339()?;
        let checkpoint_id = format!("{}-rl-ckpt-{:06}", self.identity.job.job_id, committed_step);
        let parallelism_layout = learner_parallelism_layout(&self.identity.assignment)
            .unwrap_or_else(shared::ParallelismLayout::single_process);
        let record = PersistedCheckpointRecord {
            checkpoint_id: checkpoint_id.clone(),
            job_id: self.identity.job.job_id.clone(),
            session_id: self.identity.assignment.active_segment.session_id.clone(),
            model_version_id: self.identity.job.model_version_id.clone(),
            adapter_version_id: self.contract.learner_policy.adapter_version_id.clone(),
            workload_kind: self.identity.job.workload_kind,
            role: RoleKind::Learner,
            state_sequence_position: u32::try_from(state.target_policy_sequence).ok(),
            size_bytes: checkpoint_size_bytes(
                &state.applied_replay_trace_ids,
                &self.replay_catalog,
            ),
            content_hash: format!(
                "sha256:{}:{}:{}",
                checkpoint_id,
                committed_step,
                state.applied_replay_trace_ids.join(",")
            ),
            storage_uri: format!(
                "s3://{}/checkpoints/{}",
                self.identity.job.network_id, checkpoint_id
            ),
            artifact_manifest_id: None,
            storage_tier: Some("hot".to_string()),
            checksum_algorithm: Some("sha256".to_string()),
            parallelism_layout: Some(parallelism_layout),
            restore_compatibility: Some(CheckpointRestoreCompatibility::fixed_layout_only()),
            created_at: created_at.clone(),
        };
        let checkpoint_record = shared::CheckpointRecord {
            checkpoint_id: checkpoint_id.clone(),
            job_id: self.identity.job.job_id.clone(),
            model_version_id: self.identity.job.model_version_id.clone(),
            adapter_version_id: self.contract.learner_policy.adapter_version_id.clone(),
            workload_kind: self.identity.job.workload_kind,
            step: committed_step,
            global_sample_count: state.applied_replay_trace_ids.len() as u64,
            size_bytes: record.size_bytes,
            storage_uri: record.storage_uri.clone(),
            content_hash: record.content_hash.clone(),
            artifact_manifest_id: record.artifact_manifest_id.clone(),
            storage_tier: Some(ArtifactTier::Hot),
            parallelism_layout: record.parallelism_layout.clone(),
            restore_compatibility: record.restore_compatibility.clone(),
            created_at: created_at.clone(),
        };
        let materialization = materialize_checkpoint(&CheckpointMaterializationRequest {
            checkpoint: checkpoint_record,
            created_by_device_id: self.identity.assignment.device_id.clone(),
            role: RoleKind::Learner,
            source_tier: ArtifactTier::Hot,
            target_tier: ArtifactTier::Warm,
            chunk_size_bytes: 4_096,
            resumable: true,
            retention_class: shared::RetentionClass::Job,
            keep_hot_until: Some(created_at.clone()),
            keep_warm_until: None,
            delete_after: self.identity.job.updated_at.clone(),
            components: rl_checkpoint_components(
                &self.identity.job.network_id,
                &checkpoint_id,
                state.target_policy_sequence,
                state.applied_replay_trace_ids.len() as u64,
            ),
        })
        .map_err(model_io_error)?;
        let publication = CheckpointPublicationRecord {
            publication_id: format!("{checkpoint_id}-publication"),
            checkpoint_id: checkpoint_id.clone(),
            device_id: self.identity.assignment.device_id.clone(),
            network_id: self.identity.job.network_id.clone(),
            status: "published".to_string(),
            publication_uri: Some(format!("checkpoint-publication://{checkpoint_id}")),
            publication_tier: Some("hot".to_string()),
            created_at,
        };

        Ok(RlLearnerCheckpoint {
            record: PersistedCheckpointRecord {
                artifact_manifest_id: Some(materialization.manifest.manifest_id.clone()),
                storage_tier: Some("warm".to_string()),
                ..record
            },
            publication,
            artifact_manifest: materialization.manifest,
            tier_locations: materialization.tier_locations,
            optimizer_state_shards: materialization.optimizer_shards,
            backend_state_reference: backend_state_reference.to_string(),
            committed_step,
            policy_sequence: state.target_policy_sequence,
            admitted_replay_trace_ids: state.admitted_replay_trace_ids.clone(),
            applied_replay_trace_ids: state.applied_replay_trace_ids.clone(),
        })
    }

    fn build_commit(
        &self,
        state: &RlLearnerUpdateState,
        checkpoint: &RlLearnerCheckpoint,
    ) -> Result<RlLearnerCommitRecord, RlRuntimeError> {
        Ok(RlLearnerCommitRecord {
            commit_id: format!("{}-commit", state.update_id),
            update_id: state.update_id.clone(),
            job_id: self.identity.job.job_id.clone(),
            checkpoint_id: checkpoint.record.checkpoint_id.clone(),
            base_policy_publication_id: state.base_policy.publication_id.clone(),
            target_policy_sequence: state.target_policy_sequence,
            committed_step: checkpoint.committed_step,
            replay_trace_ids: checkpoint.applied_replay_trace_ids.clone(),
            committed_at: now_rfc3339()?,
        })
    }

    fn build_publication(
        &self,
        state: &RlLearnerUpdateState,
        commit: &RlLearnerCommitRecord,
        checkpoint: &RlLearnerCheckpoint,
    ) -> RlPolicyPublicationRecord {
        let policy = RlPolicyVersion {
            publication_id: format!(
                "{}-policy-pub-{:06}",
                self.identity.job.job_id, state.target_policy_sequence
            ),
            model_version_id: self.identity.job.model_version_id.clone(),
            adapter_version_id: self.contract.learner_policy.adapter_version_id.clone(),
            sequence: state.target_policy_sequence,
            published_at: now_rfc3339().unwrap_or_else(|_| self.identity.job.updated_at.clone()),
        };

        RlPolicyPublicationRecord {
            publication_id: policy.publication_id.clone(),
            commit_id: commit.commit_id.clone(),
            job_id: self.identity.job.job_id.clone(),
            checkpoint_id: checkpoint.record.checkpoint_id.clone(),
            policy,
            replay_trace_ids: checkpoint.applied_replay_trace_ids.clone(),
            published_at: now_rfc3339().unwrap_or_else(|_| self.identity.job.updated_at.clone()),
        }
    }

    fn replays_for_ids(
        &self,
        replay_trace_ids: &[String],
    ) -> Result<Vec<ReplayTrace>, RlRuntimeError> {
        replay_trace_ids
            .iter()
            .map(|replay_trace_id| {
                self.replay_catalog
                    .get(replay_trace_id)
                    .cloned()
                    .ok_or_else(|| RlRuntimeError::UnknownReplayTrace(replay_trace_id.clone()))
            })
            .collect()
    }

    fn current_report(&self) -> RlUpdateReport {
        let summary = summarize_rl_actor_version_skew(&self.contract, &self.actor_states);
        let status = RlLearnerStatusSnapshot {
            job_id: self.identity.job.job_id.clone(),
            policy_mode: self.contract.policy_mode,
            learner_policy_sequence: self.contract.learner_policy.sequence,
            target_policy_sequence: self
                .active_update
                .as_ref()
                .map(|state| state.target_policy_sequence)
                .unwrap_or(self.contract.target_policy_sequence),
            max_actor_policy_lag: summary.max_policy_lag,
            healthy_actor_count: summary.healthy_actor_count,
            draining_actor_count: summary.draining_actor_count,
            lost_actor_count: summary.lost_actor_count,
            corrected_replay_count: self.active_admitted_lagged_replay_trace_ids.len() as u32,
            actors_exceeding_lag_budget: summary.actors_exceeding_budget,
            future_policy_actor_device_ids: summary.future_policy_actors,
            active_update_id: self
                .active_update
                .as_ref()
                .map(|state| state.update_id.clone()),
            active_phase: self.active_update.as_ref().map(|state| state.phase),
            blocked_reason: self.blocked_reason,
        };

        RlUpdateReport {
            status,
            update_state: self.active_update.clone(),
            blocked_reason: self.blocked_reason,
            admitted_replay_trace_ids: self.active_admitted_replay_trace_ids.clone(),
            admitted_lagged_replay_trace_ids: self.active_admitted_lagged_replay_trace_ids.clone(),
            rejected_replay_trace_ids: self.active_rejected_replay_trace_ids.clone(),
            policy_lag_rejected_replay_trace_ids: self
                .active_policy_lag_rejected_replay_trace_ids
                .clone(),
            checkpoint: self.checkpoint.clone(),
            commit: self.commit.clone(),
            publication: self.publication.clone(),
            metrics: self.metrics.clone(),
            security_audits: self.security_audits.clone(),
        }
    }

    fn authorize(
        &mut self,
        action: SensitiveActionKind,
        resource_kind: Option<SecuredResourceKind>,
        resource_id: Option<String>,
    ) -> Result<(), RlRuntimeError> {
        let request = AuthorizationRequest {
            request_id: format!(
                "{}-{:?}-{}",
                self.identity.job.job_id,
                action,
                resource_id.clone().unwrap_or_else(|| "runtime".to_string())
            ),
            network_id: self.identity.assignment.network_id.clone(),
            principal_device_id: Some(self.identity.assignment.device_id.clone()),
            principal_user_id: None,
            action,
            role: Some(self.identity.assignment.role),
            workload_kind: Some(self.identity.job.workload_kind),
            resource_kind,
            resource_id,
            target_device_id: None,
        };
        let decision = authorize_runtime_request(&self.security, &request);
        self.security_audits.push(SensitiveActionAuditEvent {
            audit_id: format!("audit-{}", request.request_id),
            network_id: request.network_id.clone(),
            action,
            status: decision.status,
            principal_device_id: request.principal_device_id.clone(),
            principal_user_id: None,
            role: request.role,
            workload_kind: request.workload_kind,
            resource_kind: request.resource_kind,
            resource_id: request.resource_id.clone(),
            target_device_id: None,
            policy_ids: decision.policy_ids.clone(),
            occurred_at: now_rfc3339()?,
            detail: decision
                .denied_reason
                .map(|reason| format!("{reason:?}"))
                .or_else(|| Some("allowed".to_string())),
        });
        match decision.status {
            AuthorizationStatus::Allowed => Ok(()),
            AuthorizationStatus::Denied => Err(RlRuntimeError::SecurityDenied {
                action,
                reason: decision
                    .denied_reason
                    .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
            }),
        }
    }
}

fn validate_runtime_inputs(
    seed: &RlRuntimeSeed,
    config: RlRuntimeConfig,
) -> Result<(), RlRuntimeError> {
    if seed.job.workload_kind != WorkloadKind::RlLearn
        || seed.contract.workload_kind != WorkloadKind::RlLearn
    {
        return Err(RlRuntimeError::UnsupportedWorkload(seed.job.workload_kind));
    }
    if seed.assignment.workload_kind != seed.job.workload_kind {
        return Err(RlRuntimeError::AssignmentWorkloadMismatch);
    }
    if seed.assignment.role != RoleKind::Learner {
        return Err(RlRuntimeError::AssignmentRoleMismatch);
    }
    if seed.contract.job_id != seed.job.job_id {
        return Err(RlRuntimeError::ContractJobMismatch);
    }
    let claim_decision = authorize_runtime_request(
        &seed.security,
        &AuthorizationRequest {
            request_id: format!("{}-claim-role", seed.job.job_id),
            network_id: seed.assignment.network_id.clone(),
            principal_device_id: Some(seed.assignment.device_id.clone()),
            principal_user_id: None,
            action: SensitiveActionKind::ClaimRole,
            role: Some(seed.assignment.role),
            workload_kind: Some(seed.job.workload_kind),
            resource_kind: None,
            resource_id: None,
            target_device_id: None,
        },
    );
    if claim_decision.status == AuthorizationStatus::Denied {
        return Err(RlRuntimeError::SecurityDenied {
            action: SensitiveActionKind::ClaimRole,
            reason: claim_decision
                .denied_reason
                .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
        });
    }
    validate_replay_bindings(seed)?;
    validate_provider_support(&seed.assignment)?;
    config.validate()?;
    Ok(())
}

fn derive_runtime_seed_from_persisted_replay_state(
    seed: RlPersistedReplaySeed,
) -> Result<RlRuntimeSeed, RlRuntimeError> {
    let observed_at = OffsetDateTime::parse(&seed.observed_at, &Rfc3339).map_err(|error| {
        RlRuntimeError::InvalidReplayTimestamp(format!(
            "failed to parse replay observation timestamp {}: {error}",
            seed.observed_at
        ))
    })?;
    let traces_by_id = seed
        .replay_traces
        .iter()
        .map(|trace| (trace.replay_trace_id.as_str(), trace))
        .collect::<BTreeMap<_, _>>();

    let mut replay_catalog = Vec::new();
    let mut replay_candidates = Vec::new();

    for replay_trace_id in &seed.assignment.active_segment.replay_trace_ids {
        let trace = traces_by_id
            .get(replay_trace_id.as_str())
            .ok_or_else(|| RlRuntimeError::UnknownReplayTrace(replay_trace_id.clone()))?;
        let ingestion = latest_replay_ingestion(&seed.replay_ingestions, replay_trace_id)
            .ok_or_else(|| RlRuntimeError::MissingReplayIngestion {
                replay_trace_id: replay_trace_id.clone(),
            })?;
        let index =
            latest_replay_index(&seed.replay_indexes, replay_trace_id).ok_or_else(|| {
                RlRuntimeError::MissingReplayIndex {
                    replay_trace_id: replay_trace_id.clone(),
                }
            })?;

        if ingestion.state != ReplayTraceState::Ready
            || ingestion.integrity_status != ReplayIntegrityStatus::Verified
        {
            return Err(RlRuntimeError::ReplayIngestionNotReady {
                replay_trace_id: replay_trace_id.clone(),
                state: format!("{:?}/{:?}", ingestion.state, ingestion.integrity_status),
            });
        }
        if index.state != ReplayTraceState::Ready
            || index.integrity_status != ReplayIntegrityStatus::Verified
        {
            return Err(RlRuntimeError::ReplayIndexNotReady {
                replay_trace_id: replay_trace_id.clone(),
                state: format!("{:?}/{:?}", index.state, index.integrity_status),
            });
        }
        validate_persisted_replay_alignment(trace, ingestion, index)?;

        let actor_binding = seed
            .replay_actor_bindings
            .get(replay_trace_id)
            .cloned()
            .ok_or_else(|| RlRuntimeError::MissingReplayActorBinding {
                replay_trace_id: replay_trace_id.clone(),
            })?;
        let created_at = OffsetDateTime::parse(&trace.created_at, &Rfc3339).map_err(|error| {
            RlRuntimeError::InvalidReplayTimestamp(format!(
                "failed to parse replay trace timestamp {} for {}: {error}",
                trace.created_at, replay_trace_id
            ))
        })?;
        let trace_age_seconds = observed_at
            .unix_timestamp()
            .saturating_sub(created_at.unix_timestamp())
            .max(0) as u64;

        replay_catalog.push((*trace).clone());
        replay_candidates.push(shared::RlReplayCandidate {
            replay_trace: (*trace).clone(),
            actor_policy: actor_binding.policy.clone(),
            actor_status: actor_binding.status,
            trace_age_seconds: Some(trace_age_seconds),
        });
    }

    Ok(RlRuntimeSeed {
        job: seed.job,
        assignment: seed.assignment,
        contract: seed.contract,
        replay_catalog,
        replay_candidates,
        actor_states: seed.actor_states,
        security: seed.security,
    })
}

fn validate_replay_bindings(seed: &RlRuntimeSeed) -> Result<(), RlRuntimeError> {
    let job_replays: BTreeSet<_> = seed.job.replay_trace_ids.iter().cloned().collect();
    let segment_replays: BTreeSet<_> = seed
        .assignment
        .active_segment
        .replay_trace_ids
        .iter()
        .cloned()
        .collect();
    let candidate_replays: BTreeSet<_> = seed
        .replay_candidates
        .iter()
        .map(|candidate| candidate.replay_trace.replay_trace_id.clone())
        .collect();
    let catalog_replays: BTreeSet<_> = seed
        .replay_catalog
        .iter()
        .map(|trace| trace.replay_trace_id.clone())
        .collect();

    if !job_replays.is_empty() && job_replays != candidate_replays {
        return Err(RlRuntimeError::AssignmentReplayMismatch);
    }
    if !segment_replays.is_empty() && segment_replays != candidate_replays {
        return Err(RlRuntimeError::AssignmentReplayMismatch);
    }
    if catalog_replays != candidate_replays {
        return Err(RlRuntimeError::AssignmentReplayMismatch);
    }
    for replay_trace_id in &candidate_replays {
        let decision = authorize_runtime_request(
            &seed.security,
            &AuthorizationRequest {
                request_id: format!("{}-replay-{}", seed.job.job_id, replay_trace_id),
                network_id: seed.assignment.network_id.clone(),
                principal_device_id: Some(seed.assignment.device_id.clone()),
                principal_user_id: None,
                action: SensitiveActionKind::ReadReplayTrace,
                role: Some(seed.assignment.role),
                workload_kind: Some(seed.job.workload_kind),
                resource_kind: Some(SecuredResourceKind::ReplayTrace),
                resource_id: Some(replay_trace_id.clone()),
                target_device_id: None,
            },
        );
        if decision.status == AuthorizationStatus::Denied {
            return Err(RlRuntimeError::SecurityDenied {
                action: SensitiveActionKind::ReadReplayTrace,
                reason: decision
                    .denied_reason
                    .unwrap_or(AuthorizationDeniedReason::ReplayAccessDenied),
            });
        }
    }
    Ok(())
}

fn latest_replay_ingestion<'a>(
    ingestions: &'a [ReplayTraceIngestionRecord],
    replay_trace_id: &str,
) -> Option<&'a ReplayTraceIngestionRecord> {
    ingestions
        .iter()
        .filter(|record| record.replay_trace_id == replay_trace_id)
        .max_by(|left, right| left.updated_at.cmp(&right.updated_at))
}

fn latest_replay_index<'a>(
    indexes: &'a [ReplayTraceIndexRecord],
    replay_trace_id: &str,
) -> Option<&'a ReplayTraceIndexRecord> {
    indexes
        .iter()
        .filter(|record| record.replay_trace_id == replay_trace_id)
        .max_by(|left, right| left.created_at.cmp(&right.created_at))
}

fn validate_persisted_replay_alignment(
    trace: &ReplayTrace,
    ingestion: &ReplayTraceIngestionRecord,
    index: &ReplayTraceIndexRecord,
) -> Result<(), RlRuntimeError> {
    if ingestion.content_hash != trace.content_hash
        || ingestion.sample_count != trace.sample_count
        || ingestion.token_count != trace.token_count
        || ingestion.actor_model_version_id != trace.actor_model_version_id
        || ingestion.reference_model_version_id != trace.reference_model_version_id
        || ingestion.reward_model_version_id != trace.reward_model_version_id
    {
        return Err(RlRuntimeError::Backend(format!(
            "persisted replay ingestion drift detected for {}",
            trace.replay_trace_id
        )));
    }

    if index.content_hash != trace.content_hash
        || index.sample_count != trace.sample_count
        || index.token_count != trace.token_count
        || index.actor_model_version_id != trace.actor_model_version_id
        || index.reference_model_version_id != trace.reference_model_version_id
        || index.reward_model_version_id != trace.reward_model_version_id
    {
        return Err(RlRuntimeError::Backend(format!(
            "persisted replay index drift detected for {}",
            trace.replay_trace_id
        )));
    }

    Ok(())
}

fn validate_provider_support(assignment: &RoleAssignment) -> Result<(), RlRuntimeError> {
    let role_group = assignment
        .execution_plan
        .role_groups
        .iter()
        .find(|group| group.group_id == assignment.active_segment.role_group_id)
        .ok_or_else(|| {
            RlRuntimeError::Backend("missing learner role group in execution plan".to_string())
        })?;
    let member = role_group
        .members
        .iter()
        .find(|member| member.device_id == assignment.device_id)
        .ok_or_else(|| {
            RlRuntimeError::Backend("missing learner device in role group".to_string())
        })?;
    if !member.backend_contract.supports_rl_training {
        return Err(RlRuntimeError::UnsupportedProvider {
            provider: member.backend_contract.provider.as_str().to_string(),
        });
    }
    Ok(())
}

fn replace_device_in_assignment(
    assignment: &mut RoleAssignment,
    previous_device_id: &str,
    replacement_device_id: &str,
) {
    if assignment.device_id == previous_device_id {
        assignment.device_id = replacement_device_id.to_string();
    }

    for device_id in &mut assignment.active_segment.participant_device_ids {
        if device_id == previous_device_id {
            *device_id = replacement_device_id.to_string();
        }
    }

    for segment in &mut assignment.execution_plan.segments {
        for device_id in &mut segment.participant_device_ids {
            if device_id == previous_device_id {
                *device_id = replacement_device_id.to_string();
            }
        }
    }

    for group in &mut assignment.execution_plan.role_groups {
        for member in &mut group.members {
            if member.device_id == previous_device_id {
                member.device_id = replacement_device_id.to_string();
            }
        }
    }
}

fn resolve_blocked_reason(
    rejected_reasons: &[shared::RlReplayRejectReason],
    replay_candidates: &[shared::RlReplayCandidate],
) -> RlLearnerBlockedReason {
    if replay_candidates
        .iter()
        .all(|candidate| candidate.actor_status != RlActorStatus::Healthy)
    {
        return RlLearnerBlockedReason::ActorUnavailable;
    }
    if rejected_reasons.iter().any(|reason| {
        matches!(
            reason,
            shared::RlReplayRejectReason::PolicyLagExceeded
                | shared::RlReplayRejectReason::FuturePolicy
        )
    }) {
        return RlLearnerBlockedReason::PolicyLagExceeded;
    }
    if rejected_reasons
        .iter()
        .any(|reason| matches!(reason, shared::RlReplayRejectReason::ActorUnavailable))
    {
        return RlLearnerBlockedReason::ActorUnavailable;
    }
    RlLearnerBlockedReason::ReplayUnavailable
}

fn resolve_mode_blocked_reason(
    contract: &RlLearnWorkloadContract,
    actor_states: &[RlActorVersionState],
    admitted_replay_trace_ids: &[String],
    replay_candidates: &[shared::RlReplayCandidate],
) -> Option<RlLearnerBlockedReason> {
    let actor_summary = summarize_rl_actor_version_skew(contract, actor_states);
    if actor_summary.healthy_actor_count == 0 {
        return Some(RlLearnerBlockedReason::ActorUnavailable);
    }

    if contract.policy_mode != shared::RlLearnerPolicyMode::Hybrid {
        return None;
    }

    let learner_sequence = contract.learner_policy.sequence;
    let admitted_current_policy = admitted_replay_trace_ids.iter().any(|replay_trace_id| {
        replay_candidates.iter().any(|candidate| {
            candidate.replay_trace.replay_trace_id == *replay_trace_id
                && candidate.actor_policy.sequence == learner_sequence
        })
    });

    if admitted_current_policy {
        return None;
    }

    if replay_candidates.iter().any(|candidate| {
        candidate.actor_status == RlActorStatus::Healthy
            && candidate.actor_policy.sequence == learner_sequence
    }) {
        return Some(RlLearnerBlockedReason::ReplayUnavailable);
    }

    Some(RlLearnerBlockedReason::PolicyLagExceeded)
}

fn checkpoint_size_bytes(
    replay_trace_ids: &[String],
    replay_catalog: &BTreeMap<String, ReplayTrace>,
) -> u64 {
    replay_trace_ids
        .iter()
        .filter_map(|replay_trace_id| replay_catalog.get(replay_trace_id))
        .map(|trace| trace.sample_count.saturating_mul(128))
        .sum()
}

fn now_rfc3339() -> Result<String, RlRuntimeError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| RlRuntimeError::Backend(error.to_string()))
}

fn model_io_error(error: artifact::ModelIoError) -> RlRuntimeError {
    RlRuntimeError::Backend(format!("model-io planning failed: {error:?}"))
}

fn parse_artifact_tier(value: &str) -> Result<ArtifactTier, artifact::ModelIoError> {
    match value {
        "hot" => Ok(ArtifactTier::Hot),
        "warm" => Ok(ArtifactTier::Warm),
        "cold" => Ok(ArtifactTier::Cold),
        _ => Err(artifact::ModelIoError::MissingTierLocation {
            tier: ArtifactTier::Hot,
        }),
    }
}

fn rl_checkpoint_components(
    network_id: &str,
    checkpoint_id: &str,
    policy_sequence: u64,
    replay_count: u64,
) -> Vec<TrainerStateComponent> {
    let checkpoint_root = format!("s3://{network_id}/checkpoints/{checkpoint_id}");
    vec![
        TrainerStateComponent {
            component_id: "policy_state".to_string(),
            artifact_kind: ArtifactKind::ModelCheckpoint,
            format: ArtifactFormat::Safetensors,
            role: Some(RoleKind::Learner),
            shard_key: Some("rank-0".to_string()),
            size_bytes: 8_192 + policy_sequence.saturating_mul(64),
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:policy"),
            },
            storage_uri: format!("{checkpoint_root}/policy.safetensors"),
        },
        TrainerStateComponent {
            component_id: "optimizer-rank-0".to_string(),
            artifact_kind: ArtifactKind::OptimizerStateShard,
            format: ArtifactFormat::Npz,
            role: Some(RoleKind::Learner),
            shard_key: Some("rank-0".to_string()),
            size_bytes: 4_096 + replay_count.saturating_mul(128),
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:optimizer"),
            },
            storage_uri: format!("{checkpoint_root}/optimizer-rank-0.npz"),
        },
        TrainerStateComponent {
            component_id: "replay-bindings".to_string(),
            artifact_kind: ArtifactKind::ReplayTraceBundle,
            format: ArtifactFormat::Jsonl,
            role: None,
            shard_key: None,
            size_bytes: 1_024 + replay_count.saturating_mul(96),
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:replay-bindings"),
            },
            storage_uri: format!("{checkpoint_root}/replay-bindings.json"),
        },
    ]
}
