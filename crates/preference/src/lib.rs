use artifact::{materialize_checkpoint, CheckpointMaterializationRequest, TrainerStateComponent};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

pub mod backend;
pub mod runtime;
pub mod types;

use shared::{
    authorize_runtime_request, ArtifactAccessPolicyRecord, ArtifactFormat, ArtifactKind,
    ArtifactManifestRecord, ArtifactTier, ArtifactTierLocationRecord, AuthorizationDeniedReason,
    AuthorizationRequest, AuthorizationStatus, CheckpointRecord, CheckpointRestoreCompatibility,
    DataLeaseState, DatasetProgressCursorRecord, DatasetShard, DatasetShardLeaseRecord,
    EvaluationResult, IntegrityAlgorithm, OptimizerStateShardRecord, PreferenceOptimizationMethod,
    PreferenceShard, PreferenceShardSourceKind, PreferenceVersionBinding, PreferenceWindowContract,
    PreferenceWorkloadContract, ReplayIntegrityStatus, ReplayTrace, ReplayTraceIndexRecord,
    ReplayTraceIngestionRecord, ReplayTraceState, RoleKind, RolePermissionPolicyRecord,
    RuntimeFamily, RuntimeMode, RuntimeOwnershipMode, RuntimeSecuritySnapshot, SecuredResourceKind,
    SensitiveActionAuditEvent, SensitiveActionKind, TrainingJob, WorkerTrustRecord, WorkloadKind,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreferenceRuntimeError {
    InvalidContract(String),
    InvalidJob(String),
    SecurityDenied {
        action: SensitiveActionKind,
        reason: AuthorizationDeniedReason,
    },
    MissingPersistedDatasetShard {
        dataset_shard_id: String,
    },
    MissingDatasetLease {
        dataset_shard_id: String,
    },
    DatasetLeaseOwnerMismatch {
        dataset_shard_id: String,
        expected_device_id: String,
        actual_device_id: String,
    },
    DatasetLeaseAssignmentMismatch {
        dataset_shard_id: String,
        expected_assignment_id: String,
        actual_assignment_id: String,
    },
    InvalidDatasetLeaseState {
        dataset_shard_id: String,
        state: DataLeaseState,
    },
    MissingDatasetCursor {
        cursor_id: String,
        dataset_shard_id: String,
    },
    DatasetCursorOwnerMismatch {
        cursor_id: String,
        expected_device_id: String,
        actual_device_id: String,
    },
    DatasetCursorAssignmentMismatch {
        cursor_id: String,
        expected_assignment_id: String,
        actual_assignment_id: String,
    },
    MissingReplayTrace {
        replay_trace_id: String,
    },
    MissingReplayIngestion {
        replay_trace_id: String,
    },
    MissingReplayIndex {
        replay_trace_id: String,
    },
    ReplayIngestionNotReady {
        replay_trace_id: String,
        state: ReplayTraceState,
        integrity_status: ReplayIntegrityStatus,
    },
    ReplayIndexNotReady {
        replay_trace_id: String,
        state: ReplayTraceState,
        integrity_status: ReplayIntegrityStatus,
    },
    ReplayContentHashMismatch {
        replay_trace_id: String,
        trace_hash: String,
        persisted_hash: String,
    },
    StalePolicyVersion {
        expected_publication_id: String,
        observed_publication_id: String,
    },
    StaleReferenceVersion {
        expected_publication_id: String,
        observed_publication_id: String,
    },
    OnlineBatchSkew {
        sequence_number: u32,
        min_pairs: u64,
        max_pairs: u64,
        allowed_skew: u32,
    },
    CheckpointMismatch(String),
    Backend(String),
    MissingWindowBatch {
        window_id: String,
    },
    WindowBatchPairCountMismatch {
        window_id: String,
        expected_pairs: u32,
        actual_pairs: u32,
    },
    InvalidCheckpointReference(String),
    WindowOrderViolation {
        expected_window_id: String,
        observed_window_id: String,
    },
    UnknownWindow(String),
    SessionComplete,
}

impl std::fmt::Display for PreferenceRuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidContract(message) | Self::InvalidJob(message) => write!(f, "{message}"),
            Self::SecurityDenied { action, reason } => {
                write!(f, "preference security denied {:?}: {:?}", action, reason)
            }
            Self::MissingPersistedDatasetShard { dataset_shard_id } => write!(
                f,
                "persisted dataset shard {dataset_shard_id} is missing"
            ),
            Self::MissingDatasetLease { dataset_shard_id } => {
                write!(f, "dataset shard {dataset_shard_id} is missing a persisted lease")
            }
            Self::DatasetLeaseOwnerMismatch {
                dataset_shard_id,
                expected_device_id,
                actual_device_id,
            } => write!(
                f,
                "dataset shard {dataset_shard_id} lease belongs to {actual_device_id}, expected {expected_device_id}"
            ),
            Self::DatasetLeaseAssignmentMismatch {
                dataset_shard_id,
                expected_assignment_id,
                actual_assignment_id,
            } => write!(
                f,
                "dataset shard {dataset_shard_id} lease belongs to assignment {actual_assignment_id}, expected {expected_assignment_id}"
            ),
            Self::InvalidDatasetLeaseState {
                dataset_shard_id,
                state,
            } => write!(
                f,
                "dataset shard {dataset_shard_id} is in invalid lease state {:?}",
                state
            ),
            Self::MissingDatasetCursor {
                cursor_id,
                dataset_shard_id,
            } => write!(
                f,
                "dataset cursor {cursor_id} for shard {dataset_shard_id} is missing"
            ),
            Self::DatasetCursorOwnerMismatch {
                cursor_id,
                expected_device_id,
                actual_device_id,
            } => write!(
                f,
                "dataset cursor {cursor_id} belongs to {actual_device_id}, expected {expected_device_id}"
            ),
            Self::DatasetCursorAssignmentMismatch {
                cursor_id,
                expected_assignment_id,
                actual_assignment_id,
            } => write!(
                f,
                "dataset cursor {cursor_id} belongs to assignment {actual_assignment_id}, expected {expected_assignment_id}"
            ),
            Self::MissingReplayTrace { replay_trace_id } => {
                write!(f, "persisted replay trace {replay_trace_id} is missing")
            }
            Self::MissingReplayIngestion { replay_trace_id } => {
                write!(f, "replay trace {replay_trace_id} is missing ingestion state")
            }
            Self::MissingReplayIndex { replay_trace_id } => {
                write!(f, "replay trace {replay_trace_id} is missing index state")
            }
            Self::ReplayIngestionNotReady {
                replay_trace_id,
                state,
                integrity_status,
            } => write!(
                f,
                "replay trace {replay_trace_id} ingestion is {:?}/{:?}",
                state, integrity_status
            ),
            Self::ReplayIndexNotReady {
                replay_trace_id,
                state,
                integrity_status,
            } => write!(
                f,
                "replay trace {replay_trace_id} index is {:?}/{:?}",
                state, integrity_status
            ),
            Self::ReplayContentHashMismatch {
                replay_trace_id,
                trace_hash,
                persisted_hash,
            } => write!(
                f,
                "replay trace {replay_trace_id} content hash {trace_hash} does not match persisted state {persisted_hash}"
            ),
            Self::StalePolicyVersion {
                expected_publication_id,
                observed_publication_id,
            } => write!(
                f,
                "policy publication changed from {expected_publication_id} to {observed_publication_id}"
            ),
            Self::StaleReferenceVersion {
                expected_publication_id,
                observed_publication_id,
            } => write!(
                f,
                "reference publication changed from {expected_publication_id} to {observed_publication_id}"
            ),
            Self::OnlineBatchSkew {
                sequence_number,
                min_pairs,
                max_pairs,
                allowed_skew,
            } => write!(
                f,
                "online batch skew exceeded for sequence {sequence_number}: min={min_pairs}, max={max_pairs}, allowed={allowed_skew}"
            ),
            Self::CheckpointMismatch(message) => write!(f, "{message}"),
            Self::Backend(message) | Self::InvalidCheckpointReference(message) => {
                write!(f, "{message}")
            }
            Self::MissingWindowBatch { window_id } => {
                write!(f, "window batch {window_id} is missing")
            }
            Self::WindowBatchPairCountMismatch {
                window_id,
                expected_pairs,
                actual_pairs,
            } => write!(
                f,
                "window {window_id} expected {expected_pairs} pairs but source produced {actual_pairs}"
            ),
            Self::WindowOrderViolation {
                expected_window_id,
                observed_window_id,
            } => write!(
                f,
                "window order violation: expected {expected_window_id}, observed {observed_window_id}"
            ),
            Self::UnknownWindow(window_id) => write!(f, "unknown window {window_id}"),
            Self::SessionComplete => write!(f, "session already complete"),
        }
    }
}

impl std::error::Error for PreferenceRuntimeError {}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PublicationSnapshot {
    pub publication_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub generation: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceSessionSeed {
    pub job: TrainingJob,
    pub contract: PreferenceWorkloadContract,
    pub active_policy: PublicationSnapshot,
    pub active_reference: PublicationSnapshot,
    pub network_id: String,
    pub owner_device_id: String,
    pub role: RoleKind,
    pub security: RuntimeSecuritySnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferencePersistedInputSeed {
    pub seed: PreferenceSessionSeed,
    pub session_id: String,
    pub assignment_id: String,
    pub owner_device_id: String,
    #[serde(default)]
    pub dataset_shards: Vec<DatasetShard>,
    #[serde(default)]
    pub dataset_leases: Vec<DatasetShardLeaseRecord>,
    #[serde(default)]
    pub dataset_cursors: Vec<DatasetProgressCursorRecord>,
    #[serde(default)]
    pub replay_traces: Vec<ReplayTrace>,
    #[serde(default)]
    pub replay_ingestions: Vec<ReplayTraceIngestionRecord>,
    #[serde(default)]
    pub replay_indexes: Vec<ReplayTraceIndexRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreparedPreferenceStep {
    pub window: PreferenceWindowContract,
    pub binding: PreferenceVersionBinding,
    pub optimizer_step_on_commit: u64,
    pub source_kind: PreferenceShardSourceKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceWindowResult {
    pub window_id: String,
    pub pair_count: u32,
    pub chosen_wins: u32,
    pub loss_micros: u64,
    pub reward_margin_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferenceCheckpointState {
    pub binding_id: String,
    pub next_window_index: usize,
    pub windows_committed: u64,
    pub pairs_consumed: u64,
    pub optimizer_steps: u64,
    pub running_loss_micros: u128,
    pub running_margin_micros: i128,
    pub chosen_wins: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeCheckpoint {
    pub checkpoint_record: CheckpointRecord,
    pub artifact_manifest: ArtifactManifestRecord,
    #[serde(default)]
    pub tier_locations: Vec<ArtifactTierLocationRecord>,
    #[serde(default)]
    pub optimizer_state_shards: Vec<OptimizerStateShardRecord>,
    pub runtime_state: PreferenceCheckpointState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_state_reference: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EvaluationBundle {
    pub result: EvaluationResult,
    pub windows_committed: u64,
    pub pairs_evaluated: u64,
    pub mean_loss_micros: u64,
    pub mean_reward_margin_micros: i64,
    pub chosen_rate_micros: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CommitOutcome {
    pub optimizer_steps: u64,
    pub windows_committed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<RuntimeCheckpoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<EvaluationBundle>,
    pub session_complete: bool,
}

#[derive(Debug, Clone)]
pub struct PreferenceSession {
    seed: PreferenceSessionSeed,
    windows: Vec<PreferenceWindowContract>,
    shard_lookup: BTreeMap<String, PreferenceShard>,
    state: PreferenceCheckpointState,
    security_audits: Vec<SensitiveActionAuditEvent>,
}

impl PreferenceSession {
    pub fn open(seed: PreferenceSessionSeed) -> Result<Self, PreferenceRuntimeError> {
        validate_job(&seed.job, &seed.contract)?;
        seed.contract
            .validate()
            .map_err(PreferenceRuntimeError::InvalidContract)?;
        validate_binding(
            &seed.contract.version_binding,
            &seed.active_policy,
            &seed.active_reference,
        )?;
        let mut security_audits = Vec::new();
        validate_runtime_security(&seed, &mut security_audits)?;
        let windows = form_windows(&seed.contract)?;
        let shard_lookup = seed
            .contract
            .preference_shards
            .iter()
            .cloned()
            .map(|shard| (shard.preference_shard_id.clone(), shard))
            .collect();
        let binding_id = seed.contract.version_binding.binding_id.clone();

        Ok(Self {
            seed,
            windows,
            shard_lookup,
            state: PreferenceCheckpointState {
                binding_id,
                next_window_index: 0,
                windows_committed: 0,
                pairs_consumed: 0,
                optimizer_steps: 0,
                running_loss_micros: 0,
                running_margin_micros: 0,
                chosen_wins: 0,
            },
            security_audits,
        })
    }

    pub fn open_from_persisted_state(
        persisted: PreferencePersistedInputSeed,
    ) -> Result<Self, PreferenceRuntimeError> {
        validate_persisted_inputs(&persisted)?;
        Self::open(persisted.seed)
    }

    pub fn restore(
        seed: PreferenceSessionSeed,
        checkpoint: RuntimeCheckpoint,
    ) -> Result<Self, PreferenceRuntimeError> {
        let mut session = Self::open(seed)?;
        session.authorize(
            SensitiveActionKind::ReadArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(checkpoint.checkpoint_record.checkpoint_id.clone()),
        )?;
        if checkpoint.runtime_state.binding_id != session.seed.contract.version_binding.binding_id {
            return Err(PreferenceRuntimeError::CheckpointMismatch(
                "checkpoint binding_id does not match current preference binding".to_string(),
            ));
        }
        if checkpoint.runtime_state.next_window_index > session.windows.len() {
            return Err(PreferenceRuntimeError::CheckpointMismatch(
                "checkpoint next_window_index exceeds planned windows".to_string(),
            ));
        }

        Ok(Self {
            state: checkpoint.runtime_state,
            ..session
        })
    }

    pub fn prepare_next_step(
        &self,
    ) -> Result<Option<PreparedPreferenceStep>, PreferenceRuntimeError> {
        if self.state.next_window_index >= self.windows.len() {
            return Ok(None);
        }
        let window = self.windows[self.state.next_window_index].clone();
        let shard = self
            .shard_lookup
            .get(&window.preference_shard_id)
            .ok_or_else(|| PreferenceRuntimeError::UnknownWindow(window.window_id.clone()))?;

        Ok(Some(PreparedPreferenceStep {
            window,
            binding: self.seed.contract.version_binding.clone(),
            optimizer_step_on_commit: self.state.optimizer_steps + 1,
            source_kind: shard.source_kind,
        }))
    }

    pub fn planned_steps(&self) -> Result<Vec<PreparedPreferenceStep>, PreferenceRuntimeError> {
        self.windows
            .iter()
            .enumerate()
            .map(|(index, window)| {
                let shard = self
                    .shard_lookup
                    .get(&window.preference_shard_id)
                    .ok_or_else(|| {
                        PreferenceRuntimeError::UnknownWindow(window.window_id.clone())
                    })?;
                Ok(PreparedPreferenceStep {
                    window: window.clone(),
                    binding: self.seed.contract.version_binding.clone(),
                    optimizer_step_on_commit: (index as u64
                        / u64::from(self.seed.contract.gradient_accumulation_steps))
                        + 1,
                    source_kind: shard.source_kind,
                })
            })
            .collect()
    }

    pub fn commit_window(
        &mut self,
        result: PreferenceWindowResult,
        checkpoint_id: &str,
        created_at: &str,
    ) -> Result<CommitOutcome, PreferenceRuntimeError> {
        let planned = self
            .windows
            .get(self.state.next_window_index)
            .ok_or(PreferenceRuntimeError::SessionComplete)?;
        let planned_window_id = planned.window_id.clone();
        let planned_pair_count = planned.pair_count;

        if planned_window_id != result.window_id {
            return Err(PreferenceRuntimeError::WindowOrderViolation {
                expected_window_id: planned_window_id,
                observed_window_id: result.window_id,
            });
        }
        if planned_pair_count != result.pair_count {
            return Err(PreferenceRuntimeError::CheckpointMismatch(format!(
                "window {} expected {} pairs but commit reported {}",
                planned.window_id, planned_pair_count, result.pair_count
            )));
        }

        self.state.next_window_index += 1;
        self.state.windows_committed += 1;
        self.state.pairs_consumed += u64::from(result.pair_count);
        self.state.running_loss_micros += u128::from(result.loss_micros);
        self.state.running_margin_micros += i128::from(result.reward_margin_micros);
        self.state.chosen_wins += u64::from(result.chosen_wins);
        if self
            .state
            .windows_committed
            .is_multiple_of(u64::from(self.seed.contract.gradient_accumulation_steps))
        {
            self.state.optimizer_steps += 1;
        }

        let checkpoint = if self.state.next_window_index == self.windows.len()
            || self
                .state
                .windows_committed
                .is_multiple_of(u64::from(self.seed.contract.checkpoint_interval_windows))
        {
            self.authorize(
                SensitiveActionKind::WriteArtifact,
                Some(SecuredResourceKind::Checkpoint),
                Some(checkpoint_id.to_string()),
            )?;
            Some(self.checkpoint(checkpoint_id, created_at))
        } else {
            None
        };

        let evaluation = if self.state.next_window_index == self.windows.len()
            || self
                .state
                .windows_committed
                .is_multiple_of(u64::from(self.seed.contract.evaluation_interval_windows))
        {
            Some(self.evaluation(format!("eval-{planned_window_id}"), created_at))
        } else {
            None
        };

        Ok(CommitOutcome {
            optimizer_steps: self.state.optimizer_steps,
            windows_committed: self.state.windows_committed,
            checkpoint,
            evaluation,
            session_complete: self.state.next_window_index == self.windows.len(),
        })
    }

    pub fn checkpoint(&self, checkpoint_id: &str, created_at: &str) -> RuntimeCheckpoint {
        let checkpoint_record = CheckpointRecord {
            checkpoint_id: checkpoint_id.to_string(),
            job_id: self.seed.job.job_id.clone(),
            model_version_id: self
                .seed
                .contract
                .version_binding
                .policy_model_version_id
                .clone(),
            adapter_version_id: self
                .seed
                .contract
                .version_binding
                .policy_adapter_version_id
                .clone(),
            workload_kind: self.seed.contract.workload_kind,
            step: self.state.optimizer_steps,
            global_sample_count: self.state.pairs_consumed,
            size_bytes: self.state.pairs_consumed.saturating_mul(256).max(4_096),
            storage_uri: format!(
                "checkpoint://preference/{}/{}",
                self.seed.job.job_id, checkpoint_id
            ),
            content_hash: format!(
                "binding:{}:window:{}:step:{}",
                self.state.binding_id, self.state.next_window_index, self.state.optimizer_steps
            ),
            artifact_manifest_id: None,
            storage_tier: Some(ArtifactTier::Hot),
            parallelism_layout: Some(shared::ParallelismLayout::single_process()),
            restore_compatibility: Some(CheckpointRestoreCompatibility::fixed_layout_only()),
            created_at: created_at.to_string(),
        };
        let materialization = materialize_checkpoint(&CheckpointMaterializationRequest {
            checkpoint: checkpoint_record.clone(),
            created_by_device_id: self.seed.owner_device_id.clone(),
            role: self.seed.role,
            source_tier: ArtifactTier::Hot,
            target_tier: ArtifactTier::Warm,
            chunk_size_bytes: 4_096,
            resumable: true,
            retention_class: shared::RetentionClass::Job,
            keep_hot_until: Some(created_at.to_string()),
            keep_warm_until: None,
            delete_after: created_at.to_string(),
            components: preference_checkpoint_components(self, checkpoint_id),
        })
        .expect("preference checkpoint materialization should remain valid");
        RuntimeCheckpoint {
            checkpoint_record: CheckpointRecord {
                artifact_manifest_id: Some(materialization.manifest.manifest_id.clone()),
                storage_tier: Some(ArtifactTier::Warm),
                ..checkpoint_record
            },
            artifact_manifest: materialization.manifest,
            tier_locations: materialization.tier_locations,
            optimizer_state_shards: materialization.optimizer_shards,
            runtime_state: self.state.clone(),
            backend_state_reference: None,
        }
    }

    pub fn evaluation(&self, evaluation_id: String, created_at: &str) -> EvaluationBundle {
        let windows_committed = self.state.windows_committed.max(1);
        let pairs_evaluated = self.state.pairs_consumed.max(1);
        let mean_loss_micros =
            (self.state.running_loss_micros / u128::from(windows_committed)) as u64;
        let mean_reward_margin_micros =
            (self.state.running_margin_micros / i128::from(windows_committed)) as i64;
        let chosen_rate_micros = ((self.state.chosen_wins * 1_000_000) / pairs_evaluated) as i64;

        EvaluationBundle {
            result: EvaluationResult {
                evaluation_result_id: evaluation_id,
                job_id: self.seed.job.job_id.clone(),
                model_version_id: self
                    .seed
                    .contract
                    .version_binding
                    .policy_model_version_id
                    .clone(),
                adapter_version_id: self
                    .seed
                    .contract
                    .version_binding
                    .policy_adapter_version_id
                    .clone(),
                benchmark: format!(
                    "{}_preference_runtime",
                    method_label(self.seed.contract.method)
                ),
                split: if self.seed.contract.method == PreferenceOptimizationMethod::OnlineDpo {
                    "online".to_string()
                } else {
                    "offline".to_string()
                },
                metric_name: "mean_preference_loss_micros".to_string(),
                metric_value_micros: mean_loss_micros as i64,
                sample_count: self.state.pairs_consumed,
                created_at: created_at.to_string(),
            },
            windows_committed: self.state.windows_committed,
            pairs_evaluated: self.state.pairs_consumed,
            mean_loss_micros,
            mean_reward_margin_micros,
            chosen_rate_micros,
        }
    }

    pub fn state(&self) -> &PreferenceCheckpointState {
        &self.state
    }

    pub fn security_audits(&self) -> &[SensitiveActionAuditEvent] {
        &self.security_audits
    }

    fn authorize(
        &mut self,
        action: SensitiveActionKind,
        resource_kind: Option<SecuredResourceKind>,
        resource_id: Option<String>,
    ) -> Result<(), PreferenceRuntimeError> {
        let request = AuthorizationRequest {
            request_id: format!(
                "{}-{:?}-{}",
                self.seed.job.job_id,
                action,
                resource_id.clone().unwrap_or_else(|| "runtime".to_string())
            ),
            network_id: self.seed.network_id.clone(),
            principal_device_id: Some(self.seed.owner_device_id.clone()),
            principal_user_id: None,
            action,
            role: Some(self.seed.role),
            workload_kind: Some(self.seed.job.workload_kind),
            resource_kind,
            resource_id,
            target_device_id: None,
        };
        let decision = authorize_runtime_request(&self.seed.security, &request);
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
            occurred_at: now_rfc3339(),
            detail: decision
                .denied_reason
                .map(|reason| format!("{reason:?}"))
                .or_else(|| Some("allowed".to_string())),
        });
        match decision.status {
            AuthorizationStatus::Allowed => Ok(()),
            AuthorizationStatus::Denied => Err(PreferenceRuntimeError::SecurityDenied {
                action,
                reason: decision
                    .denied_reason
                    .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
            }),
        }
    }
}

fn validate_job(
    job: &TrainingJob,
    contract: &PreferenceWorkloadContract,
) -> Result<(), PreferenceRuntimeError> {
    if job.job_id != contract.job_id {
        return Err(PreferenceRuntimeError::InvalidJob(
            "training job does not match preference contract".to_string(),
        ));
    }
    if job.workload_kind != contract.workload_kind {
        return Err(PreferenceRuntimeError::InvalidJob(format!(
            "training job workload {:?} does not match preference workload {:?}",
            job.workload_kind, contract.workload_kind
        )));
    }
    if job.model_version_id != contract.version_binding.policy_model_version_id {
        return Err(PreferenceRuntimeError::InvalidJob(
            "training job model_version_id does not match bound policy".to_string(),
        ));
    }
    Ok(())
}

fn validate_runtime_security(
    seed: &PreferenceSessionSeed,
    security_audits: &mut Vec<SensitiveActionAuditEvent>,
) -> Result<(), PreferenceRuntimeError> {
    authorize_seed_request(
        seed,
        security_audits,
        SensitiveActionKind::ClaimRole,
        None,
        None,
    )?;

    for shard in &seed.contract.preference_shards {
        match shard.source_kind {
            PreferenceShardSourceKind::OfflineDataset => {
                if let Some(dataset_shard_id) = shard.dataset_shard_id.clone() {
                    authorize_seed_request(
                        seed,
                        security_audits,
                        SensitiveActionKind::ReadDatasetShard,
                        Some(SecuredResourceKind::DatasetShard),
                        Some(dataset_shard_id),
                    )?;
                }
            }
            PreferenceShardSourceKind::ReplayTrace => {
                if let Some(replay_trace_id) = shard.replay_trace_id.clone() {
                    authorize_seed_request(
                        seed,
                        security_audits,
                        SensitiveActionKind::ReadReplayTrace,
                        Some(SecuredResourceKind::ReplayTrace),
                        Some(replay_trace_id),
                    )?;
                }
            }
        }
    }

    Ok(())
}

fn authorize_seed_request(
    seed: &PreferenceSessionSeed,
    security_audits: &mut Vec<SensitiveActionAuditEvent>,
    action: SensitiveActionKind,
    resource_kind: Option<SecuredResourceKind>,
    resource_id: Option<String>,
) -> Result<(), PreferenceRuntimeError> {
    let request = AuthorizationRequest {
        request_id: format!(
            "{}-{:?}-{}",
            seed.job.job_id,
            action,
            resource_id.clone().unwrap_or_else(|| "runtime".to_string())
        ),
        network_id: seed.network_id.clone(),
        principal_device_id: Some(seed.owner_device_id.clone()),
        principal_user_id: None,
        action,
        role: Some(seed.role),
        workload_kind: Some(seed.job.workload_kind),
        resource_kind,
        resource_id,
        target_device_id: None,
    };
    let decision = authorize_runtime_request(&seed.security, &request);
    security_audits.push(SensitiveActionAuditEvent {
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
        occurred_at: now_rfc3339(),
        detail: decision
            .denied_reason
            .map(|reason| format!("{reason:?}"))
            .or_else(|| Some("allowed".to_string())),
    });
    if decision.status == AuthorizationStatus::Denied {
        return Err(PreferenceRuntimeError::SecurityDenied {
            action,
            reason: decision
                .denied_reason
                .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
        });
    }
    Ok(())
}

fn validate_binding(
    binding: &PreferenceVersionBinding,
    active_policy: &PublicationSnapshot,
    active_reference: &PublicationSnapshot,
) -> Result<(), PreferenceRuntimeError> {
    if binding.policy_publication_id != active_policy.publication_id
        || binding.policy_generation != active_policy.generation
        || binding.policy_model_version_id != active_policy.model_version_id
        || binding.policy_adapter_version_id != active_policy.adapter_version_id
    {
        return Err(PreferenceRuntimeError::StalePolicyVersion {
            expected_publication_id: binding.policy_publication_id.clone(),
            observed_publication_id: active_policy.publication_id.clone(),
        });
    }
    if binding.reference_publication_id != active_reference.publication_id
        || binding.reference_generation != active_reference.generation
        || binding.reference_model_version_id != active_reference.model_version_id
        || binding.reference_adapter_version_id != active_reference.adapter_version_id
    {
        return Err(PreferenceRuntimeError::StaleReferenceVersion {
            expected_publication_id: binding.reference_publication_id.clone(),
            observed_publication_id: active_reference.publication_id.clone(),
        });
    }
    Ok(())
}

fn form_windows(
    contract: &PreferenceWorkloadContract,
) -> Result<Vec<PreferenceWindowContract>, PreferenceRuntimeError> {
    let mut shards = contract.preference_shards.clone();
    shards.sort_by(|a, b| {
        (a.sequence_number, a.preference_shard_id.as_str())
            .cmp(&(b.sequence_number, b.preference_shard_id.as_str()))
    });

    if contract.method == PreferenceOptimizationMethod::OnlineDpo {
        validate_online_skew(contract.max_online_pair_skew.unwrap_or(0), &shards)?;
    }

    let mut windows = Vec::new();
    let mut accumulation_slot = 0_u32;
    for shard in shards {
        let mut pair_offset = 0_u64;
        while pair_offset < shard.pair_count {
            let pair_count = (shard.pair_count - pair_offset)
                .min(u64::from(contract.target_pairs_per_window))
                as u32;
            windows.push(PreferenceWindowContract {
                window_id: format!(
                    "{}:{}:{}",
                    contract.job_id, shard.preference_shard_id, pair_offset
                ),
                preference_shard_id: shard.preference_shard_id.clone(),
                workload_kind: contract.workload_kind,
                sequence_number: shard.sequence_number,
                pair_offset,
                pair_count,
                accumulation_slot,
                binding_id: contract.version_binding.binding_id.clone(),
            });
            pair_offset += u64::from(pair_count);
            accumulation_slot = (accumulation_slot + 1) % contract.gradient_accumulation_steps;
        }
    }

    Ok(windows)
}

fn validate_online_skew(
    allowed_skew: u32,
    shards: &[PreferenceShard],
) -> Result<(), PreferenceRuntimeError> {
    let mut grouped: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
    for shard in shards {
        grouped
            .entry(shard.sequence_number)
            .or_default()
            .push(shard.pair_count);
    }

    for (sequence_number, pair_counts) in grouped {
        let min_pairs = *pair_counts.iter().min().unwrap_or(&0);
        let max_pairs = *pair_counts.iter().max().unwrap_or(&0);
        if max_pairs.saturating_sub(min_pairs) > u64::from(allowed_skew) {
            return Err(PreferenceRuntimeError::OnlineBatchSkew {
                sequence_number,
                min_pairs,
                max_pairs,
                allowed_skew,
            });
        }
    }

    Ok(())
}

fn method_label(method: PreferenceOptimizationMethod) -> &'static str {
    match method {
        PreferenceOptimizationMethod::Dpo => "dpo",
        PreferenceOptimizationMethod::Orpo => "orpo",
        PreferenceOptimizationMethod::Kto => "kto",
        PreferenceOptimizationMethod::OnlineDpo => "online_dpo",
    }
}

fn preference_checkpoint_components(
    session: &PreferenceSession,
    checkpoint_id: &str,
) -> Vec<TrainerStateComponent> {
    let checkpoint_root = format!(
        "checkpoint://preference/{}/{}",
        session.seed.job.job_id, checkpoint_id
    );
    let checkpoint_kind = if session
        .seed
        .contract
        .version_binding
        .policy_adapter_version_id
        .is_some()
    {
        ArtifactKind::AdapterCheckpoint
    } else {
        ArtifactKind::ModelCheckpoint
    };
    vec![
        TrainerStateComponent {
            component_id: "preference-state".to_string(),
            artifact_kind: checkpoint_kind,
            format: ArtifactFormat::Jsonl,
            role: Some(session.seed.role),
            shard_key: Some("rank-0".to_string()),
            size_bytes: session.state.pairs_consumed.saturating_mul(128).max(2_048),
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:preference-state"),
            },
            storage_uri: format!("{checkpoint_root}/preference-state.json"),
        },
        TrainerStateComponent {
            component_id: "version-binding".to_string(),
            artifact_kind: checkpoint_kind,
            format: ArtifactFormat::Jsonl,
            role: None,
            shard_key: None,
            size_bytes: 1_024,
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:binding"),
            },
            storage_uri: format!("{checkpoint_root}/version-binding.json"),
        },
        TrainerStateComponent {
            component_id: "optimizer-rank-0".to_string(),
            artifact_kind: ArtifactKind::OptimizerStateShard,
            format: ArtifactFormat::Npz,
            role: Some(session.seed.role),
            shard_key: Some("rank-0".to_string()),
            size_bytes: 4_096 + session.state.optimizer_steps.saturating_mul(64),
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
            size_bytes: 1_024,
            checksum: shared::ArtifactChecksum {
                algorithm: IntegrityAlgorithm::Sha256,
                value: format!("sha256:{checkpoint_id}:replay-bindings"),
            },
            storage_uri: format!("{checkpoint_root}/replay-bindings.json"),
        },
    ]
}

fn validate_persisted_inputs(
    persisted: &PreferencePersistedInputSeed,
) -> Result<(), PreferenceRuntimeError> {
    for shard in &persisted.seed.contract.preference_shards {
        match shard.source_kind {
            PreferenceShardSourceKind::OfflineDataset => {
                let dataset_shard_id = shard.dataset_shard_id.as_ref().expect("validated contract");
                persisted
                    .dataset_shards
                    .iter()
                    .find(|entry| &entry.dataset_shard_id == dataset_shard_id)
                    .ok_or_else(|| PreferenceRuntimeError::MissingPersistedDatasetShard {
                        dataset_shard_id: dataset_shard_id.clone(),
                    })?;

                let lease = persisted
                    .dataset_leases
                    .iter()
                    .filter(|lease| {
                        lease.dataset_shard_id == *dataset_shard_id
                            && lease.session_id == persisted.session_id
                    })
                    .max_by(|left, right| left.updated_at.cmp(&right.updated_at))
                    .ok_or_else(|| PreferenceRuntimeError::MissingDatasetLease {
                        dataset_shard_id: dataset_shard_id.clone(),
                    })?;

                if lease.owner_device_id != persisted.owner_device_id {
                    return Err(PreferenceRuntimeError::DatasetLeaseOwnerMismatch {
                        dataset_shard_id: dataset_shard_id.clone(),
                        expected_device_id: persisted.owner_device_id.clone(),
                        actual_device_id: lease.owner_device_id.clone(),
                    });
                }
                if lease.assignment_id != persisted.assignment_id {
                    return Err(PreferenceRuntimeError::DatasetLeaseAssignmentMismatch {
                        dataset_shard_id: dataset_shard_id.clone(),
                        expected_assignment_id: persisted.assignment_id.clone(),
                        actual_assignment_id: lease.assignment_id.clone(),
                    });
                }
                if !matches!(
                    lease.state,
                    DataLeaseState::Active | DataLeaseState::Released
                ) {
                    return Err(PreferenceRuntimeError::InvalidDatasetLeaseState {
                        dataset_shard_id: dataset_shard_id.clone(),
                        state: lease.state,
                    });
                }
                if let Some(cursor_id) = lease.cursor_id.as_deref() {
                    let cursor = persisted
                        .dataset_cursors
                        .iter()
                        .find(|cursor| cursor.cursor_id == cursor_id)
                        .ok_or_else(|| PreferenceRuntimeError::MissingDatasetCursor {
                            cursor_id: cursor_id.to_string(),
                            dataset_shard_id: dataset_shard_id.clone(),
                        })?;

                    if cursor.owner_device_id != persisted.owner_device_id {
                        return Err(PreferenceRuntimeError::DatasetCursorOwnerMismatch {
                            cursor_id: cursor.cursor_id.clone(),
                            expected_device_id: persisted.owner_device_id.clone(),
                            actual_device_id: cursor.owner_device_id.clone(),
                        });
                    }
                    if cursor.assignment_id != persisted.assignment_id {
                        return Err(PreferenceRuntimeError::DatasetCursorAssignmentMismatch {
                            cursor_id: cursor.cursor_id.clone(),
                            expected_assignment_id: persisted.assignment_id.clone(),
                            actual_assignment_id: cursor.assignment_id.clone(),
                        });
                    }
                }
            }
            PreferenceShardSourceKind::ReplayTrace => {
                let replay_trace_id = shard.replay_trace_id.as_ref().expect("validated contract");
                let trace = persisted
                    .replay_traces
                    .iter()
                    .find(|trace| &trace.replay_trace_id == replay_trace_id)
                    .ok_or_else(|| PreferenceRuntimeError::MissingReplayTrace {
                        replay_trace_id: replay_trace_id.clone(),
                    })?;
                let ingestion = persisted
                    .replay_ingestions
                    .iter()
                    .filter(|entry| {
                        entry.replay_trace_id == *replay_trace_id
                            && entry.job_id == persisted.seed.job.job_id
                    })
                    .max_by(|left, right| left.updated_at.cmp(&right.updated_at))
                    .ok_or_else(|| PreferenceRuntimeError::MissingReplayIngestion {
                        replay_trace_id: replay_trace_id.clone(),
                    })?;
                let index = persisted
                    .replay_indexes
                    .iter()
                    .filter(|entry| {
                        entry.replay_trace_id == *replay_trace_id
                            && entry.job_id == persisted.seed.job.job_id
                    })
                    .max_by(|left, right| left.created_at.cmp(&right.created_at))
                    .ok_or_else(|| PreferenceRuntimeError::MissingReplayIndex {
                        replay_trace_id: replay_trace_id.clone(),
                    })?;

                if ingestion.state != ReplayTraceState::Ready
                    || ingestion.integrity_status != ReplayIntegrityStatus::Verified
                {
                    return Err(PreferenceRuntimeError::ReplayIngestionNotReady {
                        replay_trace_id: replay_trace_id.clone(),
                        state: ingestion.state,
                        integrity_status: ingestion.integrity_status,
                    });
                }
                if index.state != ReplayTraceState::Ready
                    || index.integrity_status != ReplayIntegrityStatus::Verified
                {
                    return Err(PreferenceRuntimeError::ReplayIndexNotReady {
                        replay_trace_id: replay_trace_id.clone(),
                        state: index.state,
                        integrity_status: index.integrity_status,
                    });
                }
                if ingestion.content_hash != trace.content_hash {
                    return Err(PreferenceRuntimeError::ReplayContentHashMismatch {
                        replay_trace_id: replay_trace_id.clone(),
                        trace_hash: trace.content_hash.clone(),
                        persisted_hash: ingestion.content_hash.clone(),
                    });
                }
                if index.content_hash != trace.content_hash {
                    return Err(PreferenceRuntimeError::ReplayContentHashMismatch {
                        replay_trace_id: replay_trace_id.clone(),
                        trace_hash: trace.content_hash.clone(),
                        persisted_hash: index.content_hash.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}

pub fn demo_seed(workload_kind: WorkloadKind) -> PreferenceSessionSeed {
    let method = match workload_kind {
        WorkloadKind::Dpo => PreferenceOptimizationMethod::Dpo,
        WorkloadKind::Orpo => PreferenceOptimizationMethod::Orpo,
        WorkloadKind::Kto => PreferenceOptimizationMethod::Kto,
        WorkloadKind::OnlineDpo => PreferenceOptimizationMethod::OnlineDpo,
        _ => PreferenceOptimizationMethod::Dpo,
    };
    let online = workload_kind == WorkloadKind::OnlineDpo;

    PreferenceSessionSeed {
        job: TrainingJob {
            job_id: "job-pref-demo".to_string(),
            network_id: "net-1".to_string(),
            workload_kind,
            runtime_family: RuntimeFamily::Preference,
            runtime_mode: if online {
                RuntimeMode::ThroughputFirst
            } else {
                RuntimeMode::FitFirst
            },
            ownership_mode: RuntimeOwnershipMode::EmbeddedTrainerBackend,
            trainer_backend: shared::ExternalTrainerBackend::ZipmlNative,
            status: "running".to_string(),
            model_version_id: "policy-v2".to_string(),
            adapter_version_id: Some("adapter-v2".to_string()),
            dataset_shard_ids: vec!["dataset-a".to_string()],
            replay_trace_ids: if online {
                vec!["replay-a".to_string(), "replay-b".to_string()]
            } else {
                Vec::new()
            },
            required_roles: Vec::new(),
            target_global_batch_size: 64,
            target_micro_batch_size: 4,
            gradient_accumulation_steps: 2,
            max_steps: Some(4),
            max_samples: Some(16),
            created_at: "2026-07-01T00:00:00Z".to_string(),
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        contract: PreferenceWorkloadContract {
            job_id: "job-pref-demo".to_string(),
            workload_kind,
            method,
            version_binding: PreferenceVersionBinding {
                binding_id: "binding-demo".to_string(),
                policy_model_version_id: "policy-v2".to_string(),
                policy_adapter_version_id: Some("adapter-v2".to_string()),
                policy_publication_id: "pub-policy-2".to_string(),
                policy_generation: 2,
                reference_model_version_id: "policy-v1".to_string(),
                reference_adapter_version_id: None,
                reference_publication_id: "pub-ref-1".to_string(),
                reference_generation: 1,
                bound_at: "2026-07-01T00:00:00Z".to_string(),
            },
            preference_shards: vec![
                PreferenceShard {
                    preference_shard_id: "pref-a".to_string(),
                    source_kind: if online {
                        PreferenceShardSourceKind::ReplayTrace
                    } else {
                        PreferenceShardSourceKind::OfflineDataset
                    },
                    dataset_shard_id: if online {
                        None
                    } else {
                        Some("dataset-a".to_string())
                    },
                    replay_trace_id: if online {
                        Some("replay-a".to_string())
                    } else {
                        None
                    },
                    pair_count: 8,
                    sequence_number: 1,
                    content_hash: "sha256:a".to_string(),
                    storage_uri: "s3://bucket/pref-a.jsonl".to_string(),
                    created_at: "2026-07-01T00:00:00Z".to_string(),
                },
                PreferenceShard {
                    preference_shard_id: "pref-b".to_string(),
                    source_kind: if online {
                        PreferenceShardSourceKind::ReplayTrace
                    } else {
                        PreferenceShardSourceKind::OfflineDataset
                    },
                    dataset_shard_id: if online {
                        None
                    } else {
                        Some("dataset-b".to_string())
                    },
                    replay_trace_id: if online {
                        Some("replay-b".to_string())
                    } else {
                        None
                    },
                    pair_count: 8,
                    sequence_number: if online { 1 } else { 0 },
                    content_hash: "sha256:b".to_string(),
                    storage_uri: "s3://bucket/pref-b.jsonl".to_string(),
                    created_at: "2026-07-01T00:00:00Z".to_string(),
                },
            ],
            target_pairs_per_window: 4,
            gradient_accumulation_steps: 2,
            checkpoint_interval_windows: 2,
            evaluation_interval_windows: 2,
            max_online_pair_skew: if online { Some(0) } else { None },
        },
        active_policy: PublicationSnapshot {
            publication_id: "pub-policy-2".to_string(),
            model_version_id: "policy-v2".to_string(),
            adapter_version_id: Some("adapter-v2".to_string()),
            generation: 2,
        },
        active_reference: PublicationSnapshot {
            publication_id: "pub-ref-1".to_string(),
            model_version_id: "policy-v1".to_string(),
            adapter_version_id: None,
            generation: 1,
        },
        network_id: "net-1".to_string(),
        owner_device_id: "device-1".to_string(),
        role: RoleKind::Learner,
        security: demo_runtime_security(workload_kind),
    }
}

fn demo_runtime_security(workload_kind: WorkloadKind) -> RuntimeSecuritySnapshot {
    let workload_label = match workload_kind {
        WorkloadKind::Dpo => "dpo",
        WorkloadKind::Orpo => "orpo",
        WorkloadKind::Kto => "kto",
        WorkloadKind::OnlineDpo => "online_dpo",
        _ => unreachable!(),
    };

    RuntimeSecuritySnapshot {
        worker_trust: Some(WorkerTrustRecord {
            device_id: "device-1".to_string(),
            network_id: "net-1".to_string(),
            pool_id: Some("pool-preference".to_string()),
            trust_tier: "privileged".to_string(),
            attestation_mode: "signed_heartbeat".to_string(),
            allow_public_peering: false,
            allow_untrusted_artifact_write: false,
            allowed_roles: vec!["learner".to_string()],
            allowed_workloads: vec![workload_label.to_string()],
            verified_at: "2026-07-01T00:00:00Z".to_string(),
            expires_at: None,
        }),
        role_policies: vec![RolePermissionPolicyRecord {
            rule_id: "preference-learner".to_string(),
            network_id: "net-1".to_string(),
            role: "learner".to_string(),
            allowed_capabilities: vec![
                "claim_role".to_string(),
                "read_dataset".to_string(),
                "read_replay".to_string(),
                "read_artifact".to_string(),
                "write_artifact".to_string(),
            ],
            required_trust_tier: "standard".to_string(),
            allowed_workloads: vec![workload_label.to_string()],
            allow_cross_pool_claims: false,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        artifact_policies: vec![
            dataset_policy("dataset-a"),
            dataset_policy("dataset-b"),
            replay_policy("replay-a"),
            replay_policy("replay-b"),
            checkpoint_policy("ckpt-1", "write"),
            checkpoint_policy("ckpt-2", "write"),
            checkpoint_policy("ckpt-4", "write"),
            checkpoint_policy("job-pref-demo-pref-ckpt-000002", "write"),
            checkpoint_policy("job-pref-demo-pref-ckpt-000004", "write"),
            checkpoint_policy("job-pref-demo-pref-ckpt-000002", "read"),
            checkpoint_policy("job-pref-demo-pref-ckpt-000004", "read"),
            checkpoint_policy("ckpt-restore-2", "read"),
            checkpoint_policy("ckpt-restore-1", "write"),
            checkpoint_policy("ckpt-denied", "write"),
        ],
        peer_policies: Vec::new(),
    }
}

fn dataset_policy(dataset_shard_id: &str) -> ArtifactAccessPolicyRecord {
    ArtifactAccessPolicyRecord {
        policy_id: format!("dataset-{dataset_shard_id}-read"),
        network_id: "net-1".to_string(),
        resource_kind: "dataset_shard".to_string(),
        resource_id: dataset_shard_id.to_string(),
        access_mode: "read".to_string(),
        allowed_roles: vec!["learner".to_string()],
        allowed_device_ids: vec!["device-1".to_string()],
        allowed_job_ids: Vec::new(),
        require_same_network: true,
        require_trusted_worker: true,
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn replay_policy(replay_trace_id: &str) -> ArtifactAccessPolicyRecord {
    ArtifactAccessPolicyRecord {
        policy_id: format!("replay-{replay_trace_id}-read"),
        network_id: "net-1".to_string(),
        resource_kind: "replay_trace".to_string(),
        resource_id: replay_trace_id.to_string(),
        access_mode: "read".to_string(),
        allowed_roles: vec!["learner".to_string()],
        allowed_device_ids: vec!["device-1".to_string()],
        allowed_job_ids: Vec::new(),
        require_same_network: true,
        require_trusted_worker: true,
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn checkpoint_policy(checkpoint_id: &str, access_mode: &str) -> ArtifactAccessPolicyRecord {
    ArtifactAccessPolicyRecord {
        policy_id: format!("checkpoint-{checkpoint_id}-{access_mode}"),
        network_id: "net-1".to_string(),
        resource_kind: "checkpoint".to_string(),
        resource_id: checkpoint_id.to_string(),
        access_mode: access_mode.to_string(),
        allowed_roles: vec!["learner".to_string()],
        allowed_device_ids: vec!["device-1".to_string()],
        allowed_job_ids: Vec::new(),
        require_same_network: true,
        require_trusted_worker: true,
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn now_rfc3339() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared::{
        DataCursorKind, DatasetShardState, ReplayTrace, RolloutDeterminismMode,
        RolloutParityMitigation, RolloutRoutingProvenance, SensitiveActionKind,
    };

    #[test]
    fn rejects_stale_reference_binding() {
        let mut seed = demo_seed(WorkloadKind::Dpo);
        seed.active_reference.publication_id = "pub-ref-2".to_string();

        let error = PreferenceSession::open(seed).expect_err("stale reference should fail");
        assert!(matches!(
            error,
            PreferenceRuntimeError::StaleReferenceVersion { .. }
        ));
    }

    #[test]
    fn rejects_online_batch_skew() {
        let mut seed = demo_seed(WorkloadKind::OnlineDpo);
        seed.contract.preference_shards[1].pair_count = 12;

        let error = PreferenceSession::open(seed).expect_err("skew should fail");
        assert!(matches!(
            error,
            PreferenceRuntimeError::OnlineBatchSkew {
                sequence_number: 1,
                min_pairs: 8,
                max_pairs: 12,
                allowed_skew: 0
            }
        ));
    }

    #[test]
    fn restores_session_without_reordering_windows() {
        let seed = demo_seed(WorkloadKind::Orpo);
        let mut original = PreferenceSession::open(seed.clone()).expect("open session");

        let first = original
            .prepare_next_step()
            .expect("prepare")
            .expect("step");
        original
            .commit_window(
                PreferenceWindowResult {
                    window_id: first.window.window_id.clone(),
                    pair_count: first.window.pair_count,
                    chosen_wins: 3,
                    loss_micros: 120,
                    reward_margin_micros: 80,
                },
                "ckpt-restore-1",
                "2026-07-01T01:00:00Z",
            )
            .expect("commit");
        let checkpoint = original.checkpoint("ckpt-restore-2", "2026-07-01T01:05:00Z");

        let restored =
            PreferenceSession::restore(seed, checkpoint).expect("restore session from checkpoint");
        let next_original = original
            .prepare_next_step()
            .expect("prepare original")
            .expect("next original");
        let next_restored = restored
            .prepare_next_step()
            .expect("prepare restored")
            .expect("next restored");

        assert_eq!(
            next_original.window.window_id,
            next_restored.window.window_id
        );
        assert_eq!(restored.state().windows_committed, 1);
        assert_eq!(
            restored
                .checkpoint("ckpt-restore-3", "2026-07-01T01:10:00Z")
                .checkpoint_record
                .parallelism_layout,
            Some(shared::ParallelismLayout::single_process())
        );
        assert_eq!(
            restored
                .checkpoint("ckpt-restore-3", "2026-07-01T01:10:00Z")
                .checkpoint_record
                .restore_compatibility,
            Some(shared::CheckpointRestoreCompatibility::fixed_layout_only())
        );
    }

    #[test]
    fn accumulates_optimizer_steps_and_emits_evaluation() {
        let seed = demo_seed(WorkloadKind::Dpo);
        let mut session = PreferenceSession::open(seed).expect("open session");

        let first = session.prepare_next_step().expect("prepare").expect("step");
        let first_outcome = session
            .commit_window(
                PreferenceWindowResult {
                    window_id: first.window.window_id.clone(),
                    pair_count: first.window.pair_count,
                    chosen_wins: 2,
                    loss_micros: 200,
                    reward_margin_micros: 60,
                },
                "ckpt-1",
                "2026-07-01T01:00:00Z",
            )
            .expect("commit first");
        let second = session.prepare_next_step().expect("prepare").expect("step");
        let second_outcome = session
            .commit_window(
                PreferenceWindowResult {
                    window_id: second.window.window_id.clone(),
                    pair_count: second.window.pair_count,
                    chosen_wins: 3,
                    loss_micros: 100,
                    reward_margin_micros: 140,
                },
                "ckpt-2",
                "2026-07-01T01:10:00Z",
            )
            .expect("commit second");

        assert_eq!(first_outcome.optimizer_steps, 0);
        assert_eq!(second_outcome.optimizer_steps, 1);
        assert!(second_outcome.checkpoint.is_some());
        assert!(second_outcome.evaluation.is_some());
        assert_eq!(
            second_outcome
                .evaluation
                .expect("evaluation")
                .mean_loss_micros,
            150
        );
    }

    #[test]
    fn opens_online_session_from_persisted_replay_state() {
        let persisted = persisted_online_seed();

        let session = PreferenceSession::open_from_persisted_state(persisted)
            .expect("online preference session should open from persisted replay state");

        let next = session
            .prepare_next_step()
            .expect("prepare")
            .expect("window");
        assert_eq!(next.source_kind, PreferenceShardSourceKind::ReplayTrace);
    }

    #[test]
    fn rejects_offline_session_without_owned_dataset_lease() {
        let mut persisted = persisted_offline_seed();
        persisted.dataset_leases[0].owner_device_id = "device-9".to_string();

        let error = PreferenceSession::open_from_persisted_state(persisted)
            .expect_err("foreign dataset lease should be rejected");
        assert!(matches!(
            error,
            PreferenceRuntimeError::DatasetLeaseOwnerMismatch { .. }
        ));
    }

    #[test]
    fn rejects_online_session_with_unverified_replay_index() {
        let mut persisted = persisted_online_seed();
        persisted.replay_indexes[0].integrity_status = ReplayIntegrityStatus::Pending;

        let error = PreferenceSession::open_from_persisted_state(persisted)
            .expect_err("unverified replay index should be rejected");
        assert!(matches!(
            error,
            PreferenceRuntimeError::ReplayIndexNotReady { .. }
        ));
    }

    #[test]
    fn rejects_offline_session_without_dataset_security_grant() {
        let mut persisted = persisted_offline_seed();
        persisted
            .seed
            .security
            .artifact_policies
            .retain(|policy| policy.resource_kind != "dataset_shard");

        let error = PreferenceSession::open_from_persisted_state(persisted)
            .expect_err("dataset access should be denied");
        assert!(matches!(
            error,
            PreferenceRuntimeError::SecurityDenied {
                action: SensitiveActionKind::ReadDatasetShard,
                ..
            }
        ));
    }

    #[test]
    fn rejects_online_session_without_replay_security_grant() {
        let mut persisted = persisted_online_seed();
        persisted
            .seed
            .security
            .artifact_policies
            .retain(|policy| policy.resource_kind != "replay_trace");

        let error = PreferenceSession::open_from_persisted_state(persisted)
            .expect_err("replay access should be denied");
        assert!(matches!(
            error,
            PreferenceRuntimeError::SecurityDenied {
                action: SensitiveActionKind::ReadReplayTrace,
                ..
            }
        ));
    }

    fn persisted_offline_seed() -> PreferencePersistedInputSeed {
        let seed = demo_seed(WorkloadKind::Dpo);
        PreferencePersistedInputSeed {
            seed,
            session_id: "session-pref-1".to_string(),
            assignment_id: "assignment-pref-1".to_string(),
            owner_device_id: "device-1".to_string(),
            dataset_shards: vec![
                DatasetShard {
                    dataset_shard_id: "dataset-a".to_string(),
                    dataset_id: "pref-dataset".to_string(),
                    split: "train".to_string(),
                    format: "jsonl".to_string(),
                    sample_count: 512,
                    size_bytes: 8_192,
                    content_hash: "dataset-hash-a".to_string(),
                    storage_uri: "s3://zipml/datasets/dataset-a".to_string(),
                    created_at: "2026-07-01T00:00:00Z".to_string(),
                },
                DatasetShard {
                    dataset_shard_id: "dataset-b".to_string(),
                    dataset_id: "pref-dataset".to_string(),
                    split: "train".to_string(),
                    format: "jsonl".to_string(),
                    sample_count: 512,
                    size_bytes: 8_192,
                    content_hash: "dataset-hash-b".to_string(),
                    storage_uri: "s3://zipml/datasets/dataset-b".to_string(),
                    created_at: "2026-07-01T00:00:00Z".to_string(),
                },
            ],
            dataset_leases: vec![
                DatasetShardLeaseRecord {
                    lease_id: "lease-a".to_string(),
                    dataset_shard_id: "dataset-a".to_string(),
                    job_id: "job-pref-demo".to_string(),
                    session_id: "session-pref-1".to_string(),
                    assignment_id: "assignment-pref-1".to_string(),
                    owner_device_id: "device-1".to_string(),
                    owner_role: shared::RoleKind::Learner,
                    state: DataLeaseState::Active,
                    lease_epoch: 1,
                    cursor_id: Some("cursor-a".to_string()),
                    lease_expires_at: Some("2026-07-01T00:30:00Z".to_string()),
                    last_heartbeat_at: Some("2026-07-01T00:10:00Z".to_string()),
                    requeue_reason: None,
                    requeue_count: 0,
                    updated_at: "2026-07-01T00:10:00Z".to_string(),
                },
                DatasetShardLeaseRecord {
                    lease_id: "lease-b".to_string(),
                    dataset_shard_id: "dataset-b".to_string(),
                    job_id: "job-pref-demo".to_string(),
                    session_id: "session-pref-1".to_string(),
                    assignment_id: "assignment-pref-1".to_string(),
                    owner_device_id: "device-1".to_string(),
                    owner_role: shared::RoleKind::Learner,
                    state: DataLeaseState::Active,
                    lease_epoch: 1,
                    cursor_id: Some("cursor-b".to_string()),
                    lease_expires_at: Some("2026-07-01T00:30:00Z".to_string()),
                    last_heartbeat_at: Some("2026-07-01T00:10:00Z".to_string()),
                    requeue_reason: None,
                    requeue_count: 0,
                    updated_at: "2026-07-01T00:10:00Z".to_string(),
                },
            ],
            dataset_cursors: vec![
                DatasetProgressCursorRecord {
                    cursor_id: "cursor-a".to_string(),
                    dataset_shard_id: "dataset-a".to_string(),
                    job_id: "job-pref-demo".to_string(),
                    session_id: "session-pref-1".to_string(),
                    assignment_id: "assignment-pref-1".to_string(),
                    owner_device_id: "device-1".to_string(),
                    state: DatasetShardState::Consuming,
                    cursor_kind: DataCursorKind::SampleOffset,
                    next_sample_offset: 128,
                    consumed_samples: 128,
                    consumed_bytes: 2_048,
                    completed_epochs: 0,
                    last_sample_key: Some("dataset-a:128".to_string()),
                    updated_at: "2026-07-01T00:10:05Z".to_string(),
                    completed_at: None,
                },
                DatasetProgressCursorRecord {
                    cursor_id: "cursor-b".to_string(),
                    dataset_shard_id: "dataset-b".to_string(),
                    job_id: "job-pref-demo".to_string(),
                    session_id: "session-pref-1".to_string(),
                    assignment_id: "assignment-pref-1".to_string(),
                    owner_device_id: "device-1".to_string(),
                    state: DatasetShardState::Consuming,
                    cursor_kind: DataCursorKind::SampleOffset,
                    next_sample_offset: 64,
                    consumed_samples: 64,
                    consumed_bytes: 1_024,
                    completed_epochs: 0,
                    last_sample_key: Some("dataset-b:64".to_string()),
                    updated_at: "2026-07-01T00:10:05Z".to_string(),
                    completed_at: None,
                },
            ],
            replay_traces: Vec::new(),
            replay_ingestions: Vec::new(),
            replay_indexes: Vec::new(),
        }
    }

    fn persisted_online_seed() -> PreferencePersistedInputSeed {
        let seed = demo_seed(WorkloadKind::OnlineDpo);
        let replay_a = ReplayTrace {
            replay_trace_id: "replay-a".to_string(),
            job_id: "job-pref-demo".to_string(),
            rollout_session_id: "rollout-a".to_string(),
            actor_model_version_id: "policy-v2".to_string(),
            reference_model_version_id: Some("policy-v1".to_string()),
            reward_model_version_id: None,
            verifier_model_version_id: None,
            rollout_engine_id: "actor-engine-a".to_string(),
            rollout_backend: "zipml-native-rollout".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: RolloutParityMitigation::Reject,
            routing_provenance: RolloutRoutingProvenance::default(),
            sample_count: 256,
            token_count: 16_384,
            storage_uri: "s3://zipml/replay/replay-a".to_string(),
            content_hash: "replay-hash-a".to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        };
        let replay_b = ReplayTrace {
            replay_trace_id: "replay-b".to_string(),
            job_id: "job-pref-demo".to_string(),
            rollout_session_id: "rollout-b".to_string(),
            actor_model_version_id: "policy-v2".to_string(),
            reference_model_version_id: Some("policy-v1".to_string()),
            reward_model_version_id: None,
            verifier_model_version_id: None,
            rollout_engine_id: "actor-engine-b".to_string(),
            rollout_backend: "zipml-native-rollout".to_string(),
            rollout_backend_version: "0.1.0".to_string(),
            precision_recipe: "bf16".to_string(),
            determinism_mode: RolloutDeterminismMode::Deterministic,
            max_logprob_drift_micros: 0,
            parity_mitigation: RolloutParityMitigation::Reject,
            routing_provenance: RolloutRoutingProvenance::default(),
            sample_count: 256,
            token_count: 16_384,
            storage_uri: "s3://zipml/replay/replay-b".to_string(),
            content_hash: "replay-hash-b".to_string(),
            created_at: "2026-07-01T00:00:00Z".to_string(),
        };

        PreferencePersistedInputSeed {
            seed,
            session_id: "session-pref-1".to_string(),
            assignment_id: "assignment-pref-1".to_string(),
            owner_device_id: "device-1".to_string(),
            dataset_shards: Vec::new(),
            dataset_leases: Vec::new(),
            dataset_cursors: Vec::new(),
            replay_traces: vec![replay_a.clone(), replay_b.clone()],
            replay_ingestions: vec![
                sample_replay_ingestion(&replay_a),
                sample_replay_ingestion(&replay_b),
            ],
            replay_indexes: vec![
                sample_replay_index(&replay_a),
                sample_replay_index(&replay_b),
            ],
        }
    }

    fn sample_replay_ingestion(trace: &ReplayTrace) -> ReplayTraceIngestionRecord {
        ReplayTraceIngestionRecord {
            ingestion_id: format!("ingestion-{}", trace.replay_trace_id),
            replay_trace_id: trace.replay_trace_id.clone(),
            job_id: trace.job_id.clone(),
            state: ReplayTraceState::Ready,
            integrity_status: ReplayIntegrityStatus::Verified,
            sample_count: trace.sample_count,
            token_count: trace.token_count,
            actor_model_version_id: trace.actor_model_version_id.clone(),
            reference_model_version_id: trace.reference_model_version_id.clone(),
            reward_model_version_id: trace.reward_model_version_id.clone(),
            content_hash: trace.content_hash.clone(),
            storage_uri: trace.storage_uri.clone(),
            indexed_at: Some("2026-07-01T00:10:00Z".to_string()),
            created_at: "2026-07-01T00:05:00Z".to_string(),
            updated_at: "2026-07-01T00:10:00Z".to_string(),
        }
    }

    fn sample_replay_index(trace: &ReplayTrace) -> ReplayTraceIndexRecord {
        ReplayTraceIndexRecord {
            index_id: format!("index-{}", trace.replay_trace_id),
            replay_trace_id: trace.replay_trace_id.clone(),
            job_id: trace.job_id.clone(),
            state: ReplayTraceState::Ready,
            integrity_status: ReplayIntegrityStatus::Verified,
            actor_model_version_id: trace.actor_model_version_id.clone(),
            reference_model_version_id: trace.reference_model_version_id.clone(),
            reward_model_version_id: trace.reward_model_version_id.clone(),
            sample_count: trace.sample_count,
            token_count: trace.token_count,
            content_hash: trace.content_hash.clone(),
            dedup_key: format!("{}:{}", trace.job_id, trace.content_hash),
            created_at: "2026-07-01T00:10:00Z".to_string(),
        }
    }
}
