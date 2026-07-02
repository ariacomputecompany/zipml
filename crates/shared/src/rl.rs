use serde::{Deserialize, Serialize};

use crate::domain::ReplayTrace;
use crate::runtime::WorkloadKind;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlLearnerPolicyMode {
    Sync,
    Async,
    Hybrid,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlActorStatus {
    Healthy,
    Draining,
    Lost,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlPolicyVersion {
    pub publication_id: String,
    pub model_version_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_version_id: Option<String>,
    pub sequence: u64,
    pub published_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlReplayFilterPolicy {
    pub max_policy_lag: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_trace_age_seconds: Option<u64>,
    #[serde(default = "default_true")]
    pub reject_future_policy: bool,
    #[serde(default = "default_true")]
    pub require_reference_model_match: bool,
    #[serde(default = "default_true")]
    pub require_reward_model_match: bool,
    #[serde(default)]
    pub require_verifier_model_match: bool,
    #[serde(default = "default_true")]
    pub reject_unhealthy_actors: bool,
}

impl Default for RlReplayFilterPolicy {
    fn default() -> Self {
        Self {
            max_policy_lag: 0,
            max_trace_age_seconds: None,
            reject_future_policy: true,
            require_reference_model_match: true,
            require_reward_model_match: true,
            require_verifier_model_match: false,
            reject_unhealthy_actors: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlStaleReplayCorrectionMode {
    Reject,
    TruncatedImportanceSampling,
    MaskedImportanceSampling,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlStaleReplayCorrectionPolicy {
    pub mode: RlStaleReplayCorrectionMode,
    pub soft_policy_lag: u64,
    pub hard_policy_lag: u64,
    pub max_importance_weight_micros: u64,
}

impl Default for RlStaleReplayCorrectionPolicy {
    fn default() -> Self {
        Self {
            mode: RlStaleReplayCorrectionMode::Reject,
            soft_policy_lag: 0,
            hard_policy_lag: 0,
            max_importance_weight_micros: 1_000_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlProvenanceBinding {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_reference_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_reward_model_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_verifier_model_version_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlPublicationPolicy {
    #[serde(default = "default_true")]
    pub publish_after_commit: bool,
    #[serde(default = "default_true")]
    pub require_checkpoint: bool,
}

impl Default for RlPublicationPolicy {
    fn default() -> Self {
        Self {
            publish_after_commit: true,
            require_checkpoint: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlRecoveryPolicy {
    #[serde(default = "default_true")]
    pub resume_from_checkpoint_on_interrupt: bool,
    #[serde(default = "default_true")]
    pub rebuild_from_replay_on_missing_checkpoint: bool,
}

impl Default for RlRecoveryPolicy {
    fn default() -> Self {
        Self {
            resume_from_checkpoint_on_interrupt: true,
            rebuild_from_replay_on_missing_checkpoint: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlLearnWorkloadContract {
    pub job_id: String,
    pub workload_kind: WorkloadKind,
    pub policy_mode: RlLearnerPolicyMode,
    pub learner_policy: RlPolicyVersion,
    pub target_policy_sequence: u64,
    #[serde(default)]
    pub replay_filter: RlReplayFilterPolicy,
    pub provenance: RlProvenanceBinding,
    #[serde(default)]
    pub stale_replay_correction: RlStaleReplayCorrectionPolicy,
    #[serde(default)]
    pub publication: RlPublicationPolicy,
    #[serde(default)]
    pub recovery: RlRecoveryPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlReplayCandidate {
    pub replay_trace: ReplayTrace,
    pub actor_policy: RlPolicyVersion,
    pub actor_status: RlActorStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_age_seconds: Option<u64>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlReplayRejectReason {
    FuturePolicy,
    PolicyLagExceeded,
    ReplayTooOld,
    ActorUnavailable,
    MissingReferenceModelVersion,
    ReferenceModelMismatch,
    MissingRewardModelVersion,
    RewardModelMismatch,
    MissingVerifierModelVersion,
    VerifierModelMismatch,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlReplayAdmissionDecision {
    pub accepted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reject_reason: Option<RlReplayRejectReason>,
    pub observed_policy_lag: u64,
    pub actor_status: RlActorStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correction_mode: Option<RlStaleReplayCorrectionMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub importance_weight_micros: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlActorVersionState {
    pub device_id: String,
    pub status: RlActorStatus,
    pub policy: RlPolicyVersion,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlVersionSkewSummary {
    pub max_policy_lag: u64,
    pub healthy_actor_count: u32,
    pub draining_actor_count: u32,
    pub lost_actor_count: u32,
    #[serde(default)]
    pub actors_exceeding_budget: Vec<String>,
    #[serde(default)]
    pub future_policy_actors: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlLearnerUpdatePhase {
    PendingReplay,
    Ready,
    Running,
    CommitPending,
    PublishPending,
    Published,
    Interrupted,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlLearnerUpdateState {
    pub update_id: String,
    pub job_id: String,
    pub phase: RlLearnerUpdatePhase,
    pub base_policy: RlPolicyVersion,
    pub target_policy_sequence: u64,
    #[serde(default)]
    pub admitted_replay_trace_ids: Vec<String>,
    #[serde(default)]
    pub applied_replay_trace_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub durable_checkpoint_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub committed_step: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interruption_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlLearnerCommitRecord {
    pub commit_id: String,
    pub update_id: String,
    pub job_id: String,
    pub checkpoint_id: String,
    pub base_policy_publication_id: String,
    pub target_policy_sequence: u64,
    pub committed_step: u64,
    #[serde(default)]
    pub replay_trace_ids: Vec<String>,
    pub committed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlPolicyPublicationRecord {
    pub publication_id: String,
    pub commit_id: String,
    pub job_id: String,
    pub checkpoint_id: String,
    pub policy: RlPolicyVersion,
    #[serde(default)]
    pub replay_trace_ids: Vec<String>,
    pub published_at: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlRecoveryAction {
    None,
    ResumeFromCheckpoint,
    RebuildFromReplay,
    Abort,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlRecoveryDecision {
    pub action: RlRecoveryAction,
    pub next_phase: RlLearnerUpdatePhase,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlLearnerBlockedReason {
    ReplayUnavailable,
    PolicyLagExceeded,
    WaitingForCheckpoint,
    WaitingForPublication,
    ActorUnavailable,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RlLearnerStatusSnapshot {
    pub job_id: String,
    pub policy_mode: RlLearnerPolicyMode,
    pub learner_policy_sequence: u64,
    pub target_policy_sequence: u64,
    pub max_actor_policy_lag: u64,
    pub healthy_actor_count: u32,
    pub draining_actor_count: u32,
    pub lost_actor_count: u32,
    pub corrected_replay_count: u32,
    #[serde(default)]
    pub actors_exceeding_lag_budget: Vec<String>,
    #[serde(default)]
    pub future_policy_actor_device_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_update_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_phase: Option<RlLearnerUpdatePhase>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<RlLearnerBlockedReason>,
}

pub fn evaluate_rl_replay_candidate(
    contract: &RlLearnWorkloadContract,
    candidate: &RlReplayCandidate,
) -> RlReplayAdmissionDecision {
    let learner_sequence = contract.learner_policy.sequence;
    let actor_sequence = candidate.actor_policy.sequence;
    let observed_policy_lag = learner_sequence.saturating_sub(actor_sequence);

    if contract.replay_filter.reject_future_policy && actor_sequence > learner_sequence {
        return rejected(
            RlReplayRejectReason::FuturePolicy,
            observed_policy_lag,
            candidate.actor_status,
        );
    }

    if contract.replay_filter.reject_unhealthy_actors
        && candidate.actor_status != RlActorStatus::Healthy
    {
        return rejected(
            RlReplayRejectReason::ActorUnavailable,
            observed_policy_lag,
            candidate.actor_status,
        );
    }

    let base_allowed_policy_lag = match contract.policy_mode {
        RlLearnerPolicyMode::Sync => 0,
        RlLearnerPolicyMode::Async | RlLearnerPolicyMode::Hybrid => {
            contract.replay_filter.max_policy_lag
        }
    };
    let allowed_policy_lag =
        base_allowed_policy_lag.max(contract.stale_replay_correction.hard_policy_lag);

    if observed_policy_lag > allowed_policy_lag {
        return rejected(
            RlReplayRejectReason::PolicyLagExceeded,
            observed_policy_lag,
            candidate.actor_status,
        );
    }

    if let Some(max_trace_age_seconds) = contract.replay_filter.max_trace_age_seconds {
        if candidate.trace_age_seconds.unwrap_or(u64::MAX) > max_trace_age_seconds {
            return rejected(
                RlReplayRejectReason::ReplayTooOld,
                observed_policy_lag,
                candidate.actor_status,
            );
        }
    }

    if contract.replay_filter.require_reference_model_match {
        if let Some(expected_reference_model_version_id) = contract
            .provenance
            .expected_reference_model_version_id
            .as_ref()
        {
            match candidate.replay_trace.reference_model_version_id.as_ref() {
                Some(reference_model_version_id)
                    if reference_model_version_id == expected_reference_model_version_id => {}
                Some(_) => {
                    return rejected(
                        RlReplayRejectReason::ReferenceModelMismatch,
                        observed_policy_lag,
                        candidate.actor_status,
                    );
                }
                None => {
                    return rejected(
                        RlReplayRejectReason::MissingReferenceModelVersion,
                        observed_policy_lag,
                        candidate.actor_status,
                    );
                }
            }
        }
    }

    if contract.replay_filter.require_reward_model_match {
        if let Some(expected_reward_model_version_id) = contract
            .provenance
            .expected_reward_model_version_id
            .as_ref()
        {
            match candidate.replay_trace.reward_model_version_id.as_ref() {
                Some(reward_model_version_id)
                    if reward_model_version_id == expected_reward_model_version_id => {}
                Some(_) => {
                    return rejected(
                        RlReplayRejectReason::RewardModelMismatch,
                        observed_policy_lag,
                        candidate.actor_status,
                    );
                }
                None => {
                    return rejected(
                        RlReplayRejectReason::MissingRewardModelVersion,
                        observed_policy_lag,
                        candidate.actor_status,
                    );
                }
            }
        }
    }

    if contract.replay_filter.require_verifier_model_match {
        if let Some(expected_verifier_model_version_id) = contract
            .provenance
            .expected_verifier_model_version_id
            .as_ref()
        {
            match candidate.replay_trace.verifier_model_version_id.as_ref() {
                Some(verifier_model_version_id)
                    if verifier_model_version_id == expected_verifier_model_version_id => {}
                Some(_) => {
                    return rejected(
                        RlReplayRejectReason::VerifierModelMismatch,
                        observed_policy_lag,
                        candidate.actor_status,
                    );
                }
                None => {
                    return rejected(
                        RlReplayRejectReason::MissingVerifierModelVersion,
                        observed_policy_lag,
                        candidate.actor_status,
                    );
                }
            }
        }
    }

    let correction_mode = if observed_policy_lag > contract.stale_replay_correction.soft_policy_lag
    {
        match contract.stale_replay_correction.mode {
            RlStaleReplayCorrectionMode::Reject => None,
            mode => Some(mode),
        }
    } else {
        None
    };
    let importance_weight_micros = correction_mode.map(|_| {
        let lag = observed_policy_lag.max(1);
        (contract
            .stale_replay_correction
            .max_importance_weight_micros
            / lag)
            .max(1)
    });

    RlReplayAdmissionDecision {
        accepted: true,
        reject_reason: None,
        observed_policy_lag,
        actor_status: candidate.actor_status,
        correction_mode,
        importance_weight_micros,
    }
}

pub fn summarize_rl_actor_version_skew(
    contract: &RlLearnWorkloadContract,
    actors: &[RlActorVersionState],
) -> RlVersionSkewSummary {
    let mut max_policy_lag = 0;
    let mut healthy_actor_count = 0;
    let mut draining_actor_count = 0;
    let mut lost_actor_count = 0;
    let mut actors_exceeding_budget = Vec::new();
    let mut future_policy_actors = Vec::new();
    let learner_sequence = contract.learner_policy.sequence;

    for actor in actors {
        match actor.status {
            RlActorStatus::Healthy => healthy_actor_count += 1,
            RlActorStatus::Draining => draining_actor_count += 1,
            RlActorStatus::Lost => lost_actor_count += 1,
        }

        if actor.policy.sequence > learner_sequence {
            future_policy_actors.push(actor.device_id.clone());
            continue;
        }

        let lag = learner_sequence - actor.policy.sequence;
        max_policy_lag = max_policy_lag.max(lag);

        if lag > contract.replay_filter.max_policy_lag || actor.status == RlActorStatus::Lost {
            actors_exceeding_budget.push(actor.device_id.clone());
        }
    }

    RlVersionSkewSummary {
        max_policy_lag,
        healthy_actor_count,
        draining_actor_count,
        lost_actor_count,
        actors_exceeding_budget,
        future_policy_actors,
    }
}

pub fn recover_rl_learner_update(
    policy: &RlRecoveryPolicy,
    publication: &RlPublicationPolicy,
    state: &RlLearnerUpdateState,
) -> RlRecoveryDecision {
    if state.phase == RlLearnerUpdatePhase::Published {
        return RlRecoveryDecision {
            action: RlRecoveryAction::None,
            next_phase: RlLearnerUpdatePhase::Published,
            checkpoint_id: state.durable_checkpoint_id.clone(),
            reason: "update already published".to_string(),
        };
    }

    if policy.resume_from_checkpoint_on_interrupt {
        if let Some(checkpoint_id) = state.durable_checkpoint_id.clone() {
            let next_phase = if state.committed_step.is_some() {
                RlLearnerUpdatePhase::PublishPending
            } else {
                RlLearnerUpdatePhase::Running
            };

            return RlRecoveryDecision {
                action: RlRecoveryAction::ResumeFromCheckpoint,
                next_phase,
                checkpoint_id: Some(checkpoint_id),
                reason: "resume from durable learner checkpoint".to_string(),
            };
        }
    }

    if publication.require_checkpoint
        && state.phase == RlLearnerUpdatePhase::CommitPending
        && policy.rebuild_from_replay_on_missing_checkpoint
        && !state.admitted_replay_trace_ids.is_empty()
    {
        return RlRecoveryDecision {
            action: RlRecoveryAction::RebuildFromReplay,
            next_phase: RlLearnerUpdatePhase::PendingReplay,
            checkpoint_id: None,
            reason: "checkpoint missing before policy publication".to_string(),
        };
    }

    if policy.rebuild_from_replay_on_missing_checkpoint
        && !state.admitted_replay_trace_ids.is_empty()
    {
        return RlRecoveryDecision {
            action: RlRecoveryAction::RebuildFromReplay,
            next_phase: RlLearnerUpdatePhase::PendingReplay,
            checkpoint_id: None,
            reason: "rebuild learner update from admitted replay".to_string(),
        };
    }

    RlRecoveryDecision {
        action: RlRecoveryAction::Abort,
        next_phase: RlLearnerUpdatePhase::Failed,
        checkpoint_id: None,
        reason: "no durable checkpoint or replay available for safe recovery".to_string(),
    }
}

fn rejected(
    reject_reason: RlReplayRejectReason,
    observed_policy_lag: u64,
    actor_status: RlActorStatus,
) -> RlReplayAdmissionDecision {
    RlReplayAdmissionDecision {
        accepted: false,
        reject_reason: Some(reject_reason),
        observed_policy_lag,
        actor_status,
        correction_mode: None,
        importance_weight_micros: None,
    }
}

fn default_true() -> bool {
    true
}
