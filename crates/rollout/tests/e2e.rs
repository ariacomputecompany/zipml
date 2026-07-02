use zipml_rollout::{
    ActorAssignment, ActorRuntime, ActorRuntimeConfig, BatchExecutionPolicy,
    DistributedRolloutCoordinator, ExecutionControl, ExecutionDisposition, FailoverAssignment,
    RewardModelClient, RewardResult, RolloutError, VerifierClient, VerifierResult,
};
use zipml_shared::{
    ActorMode, CheckpointFallbackPlan, CheckpointFallbackReason, DeviceStatusUpdate,
    FailoverDecision, PausePlan, PolicyPublication, RecoveryFailureKind, RecoveryRetryStatus,
    RecoveryRoleState, RecoveryState, RecoveryStateMachineStatus, RecoveryTelemetry,
    RecoveryTimelineEvent, RegroupStrategy, ResumeMode, ResumePlan, RoleKind, RolloutPrompt,
    RolloutShardSpec, StaleWorkAction, StaleWorkReclamationPlan, WorkloadKind,
};

struct FixedRewardModel {
    latency_ms: u64,
    score_micros: i64,
}

impl RewardModelClient for FixedRewardModel {
    fn score_batch(
        &self,
        _shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<RewardResult>, u64), RolloutError> {
        Ok((
            prompts
                .iter()
                .map(|prompt| RewardResult {
                    prompt_id: prompt.prompt_id.clone(),
                    score_micros: self.score_micros,
                })
                .collect(),
            self.latency_ms,
        ))
    }
}

struct FixedVerifier {
    latency_ms: u64,
    verdict: &'static str,
}

impl VerifierClient for FixedVerifier {
    fn verify_batch(
        &self,
        _shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<VerifierResult>, u64), RolloutError> {
        Ok((
            prompts
                .iter()
                .map(|prompt| VerifierResult {
                    prompt_id: prompt.prompt_id.clone(),
                    verdict: self.verdict.to_string(),
                })
                .collect(),
            self.latency_ms,
        ))
    }
}

fn publication(sequence: u64) -> PolicyPublication {
    PolicyPublication {
        publication_id: format!("pub-{}", sequence),
        job_id: "job-1".to_string(),
        model_version_id: "model-v2".to_string(),
        adapter_version_id: Some("adapter-v1".to_string()),
        policy_sequence: sequence,
        created_at: "2026-07-01T00:00:00Z".to_string(),
        activated_at: Some("2026-07-01T00:00:05Z".to_string()),
        evaluation_only: false,
    }
}

fn rollout_shard(actor_device_id: &str, prompt_count: usize, sequence: u64) -> RolloutShardSpec {
    RolloutShardSpec {
        rollout_shard_id: format!("shard-{}-{}", actor_device_id, sequence),
        job_id: "job-1".to_string(),
        rollout_session_id: "session-1".to_string(),
        segment_id: "segment-1".to_string(),
        actor_device_id: actor_device_id.to_string(),
        policy: publication(sequence),
        reference_model_version_id: Some("model-ref-v1".to_string()),
        reward_model_version_id: Some("reward-v1".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        actor_mode: ActorMode::Training,
        prompts: (0..prompt_count)
            .map(|idx| RolloutPrompt {
                prompt_id: format!("prompt-{}", idx),
                prompt_text: format!("prompt {}", idx),
                input_token_count: 24,
                max_output_tokens: 48,
            })
            .collect(),
    }
}

#[test]
fn rollout_throughput_batches_across_actors() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![
        ActorRuntime::new(ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_200,
            fixed_overhead_ms_per_batch: 20,
        }),
        ActorRuntime::new(ActorRuntimeConfig {
            actor_device_id: "actor-b".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_500,
            fixed_overhead_ms_per_batch: 20,
        }),
    ]);
    coordinator.activate_policy_all(publication(7));

    let shard_a = rollout_shard("actor-a", 6, 7);
    let shard_b = rollout_shard("actor-b", 6, 7);
    let reward = FixedRewardModel {
        latency_ms: 12,
        score_micros: 500_000,
    };

    let telemetry = coordinator
        .execute_assignments(
            &[
                ActorAssignment {
                    actor_device_id: "actor-a",
                    shard: &shard_a,
                    recovery_point: None,
                },
                ActorAssignment {
                    actor_device_id: "actor-b",
                    shard: &shard_b,
                    recovery_point: None,
                },
            ],
            Some(&reward),
            None,
            &BatchExecutionPolicy {
                max_batch_size: 3,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("distributed execution");

    assert_eq!(telemetry.total_samples, 12);
    assert_eq!(telemetry.total_batches, 4);
    assert!(telemetry.aggregate_samples_per_second_micros > 0);
    assert!(telemetry.aggregate_tokens_per_second_micros > 0);
}

#[test]
fn actor_loss_recovery_continues_unfinished_rollout() {
    let mut actor_a = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-a".to_string(),
        actor_mode: ActorMode::Training,
        tokens_per_second: 1_000,
        fixed_overhead_ms_per_batch: 15,
    });
    let mut actor_b = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-b".to_string(),
        actor_mode: ActorMode::Training,
        tokens_per_second: 1_100,
        fixed_overhead_ms_per_batch: 15,
    });
    actor_a.activate_policy(publication(11));
    actor_b.activate_policy(publication(11));

    let shard = rollout_shard("actor-a", 5, 11);
    let reward = FixedRewardModel {
        latency_ms: 10,
        score_micros: 250_000,
    };

    let interrupted = actor_a
        .execute_shard(
            &shard,
            Some(&reward),
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
            &ExecutionControl {
                max_batches: Some(1),
            },
        )
        .expect("interrupt first batch");
    assert_eq!(
        interrupted.disposition,
        ExecutionDisposition::InterruptedForRecovery
    );
    actor_a.mark_failed("simulated actor loss");

    let mut recovered_shard = shard.clone();
    recovered_shard.actor_device_id = "actor-b".to_string();
    actor_b.recover();
    let resumed = actor_b
        .execute_shard(
            &recovered_shard,
            Some(&reward),
            None,
            Some(&interrupted.recovery_point),
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
            &ExecutionControl { max_batches: None },
        )
        .expect("resume shard");

    let trace = resumed.trace_envelope.expect("final trace");
    assert_eq!(trace.sample_count, 5);
    assert_eq!(trace.samples.len(), 5);
    assert_eq!(resumed.recovery_point.completed_prompt_ids.len(), 5);
}

#[test]
fn actor_failover_decision_reassigns_shard_through_coordinator() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![
        ActorRuntime::new(ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        }),
        ActorRuntime::new(ActorRuntimeConfig {
            actor_device_id: "actor-b".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_100,
            fixed_overhead_ms_per_batch: 15,
        }),
    ]);
    coordinator.activate_policy_all(publication(13));

    let mut actor_a = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-a".to_string(),
        actor_mode: ActorMode::Training,
        tokens_per_second: 1_000,
        fixed_overhead_ms_per_batch: 15,
    });
    actor_a.activate_policy(publication(13));
    let shard = rollout_shard("actor-a", 6, 13);
    let reward = FixedRewardModel {
        latency_ms: 10,
        score_micros: 250_000,
    };

    let interrupted = actor_a
        .execute_shard(
            &shard,
            Some(&reward),
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
            &ExecutionControl {
                max_batches: Some(1),
            },
        )
        .expect("interrupt first batch");

    let decision = actor_failover_decision("actor-a", "actor-b", "segment-1");
    let resumed = coordinator
        .resume_assignment_with_failover(
            FailoverAssignment {
                shard: &shard,
                recovery_point: &interrupted.recovery_point,
                decision: &decision,
            },
            Some(&reward),
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("resume with failover");

    let trace = resumed.trace_envelope.expect("final trace");
    assert_eq!(trace.actor_device_id, "actor-b");
    assert_eq!(trace.sample_count, 6);
    assert_eq!(resumed.recovery_point.completed_prompt_ids.len(), 6);
}

#[test]
fn verifier_failover_decision_resumes_without_reassigning_policy_state() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![
        ActorRuntime::new(ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_050,
            fixed_overhead_ms_per_batch: 12,
        }),
        ActorRuntime::new(ActorRuntimeConfig {
            actor_device_id: "actor-b".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_050,
            fixed_overhead_ms_per_batch: 12,
        }),
    ]);
    coordinator.activate_policy_all(publication(17));

    let mut actor_a = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-a".to_string(),
        actor_mode: ActorMode::Training,
        tokens_per_second: 1_050,
        fixed_overhead_ms_per_batch: 12,
    });
    actor_a.activate_policy(publication(17));
    let shard = rollout_shard("actor-a", 4, 17);
    let reward = FixedRewardModel {
        latency_ms: 8,
        score_micros: 100_000,
    };
    let verifier = FixedVerifier {
        latency_ms: 120,
        verdict: "pass",
    };

    let interrupted = actor_a
        .execute_shard(
            &shard,
            Some(&reward),
            Some(&verifier),
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
            &ExecutionControl {
                max_batches: Some(1),
            },
        )
        .expect("interrupt after first verifier batch");

    let decision = verifier_failover_decision("actor-a", "actor-b", "segment-1");
    let resumed = coordinator
        .resume_assignment_with_failover(
            FailoverAssignment {
                shard: &shard,
                recovery_point: &interrupted.recovery_point,
                decision: &decision,
            },
            Some(&reward),
            Some(&verifier),
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("resume after verifier failover");

    let trace = resumed.trace_envelope.expect("final trace");
    assert_eq!(trace.actor_device_id, "actor-b");
    assert_eq!(trace.sample_count, 4);
    assert_eq!(resumed.telemetry.slow_verifier_batches, 1);
}

#[test]
fn verifier_slowness_is_visible_in_rollout_telemetry() {
    let mut actor = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-a".to_string(),
        actor_mode: ActorMode::Training,
        tokens_per_second: 1_400,
        fixed_overhead_ms_per_batch: 10,
    });
    actor.activate_policy(publication(5));
    let shard = rollout_shard("actor-a", 4, 5);
    let verifier = FixedVerifier {
        latency_ms: 400,
        verdict: "pass",
    };

    let outcome = actor
        .execute_shard(
            &shard,
            None,
            Some(&verifier),
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 250,
            },
            &ExecutionControl { max_batches: None },
        )
        .expect("execute with slow verifier");

    assert_eq!(outcome.telemetry.slow_verifier_batches, 2);
    assert_eq!(outcome.telemetry.verifier_latency_ms, 800);
}

#[test]
fn stale_policy_and_version_skew_are_rejected_explicitly() {
    let mut actor = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-a".to_string(),
        actor_mode: ActorMode::Training,
        tokens_per_second: 900,
        fixed_overhead_ms_per_batch: 10,
    });
    actor.activate_policy(publication(6));

    let stale = rollout_shard("actor-a", 2, 7);
    let stale_error = actor
        .execute_shard(
            &stale,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("stale policy should fail");
    assert!(matches!(stale_error, RolloutError::StalePolicy { .. }));

    let skew = rollout_shard("actor-a", 2, 5);
    let skew_error = actor
        .execute_shard(
            &skew,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("version skew should fail");
    assert!(matches!(skew_error, RolloutError::VersionSkew { .. }));
}

#[test]
fn evaluation_only_actor_rejects_training_shards() {
    let mut actor = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-eval".to_string(),
        actor_mode: ActorMode::EvaluationOnly,
        tokens_per_second: 1_000,
        fixed_overhead_ms_per_batch: 10,
    });
    actor.activate_policy(PolicyPublication {
        evaluation_only: true,
        ..publication(3)
    });

    let shard = rollout_shard("actor-eval", 2, 3);
    let error = actor
        .execute_shard(
            &shard,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("training shard should be rejected");

    assert!(matches!(error, RolloutError::UnsupportedActorMode { .. }));
}

#[test]
fn actor_runtime_rejects_shards_assigned_to_another_device() {
    let mut actor = ActorRuntime::new(ActorRuntimeConfig {
        actor_device_id: "actor-a".to_string(),
        actor_mode: ActorMode::Training,
        tokens_per_second: 1_000,
        fixed_overhead_ms_per_batch: 10,
    });
    actor.activate_policy(publication(4));

    let shard = rollout_shard("actor-b", 2, 4);
    let error = actor
        .execute_shard(
            &shard,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("device mismatch should fail");

    assert!(matches!(error, RolloutError::ActorDeviceMismatch { .. }));
}

fn actor_failover_decision(
    lost_actor: &str,
    replacement_actor: &str,
    segment_id: &str,
) -> FailoverDecision {
    FailoverDecision {
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Actor,
        failure_kind: RecoveryFailureKind::HeartbeatLost,
        recovery_state: RecoveryState::Paused,
        role_state: RecoveryRoleState::ReplayingPartialWork,
        strategy: RegroupStrategy::Replace {
            lost_device_ids: vec![lost_actor.to_string()],
            replacement_device_ids: vec![replacement_actor.to_string()],
        },
        recovery: RecoveryStateMachineStatus {
            role: RoleKind::Actor,
            state: RecoveryRoleState::ReplayingPartialWork,
            failure_kind: RecoveryFailureKind::HeartbeatLost,
            lost_device_id: Some(lost_actor.to_string()),
            checkpoint_id: None,
        },
        pause: PausePlan {
            required: true,
            session_status: Some("paused".to_string()),
            work_queue_status: Some("recovery_blocked".to_string()),
            clear_lease: true,
            reason: Some("actor lost during rollout".to_string()),
        },
        resume: ResumePlan {
            mode: ResumeMode::RequiresPartialReplay,
            session_status: Some("resume_ready".to_string()),
            work_queue_status: Some("requeued".to_string()),
            next_state_owner_device_id: Some(replacement_actor.to_string()),
        },
        stale_work: StaleWorkReclamationPlan {
            actions: vec![StaleWorkAction::ReleaseLease, StaleWorkAction::RequeueSegment],
            lease_ids_to_clear: vec!["lease-1".to_string()],
            segment_ids_to_requeue: vec![segment_id.to_string()],
            transfer_ids_to_abort: Vec::new(),
        },
        checkpoint_fallback: CheckpointFallbackPlan {
            required: true,
            checkpoint_id: None,
            source_device_id: None,
            target_device_id: Some(replacement_actor.to_string()),
            reason: Some(CheckpointFallbackReason::LiveStateUnavailable),
        },
        telemetry: RecoveryTelemetry {
            degraded: true,
            operator_visible_reason: "recovering actor loss".to_string(),
            retry: RecoveryRetryStatus {
                attempt: 1,
                max_attempts: 3,
                next_retry_after_seconds: 30,
                cooldown_until: Some("2026-07-01T01:00:00Z".to_string()),
            },
            timeline: vec![RecoveryTimelineEvent {
                sequence: 1,
                state: RecoveryRoleState::ReplayingPartialWork,
                observed_at: "2026-07-01T00:30:00Z".to_string(),
                detail: "actor failover planned".to_string(),
            }],
        },
        updated_plan: None,
        target_group_id: Some("group-1".to_string()),
        target_segment_id: Some(segment_id.to_string()),
        target_participant_device_ids: vec![replacement_actor.to_string()],
        transfer_source_device_id: Some(lost_actor.to_string()),
        replica_updates: vec![DeviceStatusUpdate {
            device_id: lost_actor.to_string(),
            status: "failed".to_string(),
            last_error: Some("actor lost".to_string()),
        }],
        role_group_updates: vec![DeviceStatusUpdate {
            device_id: replacement_actor.to_string(),
            status: "joining".to_string(),
            last_error: None,
        }],
        reason: "actor role loss failover".to_string(),
    }
}

fn verifier_failover_decision(
    lost_actor: &str,
    replacement_actor: &str,
    segment_id: &str,
) -> FailoverDecision {
    FailoverDecision {
        workload_kind: WorkloadKind::RlRollout,
        role: RoleKind::Verifier,
        failure_kind: RecoveryFailureKind::VerifierUnavailable,
        recovery_state: RecoveryState::Paused,
        role_state: RecoveryRoleState::AwaitingReplacement,
        strategy: RegroupStrategy::Replace {
            lost_device_ids: vec![lost_actor.to_string()],
            replacement_device_ids: vec![replacement_actor.to_string()],
        },
        recovery: RecoveryStateMachineStatus {
            role: RoleKind::Verifier,
            state: RecoveryRoleState::AwaitingReplacement,
            failure_kind: RecoveryFailureKind::VerifierUnavailable,
            lost_device_id: Some(lost_actor.to_string()),
            checkpoint_id: None,
        },
        pause: PausePlan {
            required: true,
            session_status: Some("paused".to_string()),
            work_queue_status: Some("recovery_blocked".to_string()),
            clear_lease: true,
            reason: Some("verifier lost during rollout".to_string()),
        },
        resume: ResumePlan {
            mode: ResumeMode::Immediate,
            session_status: Some("resume_ready".to_string()),
            work_queue_status: Some("resume_ready".to_string()),
            next_state_owner_device_id: Some(replacement_actor.to_string()),
        },
        stale_work: StaleWorkReclamationPlan {
            actions: vec![StaleWorkAction::ReleaseLease, StaleWorkAction::RequeueSegment],
            lease_ids_to_clear: vec!["lease-2".to_string()],
            segment_ids_to_requeue: vec![segment_id.to_string()],
            transfer_ids_to_abort: Vec::new(),
        },
        checkpoint_fallback: CheckpointFallbackPlan {
            required: false,
            checkpoint_id: None,
            source_device_id: None,
            target_device_id: Some(replacement_actor.to_string()),
            reason: None,
        },
        telemetry: RecoveryTelemetry {
            degraded: true,
            operator_visible_reason: "recovering verifier loss".to_string(),
            retry: RecoveryRetryStatus {
                attempt: 1,
                max_attempts: 3,
                next_retry_after_seconds: 30,
                cooldown_until: Some("2026-07-01T01:05:00Z".to_string()),
            },
            timeline: vec![RecoveryTimelineEvent {
                sequence: 1,
                state: RecoveryRoleState::AwaitingReplacement,
                observed_at: "2026-07-01T00:35:00Z".to_string(),
                detail: "verifier failover planned".to_string(),
            }],
        },
        updated_plan: None,
        target_group_id: Some("group-1".to_string()),
        target_segment_id: Some(segment_id.to_string()),
        target_participant_device_ids: vec![replacement_actor.to_string()],
        transfer_source_device_id: Some(lost_actor.to_string()),
        replica_updates: vec![DeviceStatusUpdate {
            device_id: lost_actor.to_string(),
            status: "failed".to_string(),
            last_error: Some("verifier lost".to_string()),
        }],
        role_group_updates: vec![DeviceStatusUpdate {
            device_id: replacement_actor.to_string(),
            status: "joining".to_string(),
            last_error: None,
        }],
        reason: "verifier role loss failover".to_string(),
    }
}
