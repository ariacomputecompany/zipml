use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use rollout::{
    ActorAssignment, ActorRuntime, ActorRuntimeConfig, BatchExecutionPolicy,
    DistributedRolloutCoordinator, ExecutionControl, ExecutionDisposition, FailoverAssignment,
    ParityProbeClient, PytorchRolloutAssets, PytorchRolloutBackend, PytorchRolloutConfig,
    RewardModelClient, RewardResult, RolloutError, RolloutGenerationBackend,
    RolloutRuntimeIdentity, RolloutRuntimeSecurity, TrainerWorkerControlPlane, VerifierClient,
    VerifierResult,
};
use shared::{
    ActorMode, ArtifactAccessPolicyRecord, CheckpointFallbackPlan, CheckpointFallbackReason,
    DeviceStatusUpdate, DistributedRolloutWeightRefitOutcome, FailoverDecision, PausePlan,
    PeerConnectivityPolicyRecord, PolicyPublication, RecoveryFailureKind, RecoveryRetryStatus,
    RecoveryRoleState, RecoveryState, RecoveryStateMachineStatus, RecoveryTelemetry,
    RecoveryTimelineEvent, RegroupStrategy, ResumeMode, ResumePlan, RoleKind,
    RolePermissionPolicyRecord, RolloutLongTailPolicy, RolloutMemoryRegion,
    RolloutParityMeasurement, RolloutParityPolicy, RolloutPrompt, RolloutRefitStepKind,
    RolloutRoutingProvenance, RolloutShardSpec, RolloutWeightRefitMethod, RolloutWeightRefitPolicy,
    RolloutWeightRefitRequest, RolloutWeightRefitSource, RuntimeSecuritySnapshot, StaleWorkAction,
    StaleWorkReclamationPlan, TrainerWorkerProtocol, WorkerTrustRecord, WorkloadKind,
};
use time::OffsetDateTime;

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

struct FixedParityProbe {
    drift_micros: u64,
}

impl ParityProbeClient for FixedParityProbe {
    fn measure_batch(
        &self,
        _shard: &RolloutShardSpec,
        prompts: &[RolloutPrompt],
    ) -> Result<(Vec<RolloutParityMeasurement>, u64), RolloutError> {
        Ok((
            prompts
                .iter()
                .map(|prompt| RolloutParityMeasurement {
                    prompt_id: prompt.prompt_id.clone(),
                    observed_logprob_drift_micros: self.drift_micros,
                })
                .collect(),
            7,
        ))
    }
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
        weight_version_label: Some(format!("weights-{sequence}")),
        parity_policy: RolloutParityPolicy::default(),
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
        engine_control: Default::default(),
        weight_refit: RolloutWeightRefitPolicy::default(),
        parity_policy: RolloutParityPolicy::default(),
        routing_provenance: RolloutRoutingProvenance::default(),
        long_tail: RolloutLongTailPolicy::default(),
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

fn refit_request(
    method: RolloutWeightRefitMethod,
    sequence: u64,
    label: &str,
) -> RolloutWeightRefitRequest {
    let source = match method {
        RolloutWeightRefitMethod::FromDisk => RolloutWeightRefitSource::FromDisk {
            storage_uri: format!("file:///Users/deepsaint/.zipml/weights/{label}.safetensors"),
            content_hash: format!("hash-{label}"),
        },
        RolloutWeightRefitMethod::FromTensor => RolloutWeightRefitSource::FromTensor {
            tensor_bundle_id: format!("tensor-bundle-{label}"),
            tensor_count: 4,
        },
        RolloutWeightRefitMethod::FromDistributed => RolloutWeightRefitSource::FromDistributed {
            update_group_id: format!("group-{label}"),
            coordinator_device_id: "actor-a".to_string(),
            participant_device_ids: vec!["actor-a".to_string(), "actor-b".to_string()],
        },
    };
    RolloutWeightRefitRequest {
        refit_id: format!("refit-{label}"),
        rollout_session_id: "session-1".to_string(),
        policy_sequence: sequence,
        target_weight_version_label: label.to_string(),
        policy: RolloutWeightRefitPolicy {
            method,
            flush_cache: true,
            abort_all_requests: true,
            keep_paused: false,
            recapture_execution_graph: true,
            update_group_backend: Some("zipml-rollout-test-fixture".to_string()),
        },
        source,
        requested_at: "2026-07-01T00:00:10Z".to_string(),
    }
}

#[test]
fn rollout_throughput_batches_across_actors() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-a".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_200,
                fixed_overhead_ms_per_batch: 20,
            },
            actor_identity("actor-a"),
            runtime_security("actor-a"),
        ),
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-b".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_500,
                fixed_overhead_ms_per_batch: 20,
            },
            actor_identity("actor-b"),
            runtime_security("actor-b"),
        ),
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
fn rollout_coordinator_scales_large_fanout_throughput() {
    let actor_ids = (0..6)
        .map(|idx| format!("actor-fanout-{idx}"))
        .collect::<Vec<_>>();
    let sequence = 31;
    let mut actors = actor_ids
        .iter()
        .enumerate()
        .map(|(idx, actor_id)| {
            let mut actor = ActorRuntime::test_fixture(
                ActorRuntimeConfig {
                    actor_device_id: actor_id.clone(),
                    actor_mode: ActorMode::Training,
                    tokens_per_second: 1_200 + (idx as u32 * 100),
                    fixed_overhead_ms_per_batch: 15,
                },
                actor_identity(actor_id),
                fanout_runtime_security(actor_id, &[rollout_trace_id(actor_id, sequence)]),
            );
            actor.activate_policy(publication(sequence));
            actor
        })
        .collect::<Vec<_>>();
    let mut coordinator = DistributedRolloutCoordinator::new(std::mem::take(&mut actors));
    let shards = actor_ids
        .iter()
        .map(|actor_id| rollout_shard(actor_id, 12, sequence))
        .collect::<Vec<_>>();
    let assignments = actor_ids
        .iter()
        .zip(shards.iter())
        .map(|(actor_id, shard)| ActorAssignment {
            actor_device_id: actor_id.as_str(),
            shard,
            recovery_point: None,
        })
        .collect::<Vec<_>>();
    let reward = FixedRewardModel {
        latency_ms: 10,
        score_micros: 400_000,
    };

    let telemetry = coordinator
        .execute_assignments(
            &assignments,
            Some(&reward),
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 4,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("fanout rollout should succeed");

    assert_eq!(telemetry.actor_count, 6);
    assert_eq!(telemetry.shard_count, 6);
    assert_eq!(telemetry.total_samples, 72);
    assert_eq!(telemetry.total_batches, 18);
    assert_eq!(telemetry.stale_policy_events, 0);
    assert_eq!(telemetry.version_skew_events, 0);
    assert_eq!(telemetry.per_actor.len(), 6);
    assert!(telemetry.aggregate_samples_per_second_micros > 0);
    assert!(telemetry.aggregate_tokens_per_second_micros > 0);
}

#[test]
fn actor_loss_recovery_continues_unfinished_rollout() {
    let mut actor_a = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
    let mut actor_b = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-b".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_100,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-b"),
        runtime_security("actor-b"),
    );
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
fn rollout_engine_controls_pause_resume_memory_and_continue_generation() {
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-control".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-control"),
        fanout_runtime_security("actor-control", &[rollout_trace_id("actor-control", 29)]),
    );
    actor.activate_policy(publication(29));

    let shard = rollout_shard("actor-control", 5, 29);
    let reward = FixedRewardModel {
        latency_ms: 10,
        score_micros: 250_000,
    };

    let paused = actor
        .pause_generation(
            &shard,
            Some(&reward),
            None,
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("pause generation");
    assert_eq!(
        paused.disposition,
        ExecutionDisposition::InterruptedForRecovery
    );
    assert_eq!(paused.recovery_point.completed_prompt_ids.len(), 2);
    assert!(actor.ready_for_idle_handoff());

    let paused_status = actor.rollout_engine_status();
    assert_eq!(paused_status.paused_request_count, 1);
    assert_eq!(paused_status.resumed_request_count, 0);
    assert_eq!(
        paused_status
            .model_sync
            .as_ref()
            .and_then(|status| status.active_weight_version_label.as_deref()),
        Some("weights-29")
    );
    assert!(paused_status
        .memory_regions
        .iter()
        .any(|region| region.region == RolloutMemoryRegion::Weights && region.resident));

    actor
        .release_memory(
            &shard,
            &[
                RolloutMemoryRegion::Weights,
                RolloutMemoryRegion::Activations,
            ],
        )
        .expect("release memory");
    let released_status = actor.rollout_engine_status();
    assert!(released_status
        .memory_regions
        .iter()
        .any(|region| region.region == RolloutMemoryRegion::Weights && !region.resident));

    actor
        .resume_memory(
            &shard,
            &[
                RolloutMemoryRegion::Weights,
                RolloutMemoryRegion::Activations,
            ],
        )
        .expect("resume memory");
    let resumed = actor
        .continue_generation(
            &shard,
            Some(&reward),
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("continue generation");
    assert_eq!(resumed.disposition, ExecutionDisposition::Completed);
    assert_eq!(
        resumed
            .trace_envelope
            .as_ref()
            .expect("trace envelope")
            .sample_count,
        5
    );
    let trace = resumed.trace_envelope.as_ref().expect("trace envelope");
    assert_eq!(trace.rollout_backend, "zipml-rollout-test-fixture");
    assert!(trace
        .samples
        .iter()
        .all(|sample| sample.policy_logprob_micros.is_some()));
    assert!(trace
        .samples
        .iter()
        .all(|sample| sample.completion_text.contains("rollout-test-fixture")));

    let final_status = actor.rollout_engine_status();
    assert_eq!(final_status.paused_request_count, 1);
    assert_eq!(final_status.resumed_request_count, 1);
    assert_eq!(
        final_status.bound_tokenizer_id.as_deref(),
        Some("zipml-test-fixture:7:0")
    );
    assert!(final_status
        .memory_regions
        .iter()
        .any(|region| region.region == RolloutMemoryRegion::Weights && region.resident));
    assert!(matches!(
        actor.continue_generation(
            &shard,
            Some(&reward),
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        ),
        Err(RolloutError::MissingPausedContinuation { .. })
    ));
}

#[test]
fn rollout_backend_supplies_native_reward_and_verifier_roles_when_versions_are_present() {
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
    actor.activate_policy(publication(29));
    let mut shard = rollout_shard("actor-a", 3, 29);
    shard.routing_provenance = RolloutRoutingProvenance {
        routing_family: Some("moe_top2".to_string()),
        routing_artifact_id: None,
        router_contract_hash: Some("router-contract-v1".to_string()),
        expert_count: Some(2),
    };

    let interrupted = actor
        .pause_generation(
            &shard,
            None,
            None,
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 10,
            },
        )
        .expect("pause generation with native auxiliary roles");

    assert_eq!(
        interrupted.disposition,
        ExecutionDisposition::InterruptedForRecovery
    );
    assert_eq!(interrupted.telemetry.sample_count, 2);
    assert!(interrupted
        .recovery_point
        .completed_samples
        .iter()
        .all(|sample| sample.reward.is_some() && sample.verifier.is_some()));

    let paused_status = actor.rollout_engine_status();
    assert_eq!(paused_status.active_routing_artifact_id, None);
    assert_eq!(paused_status.pending_prompt_count, 1);
    assert!(paused_status.draining);
}

#[test]
fn rollout_weight_refit_aborts_paused_requests_and_publishes_steps() {
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-refit".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-refit"),
        fanout_runtime_security("actor-refit", &[rollout_trace_id("actor-refit", 31)]),
    );
    actor.activate_policy(publication(31));
    let shard = rollout_shard("actor-refit", 5, 31);
    let reward = FixedRewardModel {
        latency_ms: 10,
        score_micros: 250_000,
    };
    actor
        .pause_generation(
            &shard,
            Some(&reward),
            None,
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("pause generation");

    let outcome = actor
        .apply_weight_refit(
            &shard,
            &refit_request(RolloutWeightRefitMethod::FromTensor, 31, "weights-31b"),
            9,
        )
        .expect("apply refit");

    assert_eq!(outcome.requests_aborted, 1);
    assert!(outcome.cache_invalidated);
    assert!(outcome.recaptured_execution_graph);
    assert_eq!(outcome.publications.len(), 6);
    assert!(outcome
        .publications
        .iter()
        .any(|step| step.step_kind == RolloutRefitStepKind::RequestsAborted));
    let status = actor.rollout_engine_status();
    assert_eq!(
        status
            .model_sync
            .as_ref()
            .and_then(|sync| sync.active_weight_version_label.as_deref()),
        Some("weights-31b")
    );
    assert_eq!(
        status.model_sync.as_ref().and_then(|sync| sync.method),
        Some(RolloutWeightRefitMethod::FromTensor)
    );
    assert_eq!(
        status
            .model_sync
            .as_ref()
            .and_then(|sync| sync.propagation_lag_ms),
        Some(9)
    );
    assert_eq!(
        status.model_sync.as_ref().map(|sync| sync.phase),
        Some(shared::ModelSyncPhase::Active)
    );
}

#[test]
fn parity_drift_rejects_rollout_when_policy_requires_strict_match() {
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-parity-reject".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-parity-reject"),
        runtime_security("actor-parity-reject"),
    );
    actor.activate_policy(publication(41));
    let mut shard = rollout_shard("actor-parity-reject", 2, 41);
    shard.parity_policy.max_logprob_drift_micros = 10;

    let error = actor
        .execute_shard(
            &shard,
            None,
            None,
            Some(&FixedParityProbe { drift_micros: 25 }),
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("strict parity drift should fail");

    assert!(matches!(error, RolloutError::ParityDriftExceeded { .. }));
}

#[test]
fn parity_drift_recycles_prompts_when_policy_allows_mitigation() {
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-parity-recycle".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-parity-recycle"),
        runtime_security("actor-parity-recycle"),
    );
    actor.activate_policy(publication(42));
    let mut shard = rollout_shard("actor-parity-recycle", 3, 42);
    shard.parity_policy.max_logprob_drift_micros = 10;
    shard.parity_policy.mitigation = shared::RolloutParityMitigation::MaskedImportanceSampling;

    let outcome = actor
        .execute_shard(
            &shard,
            None,
            None,
            Some(&FixedParityProbe { drift_micros: 25 }),
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect("mitigated parity drift should recycle");

    assert_eq!(
        outcome.disposition,
        ExecutionDisposition::InterruptedForRecovery
    );
    assert_eq!(outcome.telemetry.parity_drift_rejections, 3);
    assert_eq!(outcome.telemetry.recycled_trajectories, 3);
    assert_eq!(outcome.telemetry.max_observed_logprob_drift_micros, 25);
    assert_eq!(outcome.recovery_point.pending_prompt_ids.len(), 3);
}

#[test]
fn distributed_rollout_pipeline_applies_parity_probe_across_assignments() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-parity-coord".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-parity-coord"),
        runtime_security("actor-parity-coord"),
    )]);
    coordinator.activate_policy_all(publication(43));
    let mut shard = rollout_shard("actor-parity-coord", 2, 43);
    shard.parity_policy.max_logprob_drift_micros = 10;
    shard.parity_policy.mitigation = shared::RolloutParityMitigation::TruncatedImportanceSampling;

    let telemetry = coordinator
        .execute_assignments(
            &[ActorAssignment {
                actor_device_id: "actor-parity-coord",
                shard: &shard,
                recovery_point: None,
            }],
            None,
            None,
            Some(&FixedParityProbe { drift_micros: 25 }),
            &BatchExecutionPolicy::default(),
        )
        .expect("coordinator parity probe should recycle");

    assert_eq!(telemetry.total_samples, 0);
    assert_eq!(telemetry.per_actor[0].parity_drift_rejections, 2);
    assert_eq!(telemetry.per_actor[0].recycled_trajectories, 2);
}

#[test]
fn distributed_rollout_coordinator_refits_all_actors() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-a".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_200,
                fixed_overhead_ms_per_batch: 20,
            },
            actor_identity("actor-a"),
            runtime_security("actor-a"),
        ),
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-b".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_100,
                fixed_overhead_ms_per_batch: 20,
            },
            actor_identity("actor-b"),
            runtime_security("actor-b"),
        ),
    ]);
    coordinator.activate_policy_all(publication(37));
    let shard_a = rollout_shard("actor-a", 2, 37);
    let shard_b = rollout_shard("actor-b", 2, 37);

    let outcome: DistributedRolloutWeightRefitOutcome = coordinator
        .apply_weight_refit_all(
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
            &refit_request(RolloutWeightRefitMethod::FromDistributed, 37, "weights-37b"),
        )
        .expect("distributed refit");

    assert_eq!(outcome.actor_count, 2);
    assert_eq!(outcome.actor_outcomes.len(), 2);
    assert!(outcome.max_refit_propagation_lag_ms > 0);
    assert_eq!(outcome.publications.len(), 12);
    assert!(outcome
        .publications
        .iter()
        .any(|step| step.step_kind == RolloutRefitStepKind::Completed));
}

#[test]
fn distributed_refit_failure_rolls_back_successful_actors_and_restores_paused_work() {
    let mut actor_a = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
    let mut actor_b = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-b".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-b"),
        runtime_security("actor-b"),
    );
    actor_a.activate_policy(publication(51));
    actor_b.activate_policy(publication(50));

    let shard_a = rollout_shard("actor-a", 4, 51);
    let shard_b = rollout_shard("actor-b", 4, 51);
    let reward = FixedRewardModel {
        latency_ms: 10,
        score_micros: 250_000,
    };
    let interrupted = actor_a
        .pause_generation(
            &shard_a,
            Some(&reward),
            None,
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("pause actor a before refit");
    assert_eq!(interrupted.recovery_point.completed_prompt_ids.len(), 2);

    let mut coordinator = DistributedRolloutCoordinator::new(vec![actor_a, actor_b]);
    let error = coordinator
        .apply_weight_refit_all(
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
            &refit_request(RolloutWeightRefitMethod::FromDistributed, 51, "weights-51b"),
        )
        .expect_err("partial fanout refit should rollback");

    match error {
        RolloutError::DistributedRefitFailed {
            failed_actor_device_id,
            rolled_back_actor_device_ids,
            ..
        } => {
            assert_eq!(failed_actor_device_id, "actor-b");
            assert_eq!(rolled_back_actor_device_ids, vec!["actor-a".to_string()]);
        }
        other => panic!("unexpected error: {other}"),
    }

    let actor_a_status = coordinator
        .actor_rollout_engine_status("actor-a")
        .expect("actor a status");
    assert_eq!(
        actor_a_status
            .model_sync
            .as_ref()
            .and_then(|status| status.active_weight_version_label.as_deref()),
        Some("weights-51")
    );
    assert_eq!(
        coordinator.actor_paused_recovery_point_count("actor-a"),
        Some(1)
    );
    assert!(coordinator
        .actor_refit_publications("actor-a")
        .expect("actor a publications")
        .iter()
        .any(|step| step.step_kind == RolloutRefitStepKind::RolledBack));
}

#[test]
fn actor_failover_decision_reassigns_shard_through_coordinator() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-a".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_000,
                fixed_overhead_ms_per_batch: 15,
            },
            actor_identity("actor-a"),
            runtime_security("actor-a"),
        ),
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-b".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_100,
                fixed_overhead_ms_per_batch: 15,
            },
            actor_identity("actor-b"),
            runtime_security("actor-b"),
        ),
    ]);
    coordinator.activate_policy_all(publication(13));

    let mut actor_a = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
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
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-a".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_050,
                fixed_overhead_ms_per_batch: 12,
            },
            actor_identity("actor-a"),
            runtime_security("actor-a"),
        ),
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-b".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_050,
                fixed_overhead_ms_per_batch: 12,
            },
            actor_identity("actor-b"),
            runtime_security("actor-b"),
        ),
    ]);
    coordinator.activate_policy_all(publication(17));

    let mut actor_a = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_050,
            fixed_overhead_ms_per_batch: 12,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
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
            None,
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
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_400,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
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
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 900,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
    actor.activate_policy(publication(6));

    let stale = rollout_shard("actor-a", 2, 7);
    let stale_error = actor
        .execute_shard(
            &stale,
            None,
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
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("version skew should fail");
    assert!(matches!(skew_error, RolloutError::VersionSkew { .. }));
}

#[test]
fn coordinator_accounts_skew_events_without_aborting_healthy_assignments() {
    let mut stale_actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-stale".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 900,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-stale"),
        runtime_security("actor-stale"),
    );
    stale_actor.activate_policy(publication(6));
    let mut ahead_actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-ahead".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 900,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-ahead"),
        runtime_security("actor-ahead"),
    );
    ahead_actor.activate_policy(publication(8));
    let mut healthy_actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-healthy".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_400,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-healthy"),
        runtime_security("actor-healthy"),
    );
    healthy_actor.activate_policy(publication(7));
    let mut coordinator =
        DistributedRolloutCoordinator::new(vec![stale_actor, ahead_actor, healthy_actor]);

    let stale_shard = rollout_shard("actor-stale", 2, 7);
    let ahead_shard = rollout_shard("actor-ahead", 2, 7);
    let healthy_shard = rollout_shard("actor-healthy", 4, 7);

    let telemetry = coordinator
        .execute_assignments(
            &[
                ActorAssignment {
                    actor_device_id: "actor-stale",
                    shard: &stale_shard,
                    recovery_point: None,
                },
                ActorAssignment {
                    actor_device_id: "actor-ahead",
                    shard: &ahead_shard,
                    recovery_point: None,
                },
                ActorAssignment {
                    actor_device_id: "actor-healthy",
                    shard: &healthy_shard,
                    recovery_point: None,
                },
            ],
            None,
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
        )
        .expect("healthy assignments should continue");

    assert_eq!(telemetry.stale_policy_events, 1);
    assert_eq!(telemetry.version_skew_events, 1);
    assert_eq!(telemetry.total_samples, 4);
    assert_eq!(telemetry.total_batches, 2);
    assert_eq!(telemetry.per_actor.len(), 3);
    assert!(telemetry
        .per_actor
        .iter()
        .any(|entry| entry.actor_device_id == "actor-stale"
            && entry.stale_policy_events == 1
            && entry.sample_count == 0));
    assert!(telemetry
        .per_actor
        .iter()
        .any(|entry| entry.actor_device_id == "actor-ahead"
            && entry.version_skew_events == 1
            && entry.sample_count == 0));
    assert!(telemetry
        .per_actor
        .iter()
        .any(|entry| entry.actor_device_id == "actor-healthy" && entry.sample_count == 4));
}

#[test]
fn evaluation_only_actor_rejects_training_shards() {
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-eval".to_string(),
            actor_mode: ActorMode::EvaluationOnly,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-eval"),
        runtime_security("actor-eval"),
    );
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
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("training shard should be rejected");

    assert!(matches!(error, RolloutError::UnsupportedActorMode { .. }));
}

#[test]
fn actor_runtime_rejects_shards_assigned_to_another_device() {
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
    actor.activate_policy(publication(4));

    let shard = rollout_shard("actor-b", 2, 4);
    let error = actor
        .execute_shard(
            &shard,
            None,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("device mismatch should fail");

    assert!(matches!(error, RolloutError::ActorDeviceMismatch { .. }));
}

#[test]
fn rollout_runtime_rejects_replay_write_without_security_grant() {
    let mut security = runtime_security("actor-a");
    security
        .snapshot
        .worker_trust
        .as_mut()
        .expect("trust")
        .allow_untrusted_artifact_write = false;
    security
        .snapshot
        .artifact_policies
        .retain(|policy| policy.resource_kind != "replay_trace");
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_200,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-a"),
        security,
    );
    actor.activate_policy(publication(21));

    let error = actor
        .execute_shard(
            &rollout_shard("actor-a", 2, 21),
            None,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("replay trace write should be denied");

    assert!(matches!(
        error,
        RolloutError::SecurityDenied {
            action: shared::SensitiveActionKind::WriteArtifact,
            ..
        }
    ));
}

#[test]
fn rollout_runtime_rejects_pause_without_rollout_control_grant() {
    let mut security = runtime_security("actor-a");
    security.snapshot.role_policies[0]
        .allowed_capabilities
        .retain(|capability| capability != "manage_rollout");
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_200,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-a"),
        security,
    );
    actor.activate_policy(publication(29));

    let error = actor
        .pause_generation(
            &rollout_shard("actor-a", 2, 29),
            None,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
        )
        .expect_err("pause generation should require rollout control grant");

    assert!(matches!(
        error,
        RolloutError::SecurityDenied {
            action: shared::SensitiveActionKind::InterruptRollout,
            ..
        }
    ));
    let audit = actor.security_audits().last().expect("pause denial audit");
    assert_eq!(audit.action, shared::SensitiveActionKind::InterruptRollout);
    assert_eq!(audit.status, shared::AuthorizationStatus::Denied);
    assert_eq!(audit.resource_id.as_deref(), Some("session-1"));
}

#[test]
fn rollout_runtime_rejects_routing_artifact_without_security_grant() {
    let mut security = runtime_security("actor-a");
    security
        .snapshot
        .artifact_policies
        .retain(|policy| policy.resource_kind != "routing_provenance");
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_200,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-a"),
        security,
    );
    actor.activate_policy(publication(21));
    let mut shard = rollout_shard("actor-a", 2, 21);
    shard.routing_provenance = RolloutRoutingProvenance {
        routing_family: Some("moe_top2".to_string()),
        routing_artifact_id: Some("route-artifact-1".to_string()),
        router_contract_hash: Some("router-contract-hash".to_string()),
        expert_count: Some(16),
    };

    let error = actor
        .execute_shard(
            &shard,
            None,
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
            &ExecutionControl { max_batches: None },
        )
        .expect_err("routing artifact access should be denied");

    assert!(matches!(
        error,
        RolloutError::SecurityDenied {
            action: shared::SensitiveActionKind::ReadArtifact,
            ..
        }
    ));
    let audit = actor
        .security_audits()
        .iter()
        .rev()
        .find(|audit| audit.action == shared::SensitiveActionKind::ReadArtifact)
        .expect("routing artifact audit");
    assert_eq!(audit.status, shared::AuthorizationStatus::Denied);
    assert_eq!(
        audit.resource_kind,
        Some(shared::SecuredResourceKind::RoutingProvenance)
    );
    assert_eq!(audit.resource_id.as_deref(), Some("route-artifact-1"));
}

#[test]
fn rollout_runtime_rejects_distributed_refit_without_update_group_grant() {
    let mut security = runtime_security("actor-a");
    security
        .snapshot
        .artifact_policies
        .retain(|policy| policy.resource_kind != "update_group");
    let mut actor = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_200,
            fixed_overhead_ms_per_batch: 10,
        },
        actor_identity("actor-a"),
        security,
    );
    actor.activate_policy(publication(13));

    let error = actor
        .apply_weight_refit(
            &rollout_shard("actor-a", 2, 13),
            &refit_request(RolloutWeightRefitMethod::FromDistributed, 13, "weights-13b"),
            9,
        )
        .expect_err("distributed refit should require update group grant");

    assert!(matches!(
        error,
        RolloutError::SecurityDenied {
            action: shared::SensitiveActionKind::ApplyWeightRefit,
            ..
        }
    ));
    let audit = actor
        .security_audits()
        .iter()
        .rev()
        .find(|audit| {
            audit.action == shared::SensitiveActionKind::ApplyWeightRefit
                && audit.resource_kind == Some(shared::SecuredResourceKind::UpdateGroup)
        })
        .expect("update group denial audit");
    assert_eq!(audit.status, shared::AuthorizationStatus::Denied);
    assert_eq!(audit.resource_id.as_deref(), Some("group-weights-13b"));
}

#[test]
fn rollout_failover_rejects_blocked_peer_recovery_path() {
    let mut coordinator = DistributedRolloutCoordinator::new(vec![
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-a".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_000,
                fixed_overhead_ms_per_batch: 15,
            },
            actor_identity("actor-a"),
            runtime_security("actor-a"),
        ),
        ActorRuntime::test_fixture(
            ActorRuntimeConfig {
                actor_device_id: "actor-b".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_100,
                fixed_overhead_ms_per_batch: 15,
            },
            actor_identity("actor-b"),
            blocked_runtime_security("actor-b"),
        ),
    ]);
    coordinator.activate_policy_all(publication(23));

    let mut actor_a = ActorRuntime::test_fixture(
        ActorRuntimeConfig {
            actor_device_id: "actor-a".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_000,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-a"),
        runtime_security("actor-a"),
    );
    actor_a.activate_policy(publication(23));
    let shard = rollout_shard("actor-a", 4, 23);
    let interrupted = actor_a
        .execute_shard(
            &shard,
            None,
            None,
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

    let error = coordinator
        .resume_assignment_with_failover(
            FailoverAssignment {
                shard: &shard,
                recovery_point: &interrupted.recovery_point,
                decision: &actor_failover_decision("actor-a", "actor-b", "segment-1"),
            },
            None,
            None,
            None,
            &BatchExecutionPolicy::default(),
        )
        .expect_err("peer-blocked failover should be denied");

    assert!(matches!(
        error,
        RolloutError::SecurityDenied {
            action: shared::SensitiveActionKind::ConnectPeer,
            ..
        }
    ));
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
            actions: vec![
                StaleWorkAction::ReleaseLease,
                StaleWorkAction::RequeueSegment,
            ],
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
            actions: vec![
                StaleWorkAction::ReleaseLease,
                StaleWorkAction::RequeueSegment,
            ],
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

fn actor_identity(actor_device_id: &str) -> RolloutRuntimeIdentity {
    RolloutRuntimeIdentity {
        network_id: "net-1".to_string(),
        actor_device_id: actor_device_id.to_string(),
        role: RoleKind::Actor,
        workload_kind: WorkloadKind::RlRollout,
    }
}

fn runtime_security(actor_device_id: &str) -> RolloutRuntimeSecurity {
    RolloutRuntimeSecurity {
        snapshot: RuntimeSecuritySnapshot {
            worker_trust: Some(WorkerTrustRecord {
                device_id: actor_device_id.to_string(),
                network_id: "net-1".to_string(),
                pool_id: Some("pool-rollout".to_string()),
                trust_tier: "privileged".to_string(),
                attestation_mode: "signed_heartbeat".to_string(),
                allow_public_peering: false,
                allow_untrusted_artifact_write: false,
                allowed_roles: vec!["actor".to_string()],
                allowed_workloads: vec!["rl_rollout".to_string()],
                verified_at: "2026-07-01T00:00:00Z".to_string(),
                expires_at: None,
            }),
            role_policies: vec![RolePermissionPolicyRecord {
                rule_id: format!("{actor_device_id}-role"),
                network_id: "net-1".to_string(),
                role: "actor".to_string(),
                allowed_capabilities: vec![
                    "claim_role".to_string(),
                    "write_artifact".to_string(),
                    "manage_peers".to_string(),
                    "manage_rollout".to_string(),
                    "manage_distributed_updates".to_string(),
                ],
                required_trust_tier: "standard".to_string(),
                allowed_workloads: vec!["rl_rollout".to_string()],
                allow_cross_pool_claims: false,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            }],
            artifact_policies: rollout_runtime_policies(actor_device_id),
            peer_policies: vec![
                peer_policy(actor_device_id, "actor-a"),
                peer_policy(actor_device_id, "actor-b"),
                peer_policy(actor_device_id, "actor-stale"),
                peer_policy(actor_device_id, "actor-ahead"),
                peer_policy(actor_device_id, "actor-healthy"),
                peer_policy(actor_device_id, "actor-eval"),
            ],
        },
    }
}

fn blocked_runtime_security(actor_device_id: &str) -> RolloutRuntimeSecurity {
    let mut security = runtime_security(actor_device_id);
    security.snapshot.peer_policies.retain(|policy| {
        !(policy.source_device_id == actor_device_id && policy.target_device_id == "actor-a")
    });
    security
}

fn fanout_runtime_security(
    actor_device_id: &str,
    replay_trace_ids: &[String],
) -> RolloutRuntimeSecurity {
    RolloutRuntimeSecurity {
        snapshot: RuntimeSecuritySnapshot {
            worker_trust: Some(WorkerTrustRecord {
                device_id: actor_device_id.to_string(),
                network_id: "net-1".to_string(),
                pool_id: Some("pool-rollout".to_string()),
                trust_tier: "privileged".to_string(),
                attestation_mode: "signed_heartbeat".to_string(),
                allow_public_peering: false,
                allow_untrusted_artifact_write: false,
                allowed_roles: vec!["actor".to_string()],
                allowed_workloads: vec!["rl_rollout".to_string()],
                verified_at: "2026-07-01T00:00:00Z".to_string(),
                expires_at: None,
            }),
            role_policies: vec![RolePermissionPolicyRecord {
                rule_id: format!("{actor_device_id}-role"),
                network_id: "net-1".to_string(),
                role: "actor".to_string(),
                allowed_capabilities: vec![
                    "claim_role".to_string(),
                    "write_artifact".to_string(),
                    "manage_peers".to_string(),
                    "manage_rollout".to_string(),
                    "manage_distributed_updates".to_string(),
                ],
                required_trust_tier: "standard".to_string(),
                allowed_workloads: vec!["rl_rollout".to_string()],
                allow_cross_pool_claims: false,
                updated_at: "2026-07-01T00:00:00Z".to_string(),
            }],
            artifact_policies: replay_trace_ids
                .iter()
                .map(|replay_trace_id| ArtifactAccessPolicyRecord {
                    policy_id: format!("{actor_device_id}-{replay_trace_id}-write"),
                    network_id: "net-1".to_string(),
                    resource_kind: "replay_trace".to_string(),
                    resource_id: replay_trace_id.clone(),
                    access_mode: "write".to_string(),
                    allowed_roles: vec!["actor".to_string()],
                    allowed_device_ids: vec![actor_device_id.to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                })
                .chain(std::iter::once(ArtifactAccessPolicyRecord {
                    policy_id: format!("{actor_device_id}-session-1-admin"),
                    network_id: "net-1".to_string(),
                    resource_kind: "rollout_session".to_string(),
                    resource_id: "session-1".to_string(),
                    access_mode: "admin".to_string(),
                    allowed_roles: vec!["actor".to_string()],
                    allowed_device_ids: vec![actor_device_id.to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                }))
                .chain(std::iter::once(ArtifactAccessPolicyRecord {
                    policy_id: format!("{actor_device_id}-route-artifact-1-read"),
                    network_id: "net-1".to_string(),
                    resource_kind: "routing_provenance".to_string(),
                    resource_id: "route-artifact-1".to_string(),
                    access_mode: "read".to_string(),
                    allowed_roles: vec!["actor".to_string()],
                    allowed_device_ids: vec![actor_device_id.to_string()],
                    allowed_job_ids: Vec::new(),
                    require_same_network: true,
                    require_trusted_worker: true,
                    updated_at: "2026-07-01T00:00:00Z".to_string(),
                }))
                .collect(),
            peer_policies: Vec::new(),
        },
    }
}

fn rollout_trace_id(actor_device_id: &str, sequence: u64) -> String {
    format!(
        "trace-session-1-shard-{}-{}-{}",
        actor_device_id, sequence, sequence
    )
}

fn rollout_runtime_policies(actor_device_id: &str) -> Vec<ArtifactAccessPolicyRecord> {
    [
        "trace-session-1-shard-actor-a-5-5",
        "trace-session-1-shard-actor-a-7-7",
        "trace-session-1-shard-actor-a-11-11",
        "trace-session-1-shard-actor-a-13-13",
        "trace-session-1-shard-actor-a-17-17",
        "trace-session-1-shard-actor-a-21-21",
        "trace-session-1-shard-actor-a-23-23",
        "trace-session-1-shard-actor-b-7-7",
        "trace-session-1-shard-actor-b-11-11",
        "trace-session-1-shard-actor-b-13-13",
        "trace-session-1-shard-actor-b-17-17",
        "trace-session-1-shard-actor-stale-7-7",
        "trace-session-1-shard-actor-ahead-7-7",
        "trace-session-1-shard-actor-healthy-7-7",
    ]
    .into_iter()
    .map(|replay_trace_id| ArtifactAccessPolicyRecord {
        policy_id: format!("{actor_device_id}-{replay_trace_id}-write"),
        network_id: "net-1".to_string(),
        resource_kind: "replay_trace".to_string(),
        resource_id: replay_trace_id.to_string(),
        access_mode: "write".to_string(),
        allowed_roles: vec!["actor".to_string()],
        allowed_device_ids: vec![actor_device_id.to_string()],
        allowed_job_ids: Vec::new(),
        require_same_network: true,
        require_trusted_worker: true,
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    })
    .chain([
        ArtifactAccessPolicyRecord {
            policy_id: format!("{actor_device_id}-session-1-admin"),
            network_id: "net-1".to_string(),
            resource_kind: "rollout_session".to_string(),
            resource_id: "session-1".to_string(),
            access_mode: "admin".to_string(),
            allowed_roles: vec!["actor".to_string()],
            allowed_device_ids: vec![actor_device_id.to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        ArtifactAccessPolicyRecord {
            policy_id: format!("{actor_device_id}-route-artifact-1-read"),
            network_id: "net-1".to_string(),
            resource_kind: "routing_provenance".to_string(),
            resource_id: "route-artifact-1".to_string(),
            access_mode: "read".to_string(),
            allowed_roles: vec!["actor".to_string()],
            allowed_device_ids: vec![actor_device_id.to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        ArtifactAccessPolicyRecord {
            policy_id: format!("{actor_device_id}-group-weights-31b-admin"),
            network_id: "net-1".to_string(),
            resource_kind: "update_group".to_string(),
            resource_id: "group-weights-31b".to_string(),
            access_mode: "admin".to_string(),
            allowed_roles: vec!["actor".to_string()],
            allowed_device_ids: vec![actor_device_id.to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        ArtifactAccessPolicyRecord {
            policy_id: format!("{actor_device_id}-group-weights-13b-admin"),
            network_id: "net-1".to_string(),
            resource_kind: "update_group".to_string(),
            resource_id: "group-weights-13b".to_string(),
            access_mode: "admin".to_string(),
            allowed_roles: vec!["actor".to_string()],
            allowed_device_ids: vec![actor_device_id.to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        ArtifactAccessPolicyRecord {
            policy_id: format!("{actor_device_id}-group-weights-37b-admin"),
            network_id: "net-1".to_string(),
            resource_kind: "update_group".to_string(),
            resource_id: "group-weights-37b".to_string(),
            access_mode: "admin".to_string(),
            allowed_roles: vec!["actor".to_string()],
            allowed_device_ids: vec![actor_device_id.to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
        ArtifactAccessPolicyRecord {
            policy_id: format!("{actor_device_id}-group-weights-51b-admin"),
            network_id: "net-1".to_string(),
            resource_kind: "update_group".to_string(),
            resource_id: "group-weights-51b".to_string(),
            access_mode: "admin".to_string(),
            allowed_roles: vec!["actor".to_string()],
            allowed_device_ids: vec![actor_device_id.to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        },
    ])
    .collect()
}

#[test]
fn pytorch_rollout_backend_runs_against_live_torch_worker() {
    if !host_has_live_rollout_python_deps() {
        return;
    }
    let root = artifact_root("pytorch-live");
    let requests_dir = root.join("requests");
    let responses_dir = root.join("responses");
    let control_dir = root.join("control");
    let checkpoints_dir = control_dir.join("checkpoints");
    fs::create_dir_all(&requests_dir).expect("requests dir");
    fs::create_dir_all(&responses_dir).expect("responses dir");
    fs::create_dir_all(&checkpoints_dir).expect("checkpoints dir");
    let assets = rollout_assets(&root, "manifest-rollout-live");

    let runtime_generation = "runtime-gen-rollout-live-test";
    let mut child = spawn_rollout_worker(
        &root,
        &requests_dir,
        &responses_dir,
        &control_dir,
        &checkpoints_dir,
        runtime_generation,
    );

    let backend = PytorchRolloutBackend::new(
        assets,
        PytorchRolloutConfig {
            artifact_root: root.clone(),
        },
        TrainerWorkerControlPlane::new(
            requests_dir,
            responses_dir,
            Duration::from_secs(5),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            runtime_generation,
        ),
    )
    .expect("backend");
    let mut actor = ActorRuntime::with_backend(
        ActorRuntimeConfig {
            actor_device_id: "actor-live".to_string(),
            actor_mode: ActorMode::Training,
            tokens_per_second: 1_500,
            fixed_overhead_ms_per_batch: 15,
        },
        actor_identity("actor-live"),
        fanout_runtime_security("actor-live", &[rollout_trace_id("actor-live", 17)]),
        Box::new(backend),
    );
    actor.activate_policy(publication(17));
    let activated_status = actor.rollout_engine_status();
    assert!(activated_status
        .memory_regions
        .iter()
        .any(|region| region.region == RolloutMemoryRegion::Weights && region.resident));

    let mut shard = rollout_shard("actor-live", 4, 17);
    for (index, prompt) in shard.prompts.iter_mut().enumerate() {
        prompt.prompt_text = if index % 2 == 0 {
            "hello world".to_string()
        } else {
            "unsafe sample".to_string()
        };
    }
    let outcome = actor
        .execute_shard(
            &shard,
            None,
            None,
            None,
            None,
            &BatchExecutionPolicy {
                max_batch_size: 2,
                slow_verifier_threshold_ms: 100,
            },
            &ExecutionControl { max_batches: None },
        )
        .expect("execute shard");

    assert_eq!(outcome.telemetry.sample_count, 4);
    assert_eq!(outcome.recovery_point.completed_samples.len(), 4);
    assert!(outcome.telemetry.actor_compute_ms > 0);
    for sample in &outcome.recovery_point.completed_samples {
        assert!(!sample.completion_text.is_empty());
        assert!(!sample.prompt_text.is_empty());
        assert!(!sample.completion_token_ids.is_empty());
        assert!(sample.reward.is_some());
        assert!(sample.verifier.is_some());
    }
    let completed_status = actor.rollout_engine_status();
    assert!(completed_status
        .memory_regions
        .iter()
        .any(|region| region.region == RolloutMemoryRegion::KvCache && !region.resident));

    actor
        .release_memory(
            &shard,
            &[
                RolloutMemoryRegion::Weights,
                RolloutMemoryRegion::RoutingCache,
            ],
        )
        .expect("release memory");
    let released_status = actor.rollout_engine_status();
    assert!(released_status
        .memory_regions
        .iter()
        .any(|region| region.region == RolloutMemoryRegion::Weights && !region.resident));

    actor
        .resume_memory(&shard, &[RolloutMemoryRegion::Weights])
        .expect("resume memory");
    let resumed_status = actor.rollout_engine_status();
    assert!(resumed_status
        .memory_regions
        .iter()
        .any(|region| region.region == RolloutMemoryRegion::Weights && region.resident));

    let live_weights = root.join("weights-live.safetensors");
    let live_hash = write_rollout_asset(&live_weights, "manifest-rollout-live", "refit");
    let mut refit_request = refit_request(RolloutWeightRefitMethod::FromDisk, 17, "live");
    refit_request.policy.update_group_backend = Some("pytorch_rollout".to_string());
    if let shared::RolloutWeightRefitSource::FromDisk {
        storage_uri,
        content_hash,
    } = &mut refit_request.source
    {
        *storage_uri = format!("file://{}", live_weights.display());
        *content_hash = live_hash;
    }
    let refit = actor
        .apply_weight_refit(&shard, &refit_request, 14)
        .expect("apply weight refit");
    assert_eq!(refit.weight_version_label, "live");
    let refit_status = actor.rollout_engine_status();
    assert_eq!(
        refit_status
            .model_sync
            .as_ref()
            .and_then(|status| status.active_weight_version_label.as_deref()),
        Some("live")
    );

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn pytorch_rollout_backend_rejects_missing_asset_manifest_file() {
    if !host_has_live_rollout_python_deps() {
        return;
    }
    let root = artifact_root("pytorch-live-missing-asset");
    let requests_dir = root.join("requests");
    let responses_dir = root.join("responses");
    let control_dir = root.join("control");
    let checkpoints_dir = control_dir.join("checkpoints");
    fs::create_dir_all(&requests_dir).expect("requests dir");
    fs::create_dir_all(&responses_dir).expect("responses dir");
    fs::create_dir_all(&checkpoints_dir).expect("checkpoints dir");
    let mut assets = rollout_assets(&root, "manifest-rollout-missing");
    fs::remove_file(root.join("policy-model.safetensors")).expect("remove policy asset");
    assets
        .manifest
        .as_mut()
        .expect("manifest")
        .policy_model
        .path = "policy-model.safetensors".to_string();

    let runtime_generation = "runtime-gen-rollout-missing-asset";
    let mut child = spawn_rollout_worker(
        &root,
        &requests_dir,
        &responses_dir,
        &control_dir,
        &checkpoints_dir,
        runtime_generation,
    );

    let mut backend = PytorchRolloutBackend::new(
        assets,
        PytorchRolloutConfig {
            artifact_root: root.clone(),
        },
        TrainerWorkerControlPlane::new(
            requests_dir,
            responses_dir,
            Duration::from_secs(5),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            runtime_generation,
        ),
    )
    .expect("backend");
    let error = backend
        .start_worker_session(
            &actor_identity("actor-live"),
            &ActorRuntimeConfig {
                actor_device_id: "actor-live".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_500,
                fixed_overhead_ms_per_batch: 15,
            },
        )
        .expect_err("missing asset should fail session start");
    assert!(error.to_string().contains("policy_model"));
    assert!(error.to_string().contains("missing"));

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn pytorch_rollout_backend_fails_logprob_capture_without_reference_asset() {
    if !host_has_live_rollout_python_deps() {
        return;
    }
    let root = artifact_root("pytorch-live-missing-reference");
    let requests_dir = root.join("requests");
    let responses_dir = root.join("responses");
    let control_dir = root.join("control");
    let checkpoints_dir = control_dir.join("checkpoints");
    fs::create_dir_all(&requests_dir).expect("requests dir");
    fs::create_dir_all(&responses_dir).expect("responses dir");
    fs::create_dir_all(&checkpoints_dir).expect("checkpoints dir");
    let mut assets = rollout_assets(&root, "manifest-rollout-reference");
    assets.manifest.as_mut().expect("manifest").reference_model = None;

    let runtime_generation = "runtime-gen-rollout-reference";
    let mut child = spawn_rollout_worker(
        &root,
        &requests_dir,
        &responses_dir,
        &control_dir,
        &checkpoints_dir,
        runtime_generation,
    );

    let mut backend = PytorchRolloutBackend::new(
        assets,
        PytorchRolloutConfig {
            artifact_root: root.clone(),
        },
        TrainerWorkerControlPlane::new(
            requests_dir,
            responses_dir,
            Duration::from_secs(5),
            TrainerWorkerProtocol::ZipmlTrainerWorkerV1,
            runtime_generation,
        ),
    )
    .expect("backend");
    let binding = backend
        .start_worker_session(
            &actor_identity("actor-live"),
            &ActorRuntimeConfig {
                actor_device_id: "actor-live".to_string(),
                actor_mode: ActorMode::Training,
                tokens_per_second: 1_500,
                fixed_overhead_ms_per_batch: 15,
            },
        )
        .expect("session start");
    backend.activate_policy(
        &binding,
        &publication(17),
        &RolloutRoutingProvenance::default(),
    );
    let shard = rollout_shard("actor-live", 1, 17);

    let error = backend
        .generate_batch(&binding, &shard, &shard.prompts)
        .expect_err("missing reference asset should fail generation");
    assert!(error.to_string().contains("reference_model"));

    let _ = child.kill();
    let _ = child.wait();
}

fn peer_policy(source_device_id: &str, target_device_id: &str) -> PeerConnectivityPolicyRecord {
    PeerConnectivityPolicyRecord {
        policy_id: format!("{source_device_id}-to-{target_device_id}"),
        network_id: "net-1".to_string(),
        source_device_id: source_device_id.to_string(),
        target_device_id: target_device_id.to_string(),
        disposition: "allow".to_string(),
        direction: "one_way".to_string(),
        reason: "authorized recovery path".to_string(),
        updated_at: "2026-07-01T00:00:00Z".to_string(),
    }
}

fn artifact_root(scope: &str) -> PathBuf {
    env::temp_dir().join(format!(
        "zipml-rollout-tests-{scope}-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    ))
}

fn host_has_live_rollout_python_deps() -> bool {
    let output = Command::new(test_python_bin())
        .arg("-c")
        .arg("import torch, safetensors, tokenizers")
        .output()
        .expect("probe python rollout deps");
    output.status.success()
}

fn rollout_assets(root: &Path, revision_identity: &str) -> PytorchRolloutAssets {
    fs::create_dir_all(root).expect("asset root");
    let manifest_json = root.join("rollout-assets.json");
    let status = Command::new(test_python_bin())
        .arg("-m")
        .arg("python.tests.rollout_assets")
        .arg("--root")
        .arg(root)
        .arg("--revision")
        .arg(revision_identity)
        .arg("--manifest-json")
        .arg(&manifest_json)
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .status()
        .expect("run rollout asset builder");
    assert!(status.success(), "rollout asset builder should succeed");
    let payload = fs::read_to_string(&manifest_json).expect("read rollout asset manifest json");
    serde_json::from_str(&payload).expect("deserialize rollout assets")
}

fn write_rollout_asset(path: &Path, revision_identity: &str, policy_variant: &str) -> String {
    let source_root = path
        .parent()
        .expect("refit asset parent")
        .join("refit-builder");
    let manifest_json = source_root.join("rollout-assets.json");
    fs::create_dir_all(&source_root).expect("refit builder dir");
    let status = Command::new(test_python_bin())
        .arg("-m")
        .arg("python.tests.rollout_assets")
        .arg("--root")
        .arg(&source_root)
        .arg("--revision")
        .arg(revision_identity)
        .arg("--policy-variant")
        .arg(policy_variant)
        .arg("--omit-reference")
        .arg("--omit-reward")
        .arg("--omit-verifier")
        .arg("--manifest-json")
        .arg(&manifest_json)
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .status()
        .expect("run refit asset builder");
    assert!(status.success(), "refit asset builder should succeed");
    let built_policy = source_root.join("policy-model.safetensors");
    fs::copy(&built_policy, path).expect("copy refit policy asset");
    let output = Command::new("sha256sum")
        .arg(path)
        .output()
        .expect("compute sha256");
    assert!(output.status.success(), "sha256sum should succeed");
    String::from_utf8(output.stdout)
        .expect("sha256 output utf8")
        .split_whitespace()
        .next()
        .expect("sha256 digest token")
        .to_string()
}

fn spawn_rollout_worker(
    root: &Path,
    requests_dir: &Path,
    responses_dir: &Path,
    control_dir: &Path,
    checkpoints_dir: &Path,
    runtime_generation: &str,
) -> std::process::Child {
    let worker_log = fs::File::create(root.join("torch-worker.log")).expect("log");
    let worker_err = worker_log.try_clone().expect("log clone");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let python_root = repo_root
        .join("python")
        .canonicalize()
        .expect("python root");
    let python_bin = test_python_bin();
    Command::new(&python_bin)
        .arg("-m")
        .arg("torch_worker")
        .arg("--poll-interval-ms")
        .arg("20")
        .current_dir(&repo_root)
        .env("PYTHONPATH", &python_root)
        .env("ZIPML_HOME", root)
        .env("ZIPML_NODE_ID", "node-test")
        .env("ZIPML_INSTALL_ID", "install-test")
        .env("ZIPML_WORKER_ID", "worker-rollout-live")
        .env("ZIPML_RUNTIME_FAMILY", "rollout")
        .env("ZIPML_TRAINER_PROTOCOL", "zipml_trainer_worker_v1")
        .env("ZIPML_RUNTIME_GENERATION", runtime_generation)
        .env("ZIPML_RUNTIME_VERSION", "0.1.0")
        .env("ZIPML_WORKER_CONTROL_DIR", control_dir)
        .env("ZIPML_WORKER_REQUESTS_DIR", requests_dir)
        .env("ZIPML_WORKER_RESPONSES_DIR", responses_dir)
        .env(
            "ZIPML_WORKER_HEARTBEAT_PATH",
            control_dir.join("heartbeat.json"),
        )
        .env("ZIPML_WORKER_HEALTH_PATH", control_dir.join("health.json"))
        .env(
            "ZIPML_WORKER_METRICS_PATH",
            control_dir.join("metrics.json"),
        )
        .env(
            "ZIPML_WORKER_TERMINAL_STATE_PATH",
            control_dir.join("terminal-state.json"),
        )
        .env("ZIPML_WORKER_CHECKPOINTS_DIR", checkpoints_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(worker_log))
        .stderr(Stdio::from(worker_err))
        .spawn()
        .expect("spawn torch worker")
}

fn test_python_bin() -> PathBuf {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    env::var("ZIPML_PYTHON_BIN")
        .map(PathBuf::from)
        .ok()
        .filter(|path| path.exists())
        .or_else(|| {
            [
                repo_root.join(".venv/bin/python"),
                repo_root.join(".venv-cpu-3/bin/python"),
            ]
            .into_iter()
            .find(|path| path.exists())
        })
        .unwrap_or_else(|| PathBuf::from("python3"))
}
