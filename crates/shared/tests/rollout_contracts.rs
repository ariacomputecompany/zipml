use shared::{
    ActorLifecycleState, ActorMode, DistributedRolloutWeightRefitOutcome, PolicyPublication,
    RewardAttachment, RolloutDeterminismMode, RolloutLongTailPolicy, RolloutParityMitigation,
    RolloutParityPolicy, RolloutPrompt, RolloutRecoveryPoint, RolloutRefitStepKind,
    RolloutRefitStepPublication, RolloutRoutingProvenance, RolloutSampleTrace, RolloutShardSpec,
    RolloutTelemetry, RolloutTraceEnvelope, RolloutWeightRefitMethod, RolloutWeightRefitOutcome,
    RolloutWeightRefitPolicy, RolloutWeightRefitRequest, RolloutWeightRefitSource,
    VerifierAttachment,
};

#[test]
fn rollout_contracts_round_trip() {
    let shard = RolloutShardSpec {
        rollout_shard_id: "rollout-1".to_string(),
        job_id: "job-1".to_string(),
        rollout_session_id: "session-1".to_string(),
        segment_id: "segment-1".to_string(),
        actor_device_id: "actor-1".to_string(),
        policy: PolicyPublication {
            publication_id: "pub-7".to_string(),
            job_id: "job-1".to_string(),
            model_version_id: "model-v2".to_string(),
            adapter_version_id: Some("adapter-v1".to_string()),
            policy_sequence: 7,
            created_at: "2026-07-01T00:00:00Z".to_string(),
            activated_at: Some("2026-07-01T00:00:05Z".to_string()),
            evaluation_only: false,
            weight_version_label: Some("weights-7".to_string()),
            parity_policy: RolloutParityPolicy::default(),
        },
        reference_model_version_id: Some("model-ref-v1".to_string()),
        reward_model_version_id: Some("reward-v1".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        actor_mode: ActorMode::Training,
        engine_control: Default::default(),
        weight_refit: RolloutWeightRefitPolicy::default(),
        parity_policy: RolloutParityPolicy::default(),
        routing_provenance: RolloutRoutingProvenance::default(),
        long_tail: RolloutLongTailPolicy::default(),
        prompts: vec![RolloutPrompt {
            prompt_id: "prompt-1".to_string(),
            prompt_text: "solve".to_string(),
            input_token_count: 16,
            max_output_tokens: 32,
        }],
    };
    let sample = RolloutSampleTrace {
        prompt_id: "prompt-1".to_string(),
        prompt_text: "solve".to_string(),
        input_token_count: 16,
        completion_token_ids: vec![4, 9, 2],
        output_token_count: 32,
        total_token_count: 48,
        completion_text: "answer".to_string(),
        actor_model_version_id: "model-v2".to_string(),
        policy_sequence: 7,
        reference_model_version_id: Some("model-ref-v1".to_string()),
        policy_logprob_micros: Some(-1_240),
        reference_logprob_micros: Some(-1_263),
        reward: Some(RewardAttachment {
            reward_model_version_id: "reward-v1".to_string(),
            score_micros: 420_000,
            latency_ms: 14,
        }),
        verifier: Some(VerifierAttachment {
            verifier_model_version_id: "verifier-v1".to_string(),
            verdict: "pass".to_string(),
            latency_ms: 20,
        }),
        observed_logprob_drift_micros: Some(0),
    };
    let trace = RolloutTraceEnvelope {
        replay_trace_id: "trace-1".to_string(),
        rollout_shard_id: "rollout-1".to_string(),
        job_id: "job-1".to_string(),
        rollout_session_id: "session-1".to_string(),
        actor_device_id: "actor-1".to_string(),
        actor_mode: ActorMode::Training,
        actor_model_version_id: "model-v2".to_string(),
        policy_sequence: 7,
        reference_model_version_id: Some("model-ref-v1".to_string()),
        reward_model_version_id: Some("reward-v1".to_string()),
        verifier_model_version_id: Some("verifier-v1".to_string()),
        rollout_engine_id: "actor-1".to_string(),
        rollout_backend: "zipml-rollout-test-fixture".to_string(),
        rollout_backend_version: "0.1.0".to_string(),
        precision_recipe: "bf16".to_string(),
        determinism_mode: RolloutDeterminismMode::Deterministic,
        max_logprob_drift_micros: 0,
        parity_mitigation: RolloutParityMitigation::Reject,
        routing_provenance: RolloutRoutingProvenance::default(),
        sample_count: 1,
        token_count: 48,
        started_at: "2026-07-01T00:00:00Z".to_string(),
        completed_at: "2026-07-01T00:00:05Z".to_string(),
        samples: vec![sample.clone()],
    };
    let recovery = RolloutRecoveryPoint {
        rollout_shard_id: "rollout-1".to_string(),
        policy_sequence: 7,
        completed_prompt_ids: vec!["prompt-1".to_string()],
        pending_prompt_ids: Vec::new(),
        completed_samples: vec![sample],
        emitted_sample_count: 1,
        paused_sample_count: 0,
        recycled_sample_count: 0,
        resume_token: None,
        updated_at: "2026-07-01T00:00:05Z".to_string(),
    };
    let telemetry = RolloutTelemetry {
        actor_device_id: "actor-1".to_string(),
        rollout_shard_id: "rollout-1".to_string(),
        batch_count: 1,
        sample_count: 1,
        token_count: 48,
        actor_compute_ms: 40,
        reward_latency_ms: 14,
        verifier_latency_ms: 20,
        wall_time_ms: 74,
        samples_per_second_micros: 13_513,
        tokens_per_second_micros: 648_648,
        stale_policy_events: 0,
        version_skew_events: 0,
        slow_verifier_batches: 0,
        parity_drift_rejections: 0,
        paused_requests: 0,
        resumed_requests: 0,
        recycled_trajectories: 0,
        route_instability_events: 0,
        refit_propagation_lag_ms: 0,
        max_observed_logprob_drift_micros: 0,
    };

    let encoded = serde_json::to_value((
        &shard,
        ActorLifecycleState::Ready,
        trace,
        recovery,
        telemetry,
    ))
    .expect("serialize rollout contracts");

    assert_eq!(encoded[1], "ready");
    assert_eq!(encoded[0]["actor_mode"], "training");
    assert_eq!(encoded[2]["samples"][0]["verifier"]["verdict"], "pass");
    assert_eq!(
        encoded[3]["completed_samples"][0]["reward"]["score_micros"],
        420_000
    );

    let refit_request = RolloutWeightRefitRequest {
        refit_id: "refit-7".to_string(),
        rollout_session_id: "session-1".to_string(),
        policy_sequence: 7,
        target_weight_version_label: "weights-7b".to_string(),
        policy: RolloutWeightRefitPolicy {
            method: RolloutWeightRefitMethod::FromDistributed,
            flush_cache: true,
            abort_all_requests: true,
            keep_paused: false,
            recapture_execution_graph: true,
            update_group_backend: Some("zipml-rollout-test-fixture".to_string()),
        },
        source: RolloutWeightRefitSource::FromDistributed {
            update_group_id: "group-7".to_string(),
            coordinator_device_id: "actor-1".to_string(),
            participant_device_ids: vec!["actor-1".to_string(), "actor-2".to_string()],
        },
        requested_at: "2026-07-01T00:00:06Z".to_string(),
    };
    let refit_step = RolloutRefitStepPublication {
        refit_id: "refit-7".to_string(),
        rollout_session_id: "session-1".to_string(),
        actor_device_id: "actor-1".to_string(),
        policy_sequence: 7,
        method: RolloutWeightRefitMethod::FromDistributed,
        step_kind: RolloutRefitStepKind::Completed,
        weight_version_label: "weights-7b".to_string(),
        requests_aborted: 1,
        cache_invalidated: true,
        recaptured_execution_graph: true,
        source_descriptor: Some("group-7".to_string()),
        emitted_at: "2026-07-01T00:00:07Z".to_string(),
    };
    let refit_outcome = RolloutWeightRefitOutcome {
        refit_id: "refit-7".to_string(),
        rollout_session_id: "session-1".to_string(),
        actor_device_id: "actor-1".to_string(),
        weight_version_label: "weights-7b".to_string(),
        method: RolloutWeightRefitMethod::FromDistributed,
        requests_aborted: 1,
        cache_invalidated: true,
        recaptured_execution_graph: true,
        refit_propagation_lag_ms: 11,
        publications: vec![refit_step.clone()],
    };
    let distributed_outcome = DistributedRolloutWeightRefitOutcome {
        refit_id: "refit-7".to_string(),
        rollout_session_id: "session-1".to_string(),
        weight_version_label: "weights-7b".to_string(),
        method: RolloutWeightRefitMethod::FromDistributed,
        actor_count: 2,
        total_requests_aborted: 1,
        max_refit_propagation_lag_ms: 11,
        actor_outcomes: vec![refit_outcome],
        publications: vec![refit_step],
    };
    let refit_json =
        serde_json::to_value((&refit_request, &distributed_outcome)).expect("serialize refit");
    assert_eq!(refit_json[0]["source"]["source_kind"], "from_distributed");
    assert_eq!(refit_json[1]["actor_count"], 2);
}
