use rusqlite::Connection;

pub const ROLLOUT_ENGINE_STATUS_MIGRATION_VERSION: i64 = 7;

pub const MIGRATIONS: &[&str] = &[
    r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS networks (
    network_id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    connectivity_json TEXT NOT NULL,
    scheduling_policy_json TEXT NOT NULL,
    transport_policy_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    name TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    public_key_hex TEXT NOT NULL,
    status TEXT NOT NULL,
    capabilities_json TEXT NOT NULL,
    supported_roles_json TEXT NOT NULL,
    contributed_memory INTEGER,
    last_seen_at TEXT NOT NULL,
    connectivity_state_json TEXT,
    listen_addrs_json TEXT NOT NULL,
    direct_candidates_json TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS model_versions (
    model_version_id TEXT PRIMARY KEY,
    model_family TEXT NOT NULL,
    base_model TEXT NOT NULL,
    revision TEXT NOT NULL,
    tokenizer_revision TEXT NOT NULL,
    parameter_count INTEGER NOT NULL,
    precision TEXT NOT NULL,
    sequence_length INTEGER NOT NULL,
    tags_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS adapter_versions (
    adapter_version_id TEXT PRIMARY KEY,
    model_version_id TEXT NOT NULL,
    adapter_kind TEXT NOT NULL,
    rank INTEGER NOT NULL,
    alpha INTEGER NOT NULL,
    target_modules_json TEXT NOT NULL,
    parameter_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(model_version_id) REFERENCES model_versions(model_version_id)
);

CREATE TABLE IF NOT EXISTS version_publications (
    publication_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    publication_kind TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    adapter_version_id TEXT,
    published_by_device_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(model_version_id) REFERENCES model_versions(model_version_id),
    FOREIGN KEY(adapter_version_id) REFERENCES adapter_versions(adapter_version_id),
    FOREIGN KEY(published_by_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS dataset_shards (
    dataset_shard_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    split TEXT NOT NULL,
    format TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_jobs (
    job_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    submitter_device_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    status TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    adapter_version_id TEXT,
    dataset_shard_ids_json TEXT NOT NULL,
    replay_trace_ids_json TEXT NOT NULL,
    required_roles_json TEXT NOT NULL,
    target_global_batch_size INTEGER NOT NULL,
    target_micro_batch_size INTEGER NOT NULL,
    gradient_accumulation_steps INTEGER NOT NULL,
    max_steps INTEGER,
    max_samples INTEGER,
    processed_items INTEGER NOT NULL DEFAULT 0,
    execution_time_ms INTEGER NOT NULL DEFAULT 0,
    output TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(submitter_device_id) REFERENCES devices(device_id),
    FOREIGN KEY(model_version_id) REFERENCES model_versions(model_version_id),
    FOREIGN KEY(adapter_version_id) REFERENCES adapter_versions(adapter_version_id)
);

CREATE TABLE IF NOT EXISTS replay_traces (
    replay_trace_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    rollout_session_id TEXT NOT NULL,
    actor_model_version_id TEXT NOT NULL,
    reference_model_version_id TEXT,
    reward_model_version_id TEXT,
    verifier_model_version_id TEXT,
    rollout_engine_id TEXT NOT NULL,
    rollout_backend TEXT NOT NULL,
    rollout_backend_version TEXT NOT NULL,
    precision_recipe TEXT NOT NULL,
    determinism_mode TEXT NOT NULL,
    max_logprob_drift_micros INTEGER NOT NULL,
    parity_mitigation TEXT NOT NULL,
    routing_provenance_json TEXT NOT NULL,
    routing_artifact_id TEXT,
    sample_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    storage_uri TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id)
);

CREATE TABLE IF NOT EXISTS rollout_engine_status_snapshots (
    engine_id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    execution_island_id TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    role TEXT NOT NULL,
    ring_position INTEGER NOT NULL,
    assigned_capacity_units INTEGER NOT NULL,
    backend_contract_hash TEXT,
    compatibility_class TEXT NOT NULL,
    fast_path_eligible INTEGER NOT NULL,
    island_class TEXT NOT NULL,
    transport_tier TEXT NOT NULL,
    backend TEXT NOT NULL,
    backend_version TEXT NOT NULL,
    active_weight_version_label TEXT,
    bound_tokenizer_id TEXT,
    active_routing_artifact_id TEXT,
    determinism_mode TEXT NOT NULL,
    paused_request_count INTEGER NOT NULL,
    resumed_request_count INTEGER NOT NULL,
    active_batch_count INTEGER NOT NULL,
    pending_prompt_count INTEGER NOT NULL,
    draining INTEGER NOT NULL,
    refit_in_progress INTEGER NOT NULL,
    refit_method TEXT,
    refit_propagation_lag_ms INTEGER,
    memory_regions_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(session_id) REFERENCES work_sessions(session_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(device_id) REFERENCES devices(device_id)
);

CREATE INDEX IF NOT EXISTS idx_rollout_engine_status_session
    ON rollout_engine_status_snapshots(session_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_rollout_engine_status_network
    ON rollout_engine_status_snapshots(network_id, group_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS planner_status (
    job_id TEXT PRIMARY KEY,
    planner_status TEXT NOT NULL,
    planner_intent TEXT,
    plan_id TEXT,
    reason TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id)
);

CREATE TABLE IF NOT EXISTS recovery_status (
    job_id TEXT PRIMARY KEY,
    recovery_state TEXT NOT NULL,
    reason TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id)
);

CREATE TABLE IF NOT EXISTS work_sessions (
    session_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    status TEXT NOT NULL,
    active_segment_id TEXT,
    state_owner_device_id TEXT NOT NULL,
    state_transfer_policy TEXT NOT NULL,
    state_sequence_position INTEGER,
    last_error TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    adapter_version_id TEXT,
    workload_kind TEXT NOT NULL,
    role TEXT NOT NULL,
    state_sequence_position INTEGER,
    size_bytes INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    artifact_manifest_id TEXT,
    storage_tier TEXT,
    checksum_algorithm TEXT,
    parallelism_layout_json TEXT,
    restore_compatibility_json TEXT,
    custody_device_id TEXT NOT NULL,
    retention_class TEXT NOT NULL,
    retain_until TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(session_id) REFERENCES work_sessions(session_id),
    FOREIGN KEY(custody_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS checkpoint_publications (
    publication_id TEXT PRIMARY KEY,
    checkpoint_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    status TEXT NOT NULL,
    publication_uri TEXT,
    publication_tier TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(checkpoint_id) REFERENCES checkpoints(checkpoint_id),
    FOREIGN KEY(device_id) REFERENCES devices(device_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS artifact_lineage (
    lineage_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL,
    artifact_kind TEXT NOT NULL,
    parent_artifact_id TEXT,
    source_job_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_job_id) REFERENCES training_jobs(job_id)
);

CREATE TABLE IF NOT EXISTS artifact_manifests (
    manifest_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL,
    artifact_kind TEXT NOT NULL,
    artifact_format TEXT NOT NULL,
    job_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    role TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    adapter_version_id TEXT,
    created_by_device_id TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    chunk_size_bytes INTEGER NOT NULL,
    checksum_algorithm TEXT NOT NULL,
    checksum_value TEXT NOT NULL,
    components_json TEXT NOT NULL,
    parallelism_layout_json TEXT,
    checkpoint_restore_compatibility_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(model_version_id) REFERENCES model_versions(model_version_id),
    FOREIGN KEY(adapter_version_id) REFERENCES adapter_versions(adapter_version_id),
    FOREIGN KEY(created_by_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS artifact_chunks (
    chunk_id TEXT PRIMARY KEY,
    manifest_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    byte_offset INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    checksum_algorithm TEXT NOT NULL,
    checksum_value TEXT NOT NULL,
    FOREIGN KEY(manifest_id) REFERENCES artifact_manifests(manifest_id)
);

CREATE TABLE IF NOT EXISTS artifact_tier_locations (
    tier_location_id TEXT PRIMARY KEY,
    manifest_id TEXT NOT NULL,
    tier TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    available INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(manifest_id) REFERENCES artifact_manifests(manifest_id)
);

CREATE TABLE IF NOT EXISTS artifact_transfer_sessions (
    transfer_session_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL,
    checkpoint_id TEXT,
    manifest_id TEXT NOT NULL,
    artifact_kind TEXT NOT NULL,
    direction TEXT NOT NULL,
    status TEXT NOT NULL,
    source_tier TEXT,
    target_tier TEXT,
    bytes_total INTEGER NOT NULL,
    bytes_transferred INTEGER NOT NULL,
    next_chunk_index INTEGER NOT NULL,
    resumable INTEGER NOT NULL,
    resume_token TEXT,
    started_at TEXT,
    updated_at TEXT NOT NULL,
    last_error TEXT,
    FOREIGN KEY(checkpoint_id) REFERENCES checkpoints(checkpoint_id),
    FOREIGN KEY(manifest_id) REFERENCES artifact_manifests(manifest_id)
);

CREATE TABLE IF NOT EXISTS restore_operations (
    restore_operation_id TEXT PRIMARY KEY,
    checkpoint_id TEXT NOT NULL,
    manifest_id TEXT NOT NULL,
    session_id TEXT,
    target_device_id TEXT NOT NULL,
    target_role TEXT NOT NULL,
    status TEXT NOT NULL,
    source_tier TEXT NOT NULL,
    bytes_total INTEGER NOT NULL,
    bytes_restored INTEGER NOT NULL,
    verified_chunk_count INTEGER NOT NULL,
    require_integrity_verification INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    last_error TEXT,
    FOREIGN KEY(checkpoint_id) REFERENCES checkpoints(checkpoint_id),
    FOREIGN KEY(manifest_id) REFERENCES artifact_manifests(manifest_id),
    FOREIGN KEY(session_id) REFERENCES work_sessions(session_id),
    FOREIGN KEY(target_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS retention_policies (
    policy_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL,
    retention_class TEXT NOT NULL,
    keep_hot_until TEXT,
    keep_warm_until TEXT,
    delete_after TEXT NOT NULL,
    pinned INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact_cleanup_runs (
    cleanup_run_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    status TEXT NOT NULL,
    candidate_count INTEGER NOT NULL,
    deleted_count INTEGER NOT NULL,
    reclaimed_bytes INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS scheduler_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    network_id TEXT NOT NULL,
    job_id TEXT,
    session_id TEXT,
    event_kind TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recovery_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    network_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    model_version_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    role TEXT NOT NULL,
    role_state TEXT NOT NULL,
    failure_kind TEXT NOT NULL,
    group_id TEXT NOT NULL,
    device_id TEXT,
    event_kind TEXT NOT NULL,
    reason TEXT,
    previous_status TEXT,
    new_status TEXT,
    segment_id TEXT,
    checkpoint_id TEXT,
    stale_work_action TEXT,
    retry_attempt INTEGER,
    cooldown_until TEXT,
    observed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS control_plane_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    network_id TEXT NOT NULL,
    job_id TEXT,
    session_id TEXT,
    device_id TEXT,
    role TEXT,
    event_kind TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"#,
    r#"
CREATE TABLE IF NOT EXISTS dataset_shard_leases (
    lease_id TEXT PRIMARY KEY,
    dataset_shard_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    assignment_id TEXT NOT NULL,
    owner_device_id TEXT NOT NULL,
    owner_role TEXT NOT NULL,
    state TEXT NOT NULL,
    lease_epoch INTEGER NOT NULL,
    cursor_id TEXT,
    lease_expires_at TEXT,
    last_heartbeat_at TEXT,
    requeue_reason TEXT,
    requeue_count INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(dataset_shard_id) REFERENCES dataset_shards(dataset_shard_id),
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(session_id) REFERENCES work_sessions(session_id),
    FOREIGN KEY(owner_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS dataset_progress_cursors (
    cursor_id TEXT PRIMARY KEY,
    dataset_shard_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    assignment_id TEXT NOT NULL,
    owner_device_id TEXT NOT NULL,
    state TEXT NOT NULL,
    cursor_kind TEXT NOT NULL,
    next_sample_offset INTEGER NOT NULL,
    consumed_samples INTEGER NOT NULL,
    consumed_bytes INTEGER NOT NULL,
    completed_epochs INTEGER NOT NULL,
    last_sample_key TEXT,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY(dataset_shard_id) REFERENCES dataset_shards(dataset_shard_id),
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(session_id) REFERENCES work_sessions(session_id),
    FOREIGN KEY(owner_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS dataset_cache_entries (
    cache_entry_id TEXT PRIMARY KEY,
    dataset_shard_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    status TEXT NOT NULL,
    cache_key TEXT,
    local_path TEXT,
    bytes_cached INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(dataset_shard_id) REFERENCES dataset_shards(dataset_shard_id),
    FOREIGN KEY(device_id) REFERENCES devices(device_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS replay_trace_ingestions (
    ingestion_id TEXT PRIMARY KEY,
    replay_trace_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    state TEXT NOT NULL,
    integrity_status TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    actor_model_version_id TEXT NOT NULL,
    reference_model_version_id TEXT,
    reward_model_version_id TEXT,
    content_hash TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    indexed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(replay_trace_id) REFERENCES replay_traces(replay_trace_id),
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(actor_model_version_id) REFERENCES model_versions(model_version_id),
    FOREIGN KEY(reference_model_version_id) REFERENCES model_versions(model_version_id),
    FOREIGN KEY(reward_model_version_id) REFERENCES model_versions(model_version_id)
);

CREATE TABLE IF NOT EXISTS replay_trace_indexes (
    index_id TEXT PRIMARY KEY,
    replay_trace_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    state TEXT NOT NULL,
    integrity_status TEXT NOT NULL,
    actor_model_version_id TEXT NOT NULL,
    reference_model_version_id TEXT,
    reward_model_version_id TEXT,
    sample_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    dedup_key TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(replay_trace_id) REFERENCES replay_traces(replay_trace_id),
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(actor_model_version_id) REFERENCES model_versions(model_version_id),
    FOREIGN KEY(reference_model_version_id) REFERENCES model_versions(model_version_id),
    FOREIGN KEY(reward_model_version_id) REFERENCES model_versions(model_version_id)
);

CREATE TABLE IF NOT EXISTS replay_cache_entries (
    cache_entry_id TEXT PRIMARY KEY,
    replay_trace_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    status TEXT NOT NULL,
    cache_key TEXT,
    local_path TEXT,
    bytes_cached INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(replay_trace_id) REFERENCES replay_traces(replay_trace_id),
    FOREIGN KEY(device_id) REFERENCES devices(device_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS replay_dedup_records (
    dedup_id TEXT PRIMARY KEY,
    replay_trace_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    dedup_key TEXT NOT NULL,
    canonical_replay_trace_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(replay_trace_id) REFERENCES replay_traces(replay_trace_id),
    FOREIGN KEY(canonical_replay_trace_id) REFERENCES replay_traces(replay_trace_id)
);
"#,
    r#"
CREATE TABLE IF NOT EXISTS worker_trust_profiles (
    device_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    pool_id TEXT,
    trust_tier TEXT NOT NULL,
    attestation_mode TEXT NOT NULL,
    allow_public_peering INTEGER NOT NULL,
    allow_untrusted_artifact_write INTEGER NOT NULL,
    allowed_roles_json TEXT NOT NULL,
    allowed_workloads_json TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    expires_at TEXT,
    FOREIGN KEY(device_id) REFERENCES devices(device_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS artifact_access_policies (
    policy_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    resource_kind TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    access_mode TEXT NOT NULL,
    allowed_roles_json TEXT NOT NULL,
    allowed_device_ids_json TEXT NOT NULL,
    allowed_job_ids_json TEXT NOT NULL,
    require_same_network INTEGER NOT NULL,
    require_trusted_worker INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS policy_publication_authorizations (
    authorization_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    publisher_user_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    authorized_roles_json TEXT NOT NULL,
    requires_dual_control INTEGER NOT NULL,
    authorized_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS peer_connectivity_policies (
    policy_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    source_device_id TEXT NOT NULL,
    target_device_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    disposition TEXT NOT NULL,
    reason TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(source_device_id) REFERENCES devices(device_id),
    FOREIGN KEY(target_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS role_permission_policies (
    rule_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    role TEXT NOT NULL,
    allowed_capabilities_json TEXT NOT NULL,
    required_trust_tier TEXT NOT NULL,
    allowed_workloads_json TEXT NOT NULL,
    allow_cross_pool_claims INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS sensitive_action_audit_events (
    audit_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL,
    principal_device_id TEXT,
    principal_user_id TEXT,
    role TEXT,
    workload_kind TEXT,
    resource_kind TEXT,
    resource_id TEXT,
    target_device_id TEXT,
    policy_ids_json TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    detail TEXT,
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(principal_device_id) REFERENCES devices(device_id),
    FOREIGN KEY(target_device_id) REFERENCES devices(device_id)
);
"#,
    r#"
CREATE TABLE IF NOT EXISTS teacher_model_run_provenance (
    teacher_run_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_reference TEXT NOT NULL,
    prompt_contract_hash TEXT NOT NULL,
    sampling_config_hash TEXT NOT NULL,
    output_schema_hash TEXT NOT NULL,
    approved_output_license TEXT NOT NULL,
    retained_for_training INTEGER NOT NULL,
    generated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id)
);

CREATE TABLE IF NOT EXISTS dataset_provenance_records (
    provenance_id TEXT PRIMARY KEY,
    dataset_shard_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    license_label TEXT NOT NULL,
    license_spdx_id TEXT,
    attribution_required INTEGER NOT NULL,
    contains_pii INTEGER NOT NULL,
    contains_synthetic_data INTEGER NOT NULL,
    teacher_run_id TEXT,
    imported_at TEXT NOT NULL,
    FOREIGN KEY(dataset_shard_id) REFERENCES dataset_shards(dataset_shard_id),
    FOREIGN KEY(teacher_run_id) REFERENCES teacher_model_run_provenance(teacher_run_id)
);

CREATE TABLE IF NOT EXISTS artifact_publication_provenance (
    provenance_id TEXT PRIMARY KEY,
    resource_kind TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    publication_channel TEXT NOT NULL,
    source_checkpoint_id TEXT,
    source_dataset_shard_ids_json TEXT NOT NULL,
    source_replay_trace_ids_json TEXT NOT NULL,
    lineage_hash TEXT NOT NULL,
    license_review_status TEXT NOT NULL,
    published_by_device_id TEXT NOT NULL,
    published_at TEXT NOT NULL,
    FOREIGN KEY(source_checkpoint_id) REFERENCES checkpoints(checkpoint_id),
    FOREIGN KEY(published_by_device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS secret_handling_policies (
    policy_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    backend TEXT NOT NULL,
    allow_env_injection INTEGER NOT NULL,
    allow_plaintext_persistence INTEGER NOT NULL,
    require_redaction_in_logs INTEGER NOT NULL,
    max_ttl_seconds INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS sandbox_policies (
    policy_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    filesystem_mode TEXT NOT NULL,
    network_mode TEXT NOT NULL,
    allow_shell_commands INTEGER NOT NULL,
    allow_git_writes INTEGER NOT NULL,
    allow_binary_execution INTEGER NOT NULL,
    allow_model_publication INTEGER NOT NULL,
    require_audit_trail INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);

CREATE TABLE IF NOT EXISTS destructive_action_policies (
    policy_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    action_kind TEXT NOT NULL,
    approval_mode TEXT NOT NULL,
    allow_when_worktree_dirty INTEGER NOT NULL,
    allow_force INTEGER NOT NULL,
    require_provenance_reference INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(network_id) REFERENCES networks(network_id)
);
"#,
    r#"
CREATE TEMP TABLE training_jobs_runtime_architecture_guard (
    require_empty INTEGER NOT NULL CHECK (require_empty = 0)
);

INSERT INTO training_jobs_runtime_architecture_guard (require_empty)
SELECT COUNT(*) FROM training_jobs;

DROP TABLE training_jobs_runtime_architecture_guard;

ALTER TABLE training_jobs
    ADD COLUMN runtime_family TEXT NOT NULL DEFAULT '\"rollout\"';

ALTER TABLE training_jobs
    ADD COLUMN runtime_mode TEXT NOT NULL DEFAULT '\"throughput_first\"';

ALTER TABLE training_jobs
    ADD COLUMN ownership_mode TEXT NOT NULL DEFAULT '\"zipml_owns_loop\"';

ALTER TABLE training_jobs
    ADD COLUMN trainer_backend TEXT NOT NULL DEFAULT '\"zipml_native\"';
"#,
    r#"
CREATE TABLE IF NOT EXISTS corpus_sources (
    source_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    source_revision TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    license_label TEXT NOT NULL,
    attribution TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS teacher_orchestration_runs (
    teacher_run_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    teacher_model_version_id TEXT NOT NULL,
    inference_mode TEXT NOT NULL,
    prompt_contract_id TEXT NOT NULL,
    decoding_profile TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    trace_uri TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);

CREATE TABLE IF NOT EXISTS normalized_trajectories (
    trajectory_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    quality_label TEXT NOT NULL,
    task_category TEXT NOT NULL,
    language TEXT NOT NULL,
    turn_count INTEGER NOT NULL,
    tool_call_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    difficulty_score INTEGER NOT NULL,
    failure_tags_json TEXT NOT NULL,
    lineage_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id)
);

CREATE TABLE IF NOT EXISTS dataset_lineage_records (
    lineage_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    dataset_shard_id TEXT,
    source_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    trajectory_id TEXT,
    teacher_run_id TEXT,
    transform_kind TEXT NOT NULL,
    transform_fingerprint TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES corpus_sources(source_id),
    FOREIGN KEY(trajectory_id) REFERENCES normalized_trajectories(trajectory_id),
    FOREIGN KEY(teacher_run_id) REFERENCES teacher_orchestration_runs(teacher_run_id)
);

CREATE TABLE IF NOT EXISTS hard_negative_records (
    hard_negative_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    anchor_trajectory_id TEXT NOT NULL,
    negative_trajectory_id TEXT NOT NULL,
    violation_kind TEXT NOT NULL,
    mining_strategy TEXT NOT NULL,
    score_margin INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(anchor_trajectory_id) REFERENCES normalized_trajectories(trajectory_id),
    FOREIGN KEY(negative_trajectory_id) REFERENCES normalized_trajectories(trajectory_id)
);

CREATE TABLE IF NOT EXISTS curriculum_snapshots (
    curriculum_id TEXT PRIMARY KEY,
    workload_kind TEXT NOT NULL,
    strategy TEXT NOT NULL,
    source_dataset_ids_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    stage_count INTEGER NOT NULL,
    materialized_sample_count INTEGER NOT NULL,
    hard_negative_count INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS curriculum_stages (
    stage_id TEXT PRIMARY KEY,
    curriculum_id TEXT NOT NULL,
    stage_index INTEGER NOT NULL,
    dataset_id TEXT NOT NULL,
    minimum_difficulty INTEGER NOT NULL,
    maximum_difficulty INTEGER NOT NULL,
    sample_budget INTEGER NOT NULL,
    hard_negative_ratio_bps INTEGER NOT NULL,
    trajectory_ids_json TEXT NOT NULL,
    FOREIGN KEY(curriculum_id) REFERENCES curriculum_snapshots(curriculum_id)
);
"#,
    r#"
-- rollout engine status schema expansion is applied programmatically to support
-- upgrades from pre-existing sqlite files without duplicating columns on fresh databases.
"#,
    r#"
CREATE TABLE IF NOT EXISTS work_assignments (
    assignment_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    role TEXT NOT NULL,
    claim_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    execution_plan_json TEXT NOT NULL,
    active_segment_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    assigned_at TEXT NOT NULL,
    lease_expires_at TEXT,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(session_id) REFERENCES work_sessions(session_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(device_id) REFERENCES devices(device_id)
);

CREATE TABLE IF NOT EXISTS work_leases (
    lease_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    assignment_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    network_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    workload_kind TEXT NOT NULL,
    role TEXT NOT NULL,
    status TEXT NOT NULL,
    lease_target_worker_count INTEGER,
    lease_target_batch_size INTEGER,
    lease_expires_at TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
    FOREIGN KEY(session_id) REFERENCES work_sessions(session_id),
    FOREIGN KEY(network_id) REFERENCES networks(network_id),
    FOREIGN KEY(device_id) REFERENCES devices(device_id),
    FOREIGN KEY(assignment_id) REFERENCES work_assignments(assignment_id)
);
"#,
];

pub fn apply_post_migration_steps(conn: &Connection, version: i64) -> rusqlite::Result<()> {
    if version == ROLLOUT_ENGINE_STATUS_MIGRATION_VERSION {
        ensure_rollout_engine_status_columns(conn)?;
    }
    Ok(())
}

fn ensure_rollout_engine_status_columns(conn: &Connection) -> rusqlite::Result<()> {
    ensure_column(
        conn,
        "rollout_engine_status_snapshots",
        "bound_tokenizer_id",
        "ALTER TABLE rollout_engine_status_snapshots ADD COLUMN bound_tokenizer_id TEXT",
    )?;
    ensure_column(
        conn,
        "rollout_engine_status_snapshots",
        "active_routing_artifact_id",
        "ALTER TABLE rollout_engine_status_snapshots ADD COLUMN active_routing_artifact_id TEXT",
    )?;
    ensure_column(
        conn,
        "rollout_engine_status_snapshots",
        "active_batch_count",
        "ALTER TABLE rollout_engine_status_snapshots ADD COLUMN active_batch_count INTEGER NOT NULL DEFAULT 0",
    )?;
    ensure_column(
        conn,
        "rollout_engine_status_snapshots",
        "pending_prompt_count",
        "ALTER TABLE rollout_engine_status_snapshots ADD COLUMN pending_prompt_count INTEGER NOT NULL DEFAULT 0",
    )?;
    ensure_column(
        conn,
        "rollout_engine_status_snapshots",
        "draining",
        "ALTER TABLE rollout_engine_status_snapshots ADD COLUMN draining INTEGER NOT NULL DEFAULT 0",
    )?;
    Ok(())
}

fn ensure_column(
    conn: &Connection,
    table: &str,
    column: &str,
    alter_sql: &str,
) -> rusqlite::Result<()> {
    let pragma = format!("PRAGMA table_info({table})");
    let mut stmt = conn.prepare(&pragma)?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let existing_name: String = row.get(1)?;
        if existing_name == column {
            return Ok(());
        }
    }
    conn.execute_batch(alter_sql)?;
    Ok(())
}
