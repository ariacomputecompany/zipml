use std::collections::BTreeMap;

use artifact::{
    ArtifactBackend, ArtifactRuntime, ArtifactRuntimeError, ArtifactRuntimeInventory,
    ArtifactRuntimeSeed, RestoreChunkResult, TransferChunkResult,
};
use shared::{
    ArtifactAccessPolicyRecord, ArtifactChecksum, ArtifactChunkRecord, ArtifactFormat,
    ArtifactKind, ArtifactLineageRecord, ArtifactManifestRecord, ArtifactProvenanceKind,
    ArtifactTier, ArtifactTierLocationRecord, ArtifactTransferDirection,
    ArtifactTransferSessionRecord, CheckpointFallbackPlan, CheckpointFallbackReason,
    DeviceStatusUpdate, FailoverDecision, IntegrityAlgorithm, PausePlan,
    PeerConnectivityPolicyRecord, RecoveryFailureKind, RecoveryRetryStatus, RecoveryRoleState,
    RecoveryState, RecoveryStateMachineStatus, RecoveryTelemetry, RecoveryTimelineEvent,
    RegroupStrategy, RestoreOperationRecord, RestoreTargetKind, ResumeMode, ResumePlan,
    RetentionClass, RetentionPolicyRecord, RoleKind, RolePermissionPolicyRecord,
    RuntimeSecuritySnapshot, StaleWorkAction, StaleWorkReclamationPlan, WorkerTrustRecord,
    WorkloadKind,
};

#[derive(Default)]
struct RecordingBackend {
    fail_transfer_on_chunk: Option<u32>,
    fail_restore_on_chunk: Option<u32>,
}

impl ArtifactBackend for RecordingBackend {
    fn backend_name(&self) -> &'static str {
        "recording-artifact"
    }

    fn transfer_chunk(
        &mut self,
        _session: &ArtifactTransferSessionRecord,
        chunk: &ArtifactChunkRecord,
    ) -> Result<TransferChunkResult, ArtifactRuntimeError> {
        Ok(TransferChunkResult {
            bytes_moved: chunk.size_bytes,
            verified: self.fail_transfer_on_chunk != Some(chunk.chunk_index),
        })
    }

    fn restore_chunk(
        &mut self,
        _operation: &RestoreOperationRecord,
        chunk: &ArtifactChunkRecord,
    ) -> Result<RestoreChunkResult, ArtifactRuntimeError> {
        Ok(RestoreChunkResult {
            bytes_restored: chunk.size_bytes,
            verified: self.fail_restore_on_chunk != Some(chunk.chunk_index),
        })
    }
}

#[test]
fn resumable_download_session_completes_and_promotes_target_tier() {
    let mut runtime =
        ArtifactRuntime::new(seed(), RecordingBackend::default()).expect("runtime should build");

    let report = runtime
        .execute_transfer_session("transfer-1")
        .expect("transfer should complete");

    assert_eq!(report.transfer_session.status, "complete");
    assert_eq!(report.transfer_session.bytes_transferred, 16_384);
    assert_eq!(report.transfer_session.next_chunk_index, 4);
    assert_eq!(report.promoted_tier, Some(ArtifactTier::Hot));
    assert!(runtime
        .inventory()
        .tier_locations
        .iter()
        .any(|location| location.tier == ArtifactTier::Hot && location.available));
}

#[test]
fn restore_executor_verifies_all_chunks_and_completes_restore() {
    let mut runtime =
        ArtifactRuntime::new(seed(), RecordingBackend::default()).expect("runtime should build");

    let report = runtime
        .execute_restore_operation("restore-1")
        .expect("restore should complete");

    assert_eq!(report.restore_operation.status, "complete");
    assert_eq!(report.restore_operation.bytes_restored, 16_384);
    assert_eq!(report.restore_operation.verified_chunk_count, 4);
    assert!(report.restore_operation.completed_at.is_some());
}

#[test]
fn restore_operation_falls_back_to_cold_tier_when_warm_is_unavailable() {
    let mut runtime = ArtifactRuntime::new(seed_with_cold_fallback(), RecordingBackend::default())
        .expect("runtime should build");

    let report = runtime
        .execute_restore_operation("restore-1")
        .expect("restore should fall back to cold tier");

    assert_eq!(report.restore_operation.status, "complete");
    assert_eq!(report.restore_operation.source_tier, ArtifactTier::Cold);
}

#[test]
fn checkpoint_writer_failover_retargets_restore_and_resumes_transfer() {
    let mut runtime =
        ArtifactRuntime::new(seed(), RecordingBackend::default()).expect("runtime should build");

    runtime
        .apply_failover_decision(&checkpoint_store_failover(
            "device-writer-a",
            "device-writer-b",
        ))
        .expect("checkpoint-store failover should apply");
    let transfer = runtime
        .execute_transfer_session("transfer-1")
        .expect("transfer should resume after failover");
    let restore = runtime
        .execute_restore_operation("restore-1")
        .expect("restore should resume after failover");

    assert_eq!(transfer.transfer_session.status, "complete");
    assert_eq!(restore.restore_operation.status, "complete");
    assert_eq!(
        restore.restore_operation.target_device_id,
        "device-writer-b"
    );
}

#[test]
fn transfer_runtime_rejects_artifact_without_security_grant() {
    let mut seed = seed();
    for snapshot in seed.security.values_mut() {
        snapshot.artifact_policies.clear();
        snapshot
            .worker_trust
            .as_mut()
            .expect("trust")
            .allow_untrusted_artifact_write = false;
    }

    let error = match ArtifactRuntime::new(seed, RecordingBackend::default()) {
        Ok(_) => panic!("artifact transfer should be denied without grant"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ArtifactRuntimeError::SecurityDenied {
            action: shared::SensitiveActionKind::ReadArtifact,
            ..
        }
    ));
}

#[test]
fn artifact_failover_rejects_blocked_peer_recovery_path() {
    let mut runtime = ArtifactRuntime::new(
        seed_with_security(peer_blocked_security()),
        RecordingBackend::default(),
    )
    .expect("runtime should build");

    let error = runtime
        .apply_failover_decision(&checkpoint_store_failover(
            "device-writer-a",
            "device-writer-b",
        ))
        .expect_err("peer-blocked failover should be denied");

    assert!(matches!(
        error,
        ArtifactRuntimeError::SecurityDenied {
            action: shared::SensitiveActionKind::ConnectPeer,
            ..
        }
    ));
}

#[test]
fn transfer_integrity_failure_preserves_partial_progress() {
    let mut runtime = ArtifactRuntime::new(
        seed(),
        RecordingBackend {
            fail_transfer_on_chunk: Some(2),
            fail_restore_on_chunk: None,
        },
    )
    .expect("runtime should build");

    let error = runtime
        .execute_transfer_session("transfer-1")
        .expect_err("transfer should fail on corrupted chunk");

    assert!(matches!(
        error,
        ArtifactRuntimeError::IntegrityVerificationFailed { chunk_id }
        if chunk_id == "chunk-2"
    ));
    let session = &runtime.inventory().transfer_sessions[0];
    assert_eq!(session.status, "failed");
    assert_eq!(session.bytes_transferred, 8_192);
    assert_eq!(session.next_chunk_index, 2);
}

#[test]
fn restore_integrity_failure_preserves_verified_offset() {
    let mut runtime = ArtifactRuntime::new(
        seed(),
        RecordingBackend {
            fail_transfer_on_chunk: None,
            fail_restore_on_chunk: Some(2),
        },
    )
    .expect("runtime should build");

    let error = runtime
        .execute_restore_operation("restore-1")
        .expect_err("restore should fail on corrupted chunk");

    assert!(matches!(
        error,
        ArtifactRuntimeError::IntegrityVerificationFailed { chunk_id }
        if chunk_id == "chunk-2"
    ));
    let operation = &runtime.inventory().restore_operations[0];
    assert_eq!(operation.status, "failed");
    assert_eq!(operation.bytes_restored, 8_192);
    assert_eq!(operation.verified_chunk_count, 2);
}

#[test]
fn retention_enforcement_demotes_hot_then_warm_after_windows() {
    let mut runtime = ArtifactRuntime::new(seed_retention_candidate(), RecordingBackend::default())
        .expect("runtime should build");

    let hot_expired = runtime
        .enforce_retention("2026-07-03T00:00:00Z")
        .expect("retention should demote hot");
    assert_eq!(hot_expired.demoted_tiers, vec![ArtifactTier::Hot]);
    assert!(hot_expired.retained_tiers.contains(&ArtifactTier::Warm));

    let warm_expired = runtime
        .enforce_retention("2026-07-10T00:00:00Z")
        .expect("retention should demote warm");
    assert_eq!(warm_expired.demoted_tiers, vec![ArtifactTier::Warm]);
    assert!(!warm_expired.retained_tiers.contains(&ArtifactTier::Warm));
}

#[test]
fn cleanup_deletes_expired_unpinned_artifact_and_lineage() {
    let mut runtime = ArtifactRuntime::new(
        seed_expired_cleanup_candidate(),
        RecordingBackend::default(),
    )
    .expect("runtime should build");

    let report = runtime
        .execute_cleanup("checkpoint-tiering", "2026-08-02T00:00:00Z")
        .expect("cleanup should succeed");

    assert_eq!(report.cleanup_run.status, "complete");
    assert_eq!(report.cleanup_run.deleted_count, 1);
    assert!(report.deleted_artifact);
    assert!(report.deleted_lineage);
    assert!(runtime.inventory().manifest.tiers.is_empty());
    assert!(runtime.inventory().lineage.is_none());
    assert!(runtime
        .inventory()
        .tier_locations
        .iter()
        .all(|location| !location.available));
}

fn seed() -> ArtifactRuntimeSeed {
    seed_with_security(runtime_security())
}

fn seed_with_security(security: BTreeMap<String, RuntimeSecuritySnapshot>) -> ArtifactRuntimeSeed {
    ArtifactRuntimeSeed {
        network_id: "net-1".to_string(),
        security,
        inventory: ArtifactRuntimeInventory {
            manifest: ArtifactManifestRecord {
                manifest_id: "manifest-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                artifact_kind: ArtifactKind::ModelCheckpoint,
                format: ArtifactFormat::Safetensors,
                job_id: "job-1".to_string(),
                workload_kind: WorkloadKind::RlLearn,
                role: RoleKind::CheckpointStore,
                model_version_id: "model-v1".to_string(),
                adapter_version_id: Some("adapter-v1".to_string()),
                created_by_device_id: "device-writer-a".to_string(),
                size_bytes: 16_384,
                chunk_size_bytes: 4_096,
                checksum: ArtifactChecksum {
                    algorithm: IntegrityAlgorithm::Sha256,
                    value: "sha256:artifact-1".to_string(),
                },
                components: Vec::new(),
                chunks: vec![
                    chunk("chunk-0", 0),
                    chunk("chunk-1", 1),
                    chunk("chunk-2", 2),
                    chunk("chunk-3", 3),
                ],
                tiers: vec![
                    shared::ArtifactTierLocation {
                        tier: ArtifactTier::Warm,
                        storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
                        content_hash: "sha256:artifact-1".to_string(),
                        size_bytes: 16_384,
                        available: true,
                    },
                    shared::ArtifactTierLocation {
                        tier: ArtifactTier::Hot,
                        storage_uri: "local://hot/ckpt-1".to_string(),
                        content_hash: "sha256:artifact-1".to_string(),
                        size_bytes: 16_384,
                        available: false,
                    },
                ],
                parallelism_layout: None,
                checkpoint_restore_compatibility: None,
                created_at: "2026-07-01T00:00:00Z".to_string(),
            },
            tier_locations: vec![
                ArtifactTierLocationRecord {
                    tier_location_id: "tier-hot-1".to_string(),
                    manifest_id: "manifest-1".to_string(),
                    tier: ArtifactTier::Warm,
                    storage_uri: "s3://zipml/checkpoints/ckpt-1".to_string(),
                    content_hash: "sha256:artifact-1".to_string(),
                    size_bytes: 16_384,
                    available: true,
                    updated_at: "2026-07-01T00:12:00Z".to_string(),
                },
                ArtifactTierLocationRecord {
                    tier_location_id: "tier-warm-1".to_string(),
                    manifest_id: "manifest-1".to_string(),
                    tier: ArtifactTier::Hot,
                    storage_uri: "local://hot/ckpt-1".to_string(),
                    content_hash: "sha256:artifact-1".to_string(),
                    size_bytes: 16_384,
                    available: false,
                    updated_at: "2026-07-01T00:12:30Z".to_string(),
                },
            ],
            lineage: Some(ArtifactLineageRecord {
                lineage_id: "lineage-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                artifact_kind: "model_checkpoint".to_string(),
                parent_artifact_id: Some("ckpt-0".to_string()),
                source_job_id: "job-1".to_string(),
                source_kind: match ArtifactProvenanceKind::CheckpointMaterialization {
                    ArtifactProvenanceKind::CheckpointMaterialization => {
                        "checkpoint_materialization".to_string()
                    }
                    _ => unreachable!(),
                },
                content_hash: "sha256:artifact-1".to_string(),
                created_at: "2026-07-01T00:13:00Z".to_string(),
            }),
            retention_policies: vec![RetentionPolicyRecord {
                policy_id: "ret-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                retention_class: RetentionClass::PublishedVersion,
                keep_hot_until: Some("2026-07-02T00:00:00Z".to_string()),
                keep_warm_until: Some("2026-07-09T00:00:00Z".to_string()),
                delete_after: "2026-08-01T00:00:00Z".to_string(),
                pinned: true,
                updated_at: "2026-07-01T00:13:30Z".to_string(),
            }],
            transfer_sessions: vec![ArtifactTransferSessionRecord {
                transfer_session_id: "transfer-1".to_string(),
                artifact_id: "artifact-1".to_string(),
                checkpoint_id: Some("ckpt-1".to_string()),
                manifest_id: "manifest-1".to_string(),
                artifact_kind: ArtifactKind::ModelCheckpoint,
                direction: ArtifactTransferDirection::Download,
                status: "streaming".to_string(),
                source_tier: Some(ArtifactTier::Warm),
                target_tier: Some(ArtifactTier::Hot),
                bytes_total: 16_384,
                bytes_transferred: 8_192,
                next_chunk_index: 2,
                resumable: true,
                resume_token: Some("resume-1".to_string()),
                started_at: Some("2026-07-01T00:14:00Z".to_string()),
                updated_at: "2026-07-01T00:14:30Z".to_string(),
                last_error: None,
            }],
            restore_operations: vec![RestoreOperationRecord {
                restore_operation_id: "restore-1".to_string(),
                checkpoint_id: "ckpt-1".to_string(),
                manifest_id: "manifest-1".to_string(),
                session_id: Some("session-1".to_string()),
                target_device_id: "device-writer-a".to_string(),
                target_role: RestoreTargetKind::Learner,
                status: "verifying".to_string(),
                source_tier: ArtifactTier::Warm,
                bytes_total: 16_384,
                bytes_restored: 8_192,
                verified_chunk_count: 2,
                require_integrity_verification: true,
                started_at: "2026-07-01T00:15:00Z".to_string(),
                completed_at: None,
                last_error: None,
            }],
        },
    }
}

fn chunk(chunk_id: &str, chunk_index: u32) -> ArtifactChunkRecord {
    ArtifactChunkRecord {
        chunk_id: chunk_id.to_string(),
        chunk_index,
        byte_offset: u64::from(chunk_index) * 4_096,
        size_bytes: 4_096,
        checksum: ArtifactChecksum {
            algorithm: IntegrityAlgorithm::Sha256,
            value: format!("sha256:{chunk_id}"),
        },
    }
}

fn checkpoint_store_failover(
    lost_device_id: &str,
    replacement_device_id: &str,
) -> FailoverDecision {
    FailoverDecision {
        workload_kind: WorkloadKind::AdapterSft,
        role: RoleKind::CheckpointStore,
        failure_kind: RecoveryFailureKind::CheckpointWriteFailed,
        recovery_state: RecoveryState::Paused,
        role_state: RecoveryRoleState::AwaitingCheckpoint,
        strategy: RegroupStrategy::Replace {
            lost_device_ids: vec![lost_device_id.to_string()],
            replacement_device_ids: vec![replacement_device_id.to_string()],
        },
        recovery: RecoveryStateMachineStatus {
            role: RoleKind::CheckpointStore,
            state: RecoveryRoleState::AwaitingCheckpoint,
            failure_kind: RecoveryFailureKind::CheckpointWriteFailed,
            lost_device_id: Some(lost_device_id.to_string()),
            checkpoint_id: Some("ckpt-1".to_string()),
        },
        pause: PausePlan {
            required: true,
            session_status: Some("paused".to_string()),
            work_queue_status: Some("recovery_blocked".to_string()),
            clear_lease: true,
            reason: Some("checkpoint writer lost".to_string()),
        },
        resume: ResumePlan {
            mode: ResumeMode::RequiresCheckpointTransfer,
            session_status: Some("resume_ready".to_string()),
            work_queue_status: Some("awaiting_checkpoint_restore".to_string()),
            next_state_owner_device_id: Some(replacement_device_id.to_string()),
        },
        stale_work: StaleWorkReclamationPlan {
            actions: vec![
                StaleWorkAction::ReleaseLease,
                StaleWorkAction::RequeueSegment,
                StaleWorkAction::MarkCheckpointWriterLost,
            ],
            lease_ids_to_clear: vec!["lease:session-1".to_string()],
            segment_ids_to_requeue: vec!["segment-1".to_string()],
            transfer_ids_to_abort: vec!["transfer:session-1".to_string()],
        },
        checkpoint_fallback: CheckpointFallbackPlan {
            required: true,
            checkpoint_id: Some("ckpt-1".to_string()),
            source_device_id: Some(lost_device_id.to_string()),
            target_device_id: Some(replacement_device_id.to_string()),
            reason: Some(CheckpointFallbackReason::WriterLost),
        },
        telemetry: RecoveryTelemetry {
            degraded: true,
            operator_visible_reason: "checkpoint writer failover".to_string(),
            retry: RecoveryRetryStatus {
                attempt: 1,
                max_attempts: 3,
                next_retry_after_seconds: 30,
                cooldown_until: Some("2026-07-01T00:20:00Z".to_string()),
            },
            timeline: vec![RecoveryTimelineEvent {
                sequence: 1,
                state: RecoveryRoleState::AwaitingCheckpoint,
                observed_at: "2026-07-01T00:16:00Z".to_string(),
                detail: "checkpoint writer replacement selected".to_string(),
            }],
        },
        updated_plan: None,
        target_group_id: Some("group-1".to_string()),
        target_segment_id: Some("segment-1".to_string()),
        target_participant_device_ids: vec![replacement_device_id.to_string()],
        transfer_source_device_id: Some(lost_device_id.to_string()),
        replica_updates: vec![DeviceStatusUpdate {
            device_id: lost_device_id.to_string(),
            status: "failed".to_string(),
            last_error: Some("writer lost".to_string()),
        }],
        role_group_updates: vec![DeviceStatusUpdate {
            device_id: replacement_device_id.to_string(),
            status: "joining".to_string(),
            last_error: None,
        }],
        reason: "checkpoint writer loss failover".to_string(),
    }
}

fn runtime_security() -> BTreeMap<String, RuntimeSecuritySnapshot> {
    BTreeMap::from([
        (
            "device-writer-a".to_string(),
            worker_security("device-writer-a"),
        ),
        (
            "device-writer-b".to_string(),
            worker_security("device-writer-b"),
        ),
    ])
}

fn seed_with_cold_fallback() -> ArtifactRuntimeSeed {
    let mut seed = seed();
    if let Some(warm) = seed
        .inventory
        .tier_locations
        .iter_mut()
        .find(|location| location.tier == ArtifactTier::Warm)
    {
        warm.available = false;
    }
    if let Some(warm) = seed
        .inventory
        .manifest
        .tiers
        .iter_mut()
        .find(|location| location.tier == ArtifactTier::Warm)
    {
        warm.available = false;
    }
    seed.inventory
        .tier_locations
        .push(ArtifactTierLocationRecord {
            tier_location_id: "tier-cold-1".to_string(),
            manifest_id: "manifest-1".to_string(),
            tier: ArtifactTier::Cold,
            storage_uri: "s3://archive/checkpoints/ckpt-1".to_string(),
            content_hash: "sha256:artifact-1".to_string(),
            size_bytes: 16_384,
            available: true,
            updated_at: "2026-07-01T00:11:30Z".to_string(),
        });
    seed.inventory
        .manifest
        .tiers
        .push(shared::ArtifactTierLocation {
            tier: ArtifactTier::Cold,
            storage_uri: "s3://archive/checkpoints/ckpt-1".to_string(),
            content_hash: "sha256:artifact-1".to_string(),
            size_bytes: 16_384,
            available: true,
        });
    seed
}

fn seed_retention_candidate() -> ArtifactRuntimeSeed {
    let mut seed = seed();
    if let Some(policy) = seed.inventory.retention_policies.first_mut() {
        policy.pinned = false;
    }
    if let Some(hot) = seed
        .inventory
        .tier_locations
        .iter_mut()
        .find(|location| location.tier == ArtifactTier::Hot)
    {
        hot.available = true;
    }
    if let Some(hot) = seed
        .inventory
        .manifest
        .tiers
        .iter_mut()
        .find(|location| location.tier == ArtifactTier::Hot)
    {
        hot.available = true;
    }
    seed
}

fn seed_expired_cleanup_candidate() -> ArtifactRuntimeSeed {
    let mut seed = seed_retention_candidate();
    seed.inventory.transfer_sessions[0].status = "complete".to_string();
    seed.inventory.restore_operations[0].status = "complete".to_string();
    if let Some(policy) = seed.inventory.retention_policies.first_mut() {
        policy.keep_hot_until = Some("2026-07-02T00:00:00Z".to_string());
        policy.keep_warm_until = Some("2026-07-09T00:00:00Z".to_string());
        policy.delete_after = "2026-08-01T00:00:00Z".to_string();
    }
    seed
}

fn peer_blocked_security() -> BTreeMap<String, RuntimeSecuritySnapshot> {
    let mut security = runtime_security();
    if let Some(snapshot) = security.get_mut("device-writer-b") {
        snapshot.peer_policies.clear();
    }
    security
}

fn worker_security(device_id: &str) -> RuntimeSecuritySnapshot {
    RuntimeSecuritySnapshot {
        worker_trust: Some(WorkerTrustRecord {
            device_id: device_id.to_string(),
            network_id: "net-1".to_string(),
            pool_id: Some("pool-artifact".to_string()),
            trust_tier: "privileged".to_string(),
            attestation_mode: "signed_heartbeat".to_string(),
            allow_public_peering: false,
            allow_untrusted_artifact_write: false,
            allowed_roles: vec!["checkpoint_store".to_string()],
            allowed_workloads: vec!["rl_learn".to_string()],
            verified_at: "2026-07-01T00:00:00Z".to_string(),
            expires_at: None,
        }),
        role_policies: vec![RolePermissionPolicyRecord {
            rule_id: format!("{device_id}-checkpoint-store"),
            network_id: "net-1".to_string(),
            role: "checkpoint_store".to_string(),
            allowed_capabilities: vec![
                "claim_role".to_string(),
                "read_artifact".to_string(),
                "write_artifact".to_string(),
                "manage_peers".to_string(),
            ],
            required_trust_tier: "standard".to_string(),
            allowed_workloads: vec!["rl_learn".to_string()],
            allow_cross_pool_claims: false,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        artifact_policies: vec![ArtifactAccessPolicyRecord {
            policy_id: format!("{device_id}-ckpt-1"),
            network_id: "net-1".to_string(),
            resource_kind: "checkpoint".to_string(),
            resource_id: "ckpt-1".to_string(),
            access_mode: "read_write".to_string(),
            allowed_roles: vec!["checkpoint_store".to_string()],
            allowed_device_ids: vec![device_id.to_string()],
            allowed_job_ids: Vec::new(),
            require_same_network: true,
            require_trusted_worker: true,
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
        peer_policies: vec![PeerConnectivityPolicyRecord {
            policy_id: format!("{device_id}-to-device-writer-a"),
            network_id: "net-1".to_string(),
            source_device_id: device_id.to_string(),
            target_device_id: "device-writer-a".to_string(),
            direction: "one_way".to_string(),
            disposition: "allow".to_string(),
            reason: "checkpoint failover".to_string(),
            updated_at: "2026-07-01T00:00:00Z".to_string(),
        }],
    }
}
